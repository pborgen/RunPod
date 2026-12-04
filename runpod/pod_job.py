#!/usr/bin/env python3
"""The job pod_render.py runs detached on the rented pod.

pod_render.py copies this file to /workspace/job/job.py together with
config.json, transcript.txt and aws.env, then starts it with the image's
python3. It installs the aws CLI, clones the repo, runs setup and one
render, uploads everything to S3, and writes its exit code to
/workspace/job/rc for the launcher to read.

With "mode": "smoke" in config.json it skips setup and the render: it
records nvidia-smi and a small CUDA matmul in output/smoke.txt and uploads
that, so the whole launch, upload and teardown path runs in minutes.

Exit codes (the launcher maps them to messages):
  10/11 clone failed     12 aws CLI install failed   13 cannot write to S3
  20 setup failed        30/31 render failed         40 uploads failed
  50 smoke-test GPU check failed
  1  this script crashed

Stdlib only. It runs before the repo is cloned, so it cannot import repo code.
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

CONFIG = sys.argv[1] if len(sys.argv) > 1 else "/workspace/job/config.json"


def now() -> str:
    return time.strftime("%a %b %d %H:%M:%S UTC %Y", time.gmtime())


def say(*parts: object) -> None:
    print(*parts, flush=True)


def step(message: str) -> None:
    say()
    say(f"== {now()} {message}")


def call(args: list[str], **kwargs) -> int:
    sys.stdout.flush()
    try:
        return subprocess.call(args, **kwargs)
    except OSError as exc:
        say(f"{args[0]}: {exc}")
        return 127


def human(num: float) -> str:
    for unit in ("B", "K", "M", "G", "T"):
        if num < 1024 or unit == "T":
            return f"{num:.0f}{unit}" if unit == "B" else f"{num:.1f}{unit}"
        num /= 1024
    return f"{num:.1f}T"


def tree_size(path: str) -> int:
    total = 0
    for dirpath, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.lstat(os.path.join(dirpath, name)).st_size
            except OSError:
                pass
    return total


class Job:
    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.j = cfg.get("job_dir", "/workspace/job")
        self.awscli = cfg.get("awscli_dir", "/workspace/.awscli")
        self.aws = os.path.join(self.awscli, "bin", "aws")
        self.remote_dir = cfg["remote_dir"]
        self.run_uri = cfg["run_uri"]
        self.out_name = cfg["out_name"]
        self.started = os.path.join(self.j, "started")

    def path(self, name: str) -> str:
        return os.path.join(self.j, name)

    def load_aws_env(self) -> None:
        with open(self.path("aws.env"), encoding="utf-8") as fh:
            for line in fh:
                key, sep, value = line.strip().partition("=")
                if sep and key:
                    os.environ[key] = value

    def upload(self) -> bool:
        ok = True
        self.uploaded: list[str] = []
        step(f"upload to {self.run_uri}")
        if not os.access(self.aws, os.X_OK):
            say("no aws cli, nothing uploaded")
            return False
        cp = [self.aws, "s3", "cp", "--only-show-errors"]
        for f in sorted(glob.glob(os.path.join(self.remote_dir, "output", glob.escape(self.out_name) + ".*"))):
            if not os.path.isfile(f):
                continue
            name = os.path.basename(f)
            ok = call(cp + [f, f"{self.run_uri}/{name}"]) == 0 and ok
            self.uploaded.append(f)
            say(f"uploaded {name} ({human(os.path.getsize(f))})")
        # The job folder make_video created during this run: intermediates and log.txt.
        work = os.path.join(self.remote_dir, "work")
        since = os.path.getmtime(self.started)
        if os.path.isdir(work):
            for name in sorted(os.listdir(work)):
                d = os.path.join(work, name)
                if name == "inbox" or not os.path.isdir(d) or os.path.islink(d) or os.path.getmtime(d) <= since:
                    continue
                ok = call(cp + ["--recursive", d, f"{self.run_uri}/work/{name}/"]) == 0 and ok
                self.uploaded.append(d)
                say(f"uploaded work/{name} ({human(tree_size(d))})")
        if os.path.isfile(self.path("setup.log")):
            ok = call(cp + [self.path("setup.log"), f"{self.run_uri}/logs/setup.log"]) == 0 and ok
        say(f"upload exit {0 if ok else 1}")
        ok = call(cp + [self.path("run.log"), f"{self.run_uri}/logs/pod-run.log"]) == 0 and ok
        return ok

    def tidy(self) -> None:
        """Once everything is in S3, drop this run's video and work folder so
        they do not pile up on a reused volume."""
        for path in getattr(self, "uploaded", []):
            if os.path.isdir(path) and not os.path.islink(path):
                shutil.rmtree(path, ignore_errors=True)
            elif os.path.isfile(path):
                os.remove(path)
        say(f"removed {len(getattr(self, 'uploaded', []))} uploaded item(s) from {self.remote_dir}")

    def finish(self, code: int) -> None:
        try:
            if self.upload():
                self.tidy()
            elif code == 0:
                code = 40
        except Exception:
            traceback.print_exc()
            if code == 0:
                code = 40
        try:
            os.remove(self.path("aws.env"))
        except OSError:
            pass
        say(f"== {now()} job exit {code}")
        tmp = self.path("rc.tmp")
        with open(tmp, "w") as fh:
            fh.write(f"{code}\n")
        os.replace(tmp, self.path("rc"))
        sys.stdout.flush()
        os._exit(code)

    def run(self) -> None:
        cfg = self.cfg
        say(f"== {now()} start")
        call(["nvidia-smi"])
        call(["df", "-h", "/workspace"])

        step("aws cli")
        if not os.access(self.aws, os.X_OK):
            if call([sys.executable, "-m", "venv", self.awscli]) != 0 or \
                    call([os.path.join(self.awscli, "bin", "pip"), "install", "-q", "awscli"]) != 0:
                self.finish(12)
        call([self.aws, "--version"])
        stamp = f"job started {now()} on {os.environ.get('RUNPOD_POD_ID', '?')}\n"
        put = subprocess.run([self.aws, "s3", "cp", "-", f"{self.run_uri}/logs/started.txt"],
                             input=stamp.encode(), check=False)
        if put.returncode != 0:
            say(f"cannot write to {self.run_uri}")
            self.finish(13)

        step(f"clone {cfg['branch']}")
        if not os.path.isdir(os.path.join(self.remote_dir, ".git")):
            if call(["git", "clone", "--branch", cfg["branch"], cfg["repo_url"], self.remote_dir]) != 0:
                self.finish(10)
        else:
            # A reused volume: move the old checkout to the branch's latest
            # commit. Untracked files (venvs, weights, .tools) stay.
            git = ["git", "-C", self.remote_dir]
            if call(git + ["fetch", "--depth", "1", cfg["repo_url"], cfg["branch"]]) != 0 or \
                    call(git + ["checkout", "--force", "-B", cfg["branch"], "FETCH_HEAD"]) != 0:
                self.finish(10)
        try:
            os.chdir(self.remote_dir)
        except OSError as exc:
            say(exc)
            self.finish(11)
        call(["git", "log", "-1", "--oneline"])
        if cfg.get("mode") == "smoke":
            self.smoke()
        inbox = os.path.join("work", "inbox")
        os.makedirs(inbox, exist_ok=True)
        transcript = os.path.join(inbox, cfg["transcript_name"])
        shutil.copyfile(self.path("transcript.txt"), transcript)

        step("setup")
        t0 = time.time()
        # Keep uv's wheel cache on the container disk: /workspace on Secure
        # Cloud is network storage, fast for big files and slow for many
        # small ones, and every venv install would write each file twice.
        os.environ.setdefault("UV_CACHE_DIR", "/root/.cache/uv-avatar")
        rc = self.tee(["bash", "runpod/setup.sh", *cfg["setup_args"]], self.path("setup.log"))
        say(f"setup took {int(time.time() - t0)}s, exit {rc}")
        if rc != 0:
            self.finish(20)

        step("render")
        t0 = time.time()
        out = os.path.join("output", f"{self.out_name}.mp4")
        rc = call(["./make_video.sh", transcript, out, *cfg["render_args"]])
        say(f"render took {int(time.time() - t0)}s, exit {rc}")
        call(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv"])
        if rc != 0:
            self.finish(30)
        if not os.path.isfile(out):
            say(f"make_video.sh exited 0 but wrote no {self.out_name}.mp4")
            self.finish(31)
        self.finish(0)

    def smoke(self) -> None:
        """Prove the pod has a working GPU and can write results, then finish."""
        step("smoke test")
        os.makedirs("output", exist_ok=True)
        out = os.path.join("output", f"{self.out_name}.txt")
        check = (
            "import torch, time\n"
            "print('torch', torch.__version__, 'cuda', torch.version.cuda)\n"
            "assert torch.cuda.is_available(), 'CUDA is not available'\n"
            "print('device', torch.cuda.get_device_name(0))\n"
            "a = torch.randn(4096, 4096, device='cuda')\n"
            "torch.cuda.synchronize(); t = time.time()\n"
            "for _ in range(10): b = a @ a\n"
            "torch.cuda.synchronize(); dt = time.time() - t\n"
            "print('matmul ok: %.1f TFLOPS' % (10 * 2 * 4096 ** 3 / dt / 1e12))\n"
        )
        with open(out, "w", encoding="utf-8") as fh:
            fh.write(f"smoke test on {os.environ.get('RUNPOD_POD_ID', '?')} at {now()}\n\n")
        rc = 0
        for args in (["nvidia-smi"], [sys.executable, "-c", check]):
            with open(out, "a", encoding="utf-8") as fh:
                fh.write(f"$ {' '.join(args[:2])}{' ...' if len(args) > 2 else ''}\n")
            code = self.tee(args, out, append=True)
            with open(out, "a", encoding="utf-8") as fh:
                fh.write(f"(exit {code})\n\n")
            rc = rc or code
        say(f"smoke test GPU check exit {rc}")
        self.finish(50 if rc else 0)

    @staticmethod
    def tee(args: list[str], log_path: str, append: bool = False) -> int:
        """Run a command, copying its output to the job log and to log_path."""
        sys.stdout.flush()
        with open(log_path, "ab" if append else "wb") as log:
            try:
                proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            except OSError as exc:
                msg = f"{args[0]}: {exc}\n".encode()
                log.write(msg)
                sys.stdout.buffer.write(msg)
                return 127
            assert proc.stdout is not None
            for chunk in iter(lambda: proc.stdout.readline(), b""):
                log.write(chunk)
                log.flush()
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()
            return proc.wait()


def main() -> None:
    with open(CONFIG, encoding="utf-8") as fh:
        cfg = json.load(fh)
    job = Job(cfg)
    # Everything from here on goes to run.log, which the launcher streams.
    log = os.open(job.path("run.log"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.dup2(log, 1)
    os.dup2(log, 2)
    os.close(log)
    with open(job.started, "w"):
        pass
    try:
        job.load_aws_env()
        job.run()
    except BaseException:
        traceback.print_exc()
        job.finish(1)


if __name__ == "__main__":
    main()
