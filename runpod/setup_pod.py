#!/usr/bin/env python3
"""Idempotent setup for a fresh RunPod PyTorch pod.

Clones the pinned third-party repos, builds one virtualenv per conflicting
stack, installs ffmpeg, and downloads weights onto the /workspace volume.

Run as `bash runpod/setup.sh` (which makes sure python3 exists first) or
`python3 runpod/setup_pod.py`. Stdlib only.
"""

from __future__ import annotations

import hashlib
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import avatar_env  # noqa: E402
import download_weights  # noqa: E402

ROOT = avatar_env.ROOT

SADTALKER = ("https://github.com/OpenTalker/SadTalker.git", "cd4c0465ae0b54a6f85af57f5c65fec9fe23e7f8")
LIVEPORTRAIT = ("https://github.com/KwaiVGI/LivePortrait.git", "9b294b3d0536135442ea73cb01e6cb3ca7029dd3")
MUSETALK = ("https://github.com/TMElyralab/MuseTalk.git", "c7513c27150a86d8c11222a5058940269fd06196")
ECHOMIMIC = ("https://github.com/antgroup/echomimic.git", "c32b3a557003f84ead1483a2d2386035685d984d")
# 2026-11-15, "add: LongCat-Video-Avatar-1.6".
LONGCAT = ("https://github.com/meituan-longcat/LongCat-Video.git", "58eb336edc5c8c63389838727e40b8c18434e54e")
INSTALLER_REV = "1"

PATCH_TORCHVISION = '''
import pathlib, sys
root = pathlib.Path(sys.prefix)
old = "torchvision.transforms.functional_tensor"
new = "torchvision.transforms.functional"
count = 0
for path in root.rglob("*.py"):
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        continue
    if old not in text:
        continue
    path.write_text(text.replace(old, new), encoding="utf-8")
    print("patched", path)
    count += 1
print("torchvision import patches:", count)
'''


class SetupError(Exception):
    """A step failed; the message is printed and setup exits 1."""


class CommandFailed(Exception):
    def __init__(self, args: list[str], code: int) -> None:
        super().__init__(f"command failed (exit {code}): {avatar_env.quote(args)}")
        self.code = code


def say(*parts: object) -> None:
    print(*parts, flush=True)


def sh(*args: object, quiet: bool = False, **kwargs) -> None:
    """Run a command; stop setup with its exit code if it fails."""
    argv = [str(a) for a in args]
    sys.stdout.flush()
    if quiet:
        kwargs.setdefault("stdout", subprocess.DEVNULL)
        kwargs.setdefault("stderr", subprocess.DEVNULL)
    rc = subprocess.call(argv, **kwargs)
    if rc != 0:
        raise CommandFailed(argv, rc)


def ok(*args: object) -> bool:
    """True if the command exits 0. Output is discarded."""
    try:
        return subprocess.call([str(a) for a in args], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL) == 0
    except OSError:
        return False


def output(*args: object) -> str:
    try:
        return subprocess.run([str(a) for a in args], stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, check=False).stdout.decode(errors="replace")
    except OSError:
        return ""


def driver_major() -> str:
    text = output("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader,nounits")
    lines = text.splitlines()
    version = "".join(lines[0].split()) if lines else ""
    return version.split(".", 1)[0] if version else ""


def select_tts_cuda(major: str) -> tuple[str, str, str]:
    """(index, torch version, reason) for the Kokoro venv."""
    if not major or not major.isdigit() or int(major) >= 570:
        reason = ("nvidia-smi was not available; using torch 2.11.0+cu128" if not major
                  else f"driver {major} can run torch 2.11.0+cu128")
        return "cu128", "2.11.0", reason
    if int(major) >= 550:
        return "cu124", "2.6.0", f"driver {major} is older than 570, so Kokoro uses torch 2.6.0+cu124"
    return "cu121", "2.5.1", f"driver {major} is older than 550, so Kokoro uses torch 2.5.1+cu121"


def req_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Setup:
    def __init__(self, dry_run: bool, skip_echomimic: bool, skip_legacy: bool = False,
                 skip_longcat: bool = False) -> None:
        self.dry_run = dry_run
        self.skip_echomimic = skip_echomimic
        # Legacy: SadTalker, LivePortrait, MuseTalk and RealVisXL. The default
        # render uses LongCat-Video-Avatar and Qwen3-TTS instead.
        self.skip_legacy = skip_legacy
        self.skip_longcat = skip_longcat
        # Weights, virtualenvs, and caches stay in this checkout. Clone the repo
        # onto the pod network volume so a stop keeps them.
        self.data = ROOT
        os.environ["AVATAR_DATA"] = str(self.data)
        self.tts_index, self.tts_torch, self.tts_reason = select_tts_cuda(driver_major())

    # ------------------------------------------------------------ environment

    def write_env(self) -> None:
        q = shlex.quote
        r = str(ROOT)
        text = (
            "# Generated by runpod/setup.sh. Safe to delete; the next setup recreates it.\n"
            f"export AVATAR_DATA={q(str(self.data))}\n"
            f"export HF_HOME={q(r + '/.cache/huggingface')}\n"
            f"export HUGGINGFACE_HUB_CACHE={q(r + '/.cache/huggingface/hub')}\n"
            f"export TORCH_HOME={q(r + '/.cache/torch')}\n"
            f"export XDG_CACHE_HOME={q(r + '/.cache')}\n"
            f"export UV_PYTHON_INSTALL_DIR={q(r + '/.tools/python')}\n"
            f"export UV_PYTHON_BIN_DIR={q(r + '/.tools/bin')}\n"
            f"export UV_CACHE_DIR={q(r + '/.tools/uv-cache')}\n"
            "export UV_LINK_MODE=copy\n"
            f'export PATH="{r}/.tools/bin:{r}/.tools/ffmpeg:${{PATH}}"\n'
            "export HF_HUB_DISABLE_SYMLINKS_WARNING=1\n"
            "export TOKENIZERS_PARALLELISM=false\n"
        )
        avatar_env.ENV_FILE.write_text(text, encoding="utf-8")

    def export_runtime(self) -> None:
        r = str(ROOT)
        os.environ.update({
            "HF_HOME": r + "/.cache/huggingface",
            "HUGGINGFACE_HUB_CACHE": r + "/.cache/huggingface/hub",
            "TORCH_HOME": r + "/.cache/torch",
            "XDG_CACHE_HOME": r + "/.cache",
            "UV_PYTHON_INSTALL_DIR": r + "/.tools/python",
            "UV_PYTHON_BIN_DIR": r + "/.tools/bin",
            # A caller may put uv's cache elsewhere: pod_job.py uses the
            # container disk, because the network volume is slow with the
            # tens of thousands of small files a wheel cache holds.
            "UV_CACHE_DIR": os.environ.get("UV_CACHE_DIR") or r + "/.tools/uv-cache",
            "UV_LINK_MODE": "copy",
        })
        avatar_env.prepend_path(r + "/.tools/bin", r + "/.tools/ffmpeg")

    # --------------------------------------------------------- system packages

    def apt_install(self, *pkgs: str) -> None:
        if not shutil.which("dpkg"):
            say(f"dpkg not found; install these yourself if a later step needs them: {' '.join(pkgs)}")
            return
        # Ubuntu 24.04 ships some libraries as <name>t64 while apt still accepts the old name.
        missing = [p for p in pkgs if not ok("dpkg", "-s", p) and not ok("dpkg", "-s", p + "t64")]
        if not missing:
            say("apt packages already installed")
            return
        if self.dry_run:
            say(f"DRY-RUN apt-get install {' '.join(missing)}")
            return
        os.environ["DEBIAN_FRONTEND"] = "noninteractive"
        prefix = [] if os.geteuid() == 0 else ["sudo"]
        sh(*prefix, "apt-get", "update", "-y")
        sh(*prefix, "apt-get", "install", "-y", *missing)

    @staticmethod
    def have_encoders(ff: str) -> bool:
        out = output(ff, "-hide_banner", "-encoders")
        return all(name in out for name in ("libx264", "libvpx-vp9", "prores_ks", "libopus"))

    def install_ffmpeg(self) -> None:
        dest = self.data / ".tools" / "ffmpeg"
        ff = dest / "ffmpeg"
        if os.access(ff, os.X_OK) and self.have_encoders(str(ff)):
            say(f"ffmpeg ok ({ff})")
            return
        if self.dry_run:
            say(f"DRY-RUN install static ffmpeg into {dest}")
            return
        dest.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "ff.tar.xz"
            url = "https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz"
            if subprocess.call(["curl", "-fL", "--retry", "5", "--retry-delay", "2", "-o", str(archive), url]) == 0:
                sh("tar", "-xJf", archive, "-C", tmp)
                found = {}
                for dirpath, _dirs, files in os.walk(tmp):
                    for name in ("ffmpeg", "ffprobe"):
                        if name in files and name not in found:
                            found[name] = Path(dirpath) / name
                if len(found) == 2:
                    for name, src in found.items():
                        shutil.copyfile(src, dest / name)
                        (dest / name).chmod(0o755)
            else:
                print("static ffmpeg download failed; falling back to apt", file=sys.stderr, flush=True)
        if os.access(ff, os.X_OK) and self.have_encoders(str(ff)):
            say("installed static ffmpeg")
            return
        self.apt_install("ffmpeg")
        system_ff = shutil.which("ffmpeg")
        if system_ff and self.have_encoders(system_ff):
            for name, target in (("ffmpeg", system_ff), ("ffprobe", shutil.which("ffprobe") or "")):
                link = dest / name
                if link.is_symlink() or link.exists():
                    link.unlink()
                link.symlink_to(target)
            print("warning: using the image's ffmpeg. A brand-new pod may need setup again if this symlink breaks.",
                  file=sys.stderr, flush=True)
            return
        raise SetupError("ffmpeg is missing libx264, libvpx-vp9, prores_ks, or libopus")

    def install_uv(self) -> None:
        bindir = self.data / ".tools" / "bin"
        if self.dry_run:
            say(f"DRY-RUN install uv into {bindir} and Python 3.10 + 3.12 into {self.data / '.tools' / 'python'}")
            return
        for d in (bindir, self.data / ".tools" / "python", Path(os.environ["UV_CACHE_DIR"])):
            d.mkdir(parents=True, exist_ok=True)
        if not os.access(bindir / "uv", os.X_OK):
            script = subprocess.run(["curl", "-LsSf", "https://astral.sh/uv/install.sh"],
                                    stdout=subprocess.PIPE, check=False)
            if script.returncode != 0:
                raise CommandFailed(["curl", "https://astral.sh/uv/install.sh"], script.returncode)
            env = dict(os.environ, UV_INSTALL_DIR=str(bindir), UV_NO_MODIFY_PATH="1")
            rc = subprocess.run(["sh"], input=script.stdout, env=env, check=False).returncode
            if rc != 0:
                raise CommandFailed(["sh", "uv-install.sh"], rc)
        avatar_env.prepend_path(bindir)
        sh("uv", "python", "install", "3.10", "3.12")

    # -------------------------------------------------------------- git repos

    def pin_repo(self, url: str, name: str, sha: str) -> None:
        dest = self.data / name
        if self.dry_run:
            say(f"DRY-RUN clone {url} -> {dest} @ {sha}")
            return
        git = ["git", "-c", f"safe.directory={dest}", "-C", str(dest)]
        if not (dest / ".git").is_dir():
            dest.mkdir(parents=True, exist_ok=True)
            sh(*git, "init")
            if not ok(*git, "remote", "get-url", "origin"):
                sh(*git, "remote", "add", "origin", url)
        current = output(*git, "rev-parse", "HEAD").strip()
        if current == sha:
            say(f"{name} already at {sha}")
            return
        say(f"fetching {name} {sha}")
        sh(*git, "fetch", "--depth", "1", "origin", sha)
        sh(*git, "checkout", "--detach", "--force", "FETCH_HEAD")
        current = output(*git, "rev-parse", "HEAD").strip()
        if current != sha:
            raise SetupError(f"{name} is at {current}, expected {sha}")

    # ------------------------------------------------------------ virtualenvs

    def venv_dir(self, name: str) -> Path:
        return self.data / name

    def venv_current(self, name: str, stamp: str) -> bool:
        d = self.venv_dir(name)
        stamp_file = d / ".avatar-setup-stamp"
        return (os.access(d / "bin" / "python", os.X_OK) and stamp_file.is_file()
                and stamp_file.read_text(encoding="utf-8").rstrip("\n") == stamp)

    def reset_venv(self, name: str, pyver: str) -> str:
        d = self.venv_dir(name)
        say(f"creating {name} (python {pyver})")
        shutil.rmtree(d, ignore_errors=True)
        sh("uv", "venv", d, "--python", pyver)
        return str(d / "bin" / "python")

    @staticmethod
    def pip_index(py: str, req: str, index: str) -> None:
        sh("uv", "pip", "install", "--python", py, "-r", req,
           "--index-url", f"https://download.pytorch.org/whl/{index}",
           "--extra-index-url", "https://pypi.org/simple",
           "--index-strategy", "unsafe-best-match")

    @staticmethod
    def torch_pkgs(py: str, index: str, *pkgs: str) -> None:
        sh("uv", "pip", "install", "--python", py, *pkgs, "--index-url", f"https://download.pytorch.org/whl/{index}")

    @staticmethod
    def clean_req(src: Path, torch_pin: str = "") -> str:
        """Copy a requirements file without CRs (optionally re-pinning torch); return the temp path."""
        lines = []
        for line in src.read_text(encoding="utf-8").split("\n"):
            line = line[:-1] if line.endswith("\r") else line
            if torch_pin and line.startswith("torch=="):
                line = f"torch=={torch_pin}"
            lines.append(line)
        fd, path = tempfile.mkstemp(suffix=".txt")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))
        return path

    def finish_venv(self, name: str, stamp: str) -> None:
        (self.venv_dir(name) / ".avatar-setup-stamp").write_text(stamp + "\n", encoding="utf-8")

    def install_venv(self, name: str, label: str, pyver: str, index: str, torch: list[str],
                     dry_label: str, patch_torchvision: bool = False, torch_pin: str = "",
                     before_reqs=None) -> None:
        req = ROOT / f"requirements-{name}.txt"
        stamp = f"v{INSTALLER_REV} {label} {req_hash(req)}"
        if self.dry_run:
            say(f"DRY-RUN venv {name} python {pyver} {dry_label}")
            return
        if self.venv_current(name, stamp):
            say(f"{name} is up to date")
            return
        py = self.reset_venv(name, pyver)
        tmp = self.clean_req(req, torch_pin)
        try:
            self.torch_pkgs(py, index, *torch)
            if before_reqs:
                before_reqs(py)
            self.pip_index(py, tmp, index)
        finally:
            os.unlink(tmp)
        if patch_torchvision:
            sh(py, "-c", PATCH_TORCHVISION)
        self.finish_venv(name, stamp)

    def install_tts(self) -> None:
        idx, ver = self.tts_index, self.tts_torch
        self.install_venv("tts-venv", f"tts {idx} {ver}", "3.12", idx, [f"torch=={ver}"],
                          f"torch=={ver}+{idx}", torch_pin=f"{ver}+{idx}")

    def install_sadtalker(self) -> None:
        self.install_venv("sadtalker-venv", "sadtalker cu121", "3.10", "cu121",
                          ["torch==2.4.1", "torchvision==0.19.1", "torchaudio==2.4.1"],
                          "torch==2.4.1+cu121", patch_torchvision=True)

    def install_lp(self) -> None:
        self.install_venv("lp-venv", "lp cu121", "3.10", "cu121",
                          ["torch==2.4.1", "torchvision==0.19.1", "torchaudio==2.4.1"],
                          "torch==2.4.1+cu121", patch_torchvision=True)

    def install_imggen(self) -> None:
        self.install_venv("imggen-venv", "imggen cu121", "3.10", "cu121",
                          ["torch==2.4.1", "torchvision==0.19.1"], "torch==2.4.1+cu121")

    @staticmethod
    def install_chumpy(py: str) -> None:
        # chumpy 0.70 imports pip from inside setup.py, which breaks build
        # isolation. Install it before the freeze file.
        if ok(py, "-c", "import chumpy"):
            say("chumpy already installed")
            return
        sh("uv", "pip", "install", "--python", py, "numpy==1.23.5", "pip", "setuptools==69.5.1", "wheel")
        sh("uv", "pip", "install", "--python", py, "--no-build-isolation", "chumpy==0.70")

    @staticmethod
    def install_mmcv(py: str) -> None:
        if ok(py, "-c", 'import mmcv, sys; sys.exit(0 if mmcv.__version__ == "2.0.1" else 1)'):
            say("mmcv 2.0.1 already installed")
            return
        for url in ("https://download.openmmlab.com/mmcv/dist/cu118/torch2.0.0/index.html",
                    "https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html"):
            if subprocess.call(["uv", "pip", "install", "--python", py, "mmcv==2.0.1", "--no-deps", "-f", url]) == 0:
                return
            print(f"mmcv wheel was not on {url}", file=sys.stderr, flush=True)
        raise SetupError("could not install the prebuilt mmcv==2.0.1 wheel (torch 2.0 / cu118)")

    def install_musetalk(self) -> None:
        def extras(py: str) -> None:
            self.install_chumpy(py)
            self.install_mmcv(py)

        self.install_venv("musetalk-venv", "musetalk cu118", "3.10", "cu118",
                          ["torch==2.0.1", "torchvision==0.15.2", "torchaudio==2.0.2"],
                          "torch==2.0.1+cu118 mmcv==2.0.1 chumpy==0.70", before_reqs=extras)

    @staticmethod
    def install_flash_attn(py: str) -> None:
        # flash-attn's setup.py downloads the matching prebuilt wheel (torch
        # 2.6, cu12, cp310) from its GitHub release and only compiles if none
        # matches. It needs torch importable, hence no build isolation.
        if ok(py, "-c", "import flash_attn"):
            say("flash-attn already installed")
            return
        sh("uv", "pip", "install", "--python", py, "ninja", "packaging", "psutil", "setuptools", "wheel")
        env = dict(os.environ, MAX_JOBS=os.environ.get("MAX_JOBS", "8"))
        sh("uv", "pip", "install", "--python", py, "--no-build-isolation", "flash-attn==2.7.4.post1", env=env)

    def install_longcat(self) -> None:
        self.install_venv("longcat-venv", "longcat cu124", "3.10", "cu124",
                          ["torch==2.6.0", "torchvision==0.21.0", "torchaudio==2.6.0"],
                          "torch==2.6.0+cu124 flash-attn==2.7.4.post1", before_reqs=self.install_flash_attn)

    def install_qwen3_tts(self) -> None:
        idx, ver = self.tts_index, self.tts_torch
        # torchaudio must come from the same CUDA index as torch: left to
        # qwen-tts's dependencies, uv takes PyPI's newest torchaudio, whose
        # default build is for CUDA 13 (libcudart.so.13) and fails to load.
        self.install_venv("qwen3tts-venv", f"qwen3tts {idx} {ver} ta", "3.12", idx,
                          [f"torch=={ver}", f"torchaudio=={ver}"],
                          f"torch=={ver}+{idx} torchaudio=={ver}+{idx} qwen-tts")

    def install_echomimic(self) -> None:
        if self.skip_echomimic:
            say("skipping echomimic-venv")
            return
        self.install_venv("echomimic-venv", "echomimic cu118", "3.10", "cu118",
                          ["torch==2.0.1", "torchvision==0.15.2", "torchaudio==2.0.2"], "torch==2.0.1+cu118")

    def smoke(self, name: str, extra: str) -> bool:
        """Import check; False (after printing the traceback) if it fails."""
        py = self.venv_dir(name) / "bin" / "python"
        say(f"checking {name}")
        code = f"{extra}; import torch; print(torch.__version__, 'cuda', torch.cuda.is_available())"
        return subprocess.call([str(py), "-c", code]) == 0

    # -------------------------------------------------------------------- run

    def run(self) -> None:
        say(f"repo:  {ROOT}")
        say(f"data:  {self.data}")
        say(f"tts:   {self.tts_reason}")
        root = str(ROOT)
        if root != "/workspace" and not root.startswith("/workspace/"):
            say("note:  this checkout is not under /workspace.")
            say("       On a RunPod pod, clone into /workspace so the next pod on this volume keeps the setup.")
        if os.path.isdir("/workspace"):
            free_gb = shutil.disk_usage("/workspace").free // (1024 ** 3)
            want = 100 if self.skip_longcat else 200
            say(f"free:  {free_gb} GB on /workspace ({want} GB volume is a comfortable size)")

        say()
        say("system packages")
        self.apt_install("git", "curl", "ca-certificates", "unzip", "xz-utils", "build-essential",
                         "pkg-config", "libgl1", "libglib2.0-0", "libsndfile1")

        if not self.dry_run:
            for sub in (".tools", ".cache/huggingface", "models", "work", "output"):
                (self.data / sub).mkdir(parents=True, exist_ok=True)
            self.write_env()
        self.export_runtime()

        say()
        say("uv and python")
        self.install_uv()

        say()
        say("ffmpeg")
        self.install_ffmpeg()

        say()
        say("third-party repos")
        if self.skip_longcat:
            say("skipping LongCat-Video clone")
        else:
            self.pin_repo(LONGCAT[0], "LongCat-Video", LONGCAT[1])
        if self.skip_legacy:
            say("skipping SadTalker, LivePortrait and MuseTalk clones")
        else:
            self.pin_repo(SADTALKER[0], "SadTalker", SADTALKER[1])
            self.pin_repo(LIVEPORTRAIT[0], "LivePortrait", LIVEPORTRAIT[1])
            self.pin_repo(MUSETALK[0], "MuseTalk", MUSETALK[1])
        if not self.skip_echomimic:
            self.pin_repo(ECHOMIMIC[0], "EchoMimic", ECHOMIMIC[1])
        else:
            say("skipping EchoMimic clone")

        say()
        say("virtualenvs")
        # tts-venv (Kokoro) makes the voice reference Qwen3-TTS clones;
        # lp-venv also runs matte.py for the transparent background.
        self.install_tts()
        self.install_lp()
        if not self.skip_longcat:
            self.install_qwen3_tts()
            self.install_longcat()
        if self.skip_legacy:
            say("skipping sadtalker-venv, imggen-venv and musetalk-venv")
        else:
            self.install_sadtalker()
            self.install_imggen()
            self.install_musetalk()
        self.install_echomimic()

        say()
        say("weights")
        try:
            download_weights.download(self.dry_run, self.skip_echomimic, self.skip_legacy, self.skip_longcat)
        except download_weights.DownloadError as exc:
            raise SetupError(str(exc)) from None

        if self.dry_run:
            say()
            say("dry-run only; nothing was installed or downloaded")
            return

        say()
        say("import check")
        # Run every check before failing, so one setup run reports them all.
        checks = [("tts-venv", "import kokoro, soundfile"), ("lp-venv", "import cv2")]
        if not self.skip_longcat:
            checks += [("qwen3tts-venv", "import qwen_tts, soundfile, torchaudio"),
                       ("longcat-venv", "import flash_attn, librosa, cv2, diffusers, audio_separator")]
        if not self.skip_legacy:
            checks += [("sadtalker-venv", "import cv2"), ("imggen-venv", "import diffusers, PIL"),
                       ("musetalk-venv", "import cv2, mmcv")]
        if not self.skip_echomimic:
            checks.append(("echomimic-venv", "import cv2, diffusers"))
        failed = [name for name, code in checks if not self.smoke(name, code)]
        if failed:
            raise SetupError(
                f"{', '.join(failed)} failed to import (tracebacks above).\n"
                "If a message mentions libGL, run: apt-get update && apt-get install -y libgl1 libglib2.0-0"
            )

        say(f"""
Setup finished.
Render Sam from the sample transcript:

  cd {ROOT}
  ./make_video.sh transcripts/sample.txt output/sam.mp4

That writes output/sam.mp4, output/sam.webm, and output/sam.mov.
Re-running bash runpod/setup.sh skips steps that are already done.""")


HELP = """\
Usage: bash runpod/setup.sh [--dry-run] [--skip-echomimic] [--skip-legacy] [--skip-longcat]

Clone this repo into /workspace first. Setup is safe to re-run: finished
clones, virtualenvs, and weight files are skipped.

--skip-echomimic   skip the optional EchoMimic venv and its weights
--skip-legacy      skip SadTalker, LivePortrait, MuseTalk and RealVisXL
                   (the old pipeline; the default render does not use them)
--skip-longcat     skip LongCat-Video-Avatar and Qwen3-TTS (about 110 GB;
                   for --motion musetalk/natural/still with --tts kokoro)
"""


def main(argv: list[str]) -> int:
    dry_run = skip_echomimic = skip_legacy = skip_longcat = False
    for arg in argv:
        if arg == "--dry-run":
            dry_run = True
        elif arg == "--skip-echomimic":
            skip_echomimic = True
        elif arg == "--skip-legacy":
            skip_legacy = True
        elif arg == "--skip-longcat":
            skip_longcat = True
        elif arg in ("--help", "-h"):
            print(HELP, end="")
            return 0
        else:
            print(f"error: unknown option {arg}", file=sys.stderr)
            return 1
    try:
        if skip_legacy and skip_longcat:
            print("error: --skip-legacy and --skip-longcat together leave nothing to render with",
                  file=sys.stderr)
            return 1
        Setup(dry_run, skip_echomimic, skip_legacy, skip_longcat).run()
    except SetupError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except CommandFailed as exc:
        print(f"error: {exc}", file=sys.stderr)
        return exc.code
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
