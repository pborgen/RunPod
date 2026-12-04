#!/usr/bin/env python3
"""One process: rent a GPU pod, render, upload everything to S3, delete the pod.

Run this from the Mac (needs python3 and the aws CLI with working creds):

  cp .env.example .env    # once: sets AVATAR_S3_URI, so --s3 is optional
  python3 runpod/pod_render.py
  python3 runpod/pod_render.py --s3 s3://bucket/prefix --transcript t.txt -- --voice persona_c
  python3 runpod/pod_render.py --smoke   # a few minutes, a few cents

(./runpod/pod_render.sh is the same command.)

Steps: pick the cheapest suitable GPU that has stock, create the pod, clone
this repo on it, run runpod/setup.sh and make_video.sh, upload the video,
the job's work folder and every log to s3://.../runs/<timestamp>/, then
terminate the pod and confirm with the API that it is gone.

The pod is deleted in every case. Teardown is layered:

  1. A try/finally plus SIGINT, SIGTERM and SIGHUP handlers terminate the pod
     however this script ends (success, error, Ctrl-C, closed terminal), then
     poll the API until the pod is really gone.
  2. The pod starts with an on-pod watchdog that deletes it after
     --max-minutes, even if this machine sleeps, loses its network, or this
     script is killed with kill -9.
  3. --cleanup terminates every pod this tool made (names avatar-job-* and
     avatar-test-*), for anything that slipped by.

S3 credentials: the pod never sees your long-lived AWS keys. This script
mints a federation token that can only write under this run's S3 prefix and
expires 30 minutes after the watchdog deadline.

Stdlib only, Python 3.8+ (the Mac's /usr/bin/python3 works).
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import signal
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
JOB_SOURCE = HERE / "pod_job.py"

API = os.environ.get("RUNPOD_API_URL", "https://api.runpod.io/v2")
NAME_PREFIX = "avatar-job-"
SMOKE_PREFIX = "avatar-test-"
CLEANUP_PREFIXES = ("avatar-job-", "avatar-test-")
REPO_URL = "https://github.com/pborgen/runpod.git"
REMOTE_DIR = "/workspace/RunPod"
JOB_DIR = "/workspace/job"

# The default render (LongCat-Video-Avatar 1.6 at full precision) wants an
# 80 GB+ Ampere or Hopper card: its pinned torch 2.6 + cu124 has no Blackwell
# support, so the RTX PRO 6000 is left out. The cheapest one with stock wins.
LONGCAT_GPUS = (
    "NVIDIA A100 80GB PCIe", "NVIDIA A100-SXM4-80GB",
    "NVIDIA H100 PCIe", "NVIDIA H100 80GB HBM3", "NVIDIA H100 NVL",
    "NVIDIA H200", "NVIDIA H200 NVL",
)
# --legacy (SadTalker/LivePortrait/MuseTalk): 16 GB+ Ampere/Ada cards that the
# pinned torch builds support.
LEGACY_GPUS = (
    "NVIDIA RTX A4000", "NVIDIA RTX A4500", "NVIDIA RTX A5000",
    "NVIDIA RTX 2000 Ada Generation", "NVIDIA RTX 4000 Ada Generation",
    "NVIDIA GeForce RTX 3090", "NVIDIA GeForce RTX 3090 Ti",
    "NVIDIA GeForce RTX 4080", "NVIDIA GeForce RTX 4080 SUPER", "NVIDIA GeForce RTX 4090",
    "NVIDIA RTX A6000", "NVIDIA A40", "NVIDIA L4", "NVIDIA RTX 5000 Ada Generation",
    "NVIDIA L40", "NVIDIA L40S", "NVIDIA RTX 6000 Ada Generation",
)
# Container disk: also holds uv's wheel cache during setup (about 15 GB).
CONTAINER_GB = 60
MIN_CUDA = "12.4"
DEFAULT_IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"

# Tests shrink every wait with this; leave it unset for real runs.
SLEEP_SCALE = float(os.environ.get("AVATAR_SLEEP_SCALE", "1"))

USAGE = """\
Usage: ./runpod/pod_render.sh --s3 s3://BUCKET[/PREFIX] [options] [-- make_video options]
   or: python3 runpod/pod_render.py (same options)

Rents a GPU pod, runs setup and one render, uploads the video, the job's
work folder and all logs to S3, and always terminates the pod.

Needs:
  RunPod API key         $RUNPOD_API_KEY (environment or .env), or the apikey in ~/.runpod/config.toml
  AWS credentials        whatever the aws CLI uses here (profile, env, SSO)

Options:
  --s3 URI               where results go; each run writes URI/runs/<timestamp>/
                         (default: AVATAR_S3_URI from the environment or the
                         repo's .env file; see .env.example)
  --transcript PATH      local transcript to render
                         (default: the repo's transcripts/sample.txt)
  --gpu NAME             GPU type id, repeatable, tried in the order given.
                         Default: every allowed GPU with stock, cheapest first
                         (80 GB A100/H100/H200; 16 GB+ cards with --legacy).
  --cloud TYPE           COMMUNITY, SECURE or ANY (default ANY, by price)
  --max-price USD        skip GPUs above this hourly price (default 3.50; 0.60 with --legacy)
  --max-minutes N        hard limit; the pod deletes itself after this
                         (default 180, 150 with --legacy; setup downloads ~70 GB)
  --branch NAME          branch of this repo to clone on the pod (default main)
  --out-dir DIR          local folder for the launcher log
                         (default: ./test-output/<timestamp>)
  --download             also copy the rendered video from S3 to --out-dir
  --volume ID            RunPod global volume to mount at /workspace instead of a
                         fresh pod volume, so setup (venvs, ~70 GB of weights)
                         survives between runs; only the first run pays for it
                         (default: RUNPOD_VOLUME_ID from the environment or .env).
                         One pod at a time per volume.
  --no-volume            ignore RUNPOD_VOLUME_ID: fresh pod volume, full setup
  --volume-gb N          size of the fresh pod volume when no --volume is used
                         (default 200; 100 with --legacy)
  --image NAME           container image (default: a RunPod PyTorch image)
  --with-echomimic       also install EchoMimic (about 12 GB more)
  --legacy               the older pipeline: Kokoro voice, SadTalker + LivePortrait
                         + MuseTalk, on cheap 16 GB+ GPUs. The default is
                         Qwen3-TTS + LongCat-Video-Avatar 1.6 on an 80 GB GPU.
  --keep                 on success, leave the pod up for poking around.
                         The --max-minutes watchdog still deletes it.
  --cleanup              terminate every avatar-job-* / avatar-test-* pod and exit
  --smoke                quick end-to-end check of the plumbing, no setup or render:
                         cheapest GPU, clone, nvidia-smi and a CUDA matmul, upload
                         a small smoke.txt to S3, terminate. A few minutes and a few
                         cents. Tries every NVIDIA GPU up to $1/hr, cheapest first,
                         Community and Secure, including ones the catalog lists
                         without stock (last). Defaults change to --max-minutes 15,
                         --volume-gb 10, --max-price 1.00.
  --dry-run              show the GPU plan and the pod request, create nothing
  -h, --help             this text

Everything after -- goes to make_video.sh, for example:
  ./runpod/pod_render.sh --s3 s3://bucket -- --motion still
"""


class Die(Exception):
    """Stop with `error: <message>` and exit 1 (the pod still gets torn down)."""


class Stop(BaseException):
    """Raised from a signal handler; carries the exit code."""

    def __init__(self, code: int, reason: str) -> None:
        super().__init__(reason)
        self.code = code
        self.reason = reason


def sleep(seconds: float) -> None:
    time.sleep(seconds * SLEEP_SCALE)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def eprint(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def fmt_num(value) -> str:
    """Print a JSON number the way jq does (1.0 -> 1)."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


# ---------------------------------------------------------------- options


class Options:
    def __init__(self) -> None:
        self.s3 = os.environ.get("AVATAR_S3_URI", "")
        self.gpus: list[str] = []
        self.cloud = "ANY"
        self.max_price = "3.50"
        self.max_minutes = "180"
        self.transcript = ""
        self.branch = "main"
        self.out_dir = ""
        self.download = False
        self.volume_gb = "200"
        self.volume_id = os.environ.get("RUNPOD_VOLUME_ID", "")
        self.image = DEFAULT_IMAGE
        self.setup_args = ["--skip-echomimic", "--skip-legacy"]
        self.render_args: list[str] = []
        self.keep = False
        self.cleanup = False
        self.dry_run = False
        self.smoke = False
        self.legacy = False


def parse_args(argv: list[str]) -> Options:
    o = Options()
    value_flags = {
        "--s3": "s3", "--cloud": "cloud", "--max-price": "max_price", "--max-minutes": "max_minutes",
        "--transcript": "transcript", "--branch": "branch", "--out-dir": "out_dir",
        "--volume-gb": "volume_gb", "--image": "image", "--volume": "volume_id",
    }
    given: set[str] = set()
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in value_flags or arg == "--gpu":
            if i + 1 >= len(argv):
                eprint(USAGE.rstrip("\n"))
                raise Die(f"{arg} needs a value")
            value = argv[i + 1]
            given.add(arg)
            if arg == "--gpu":
                o.gpus.append(value)
            else:
                setattr(o, value_flags[arg], value)
            i += 2
            continue
        if arg == "--download":
            o.download = True
        elif arg == "--with-echomimic":
            o.setup_args = [a for a in o.setup_args if a != "--skip-echomimic"]
        elif arg == "--legacy":
            o.legacy = True
        elif arg == "--no-volume":
            o.volume_id = ""
            given.add(arg)
        elif arg == "--keep":
            o.keep = True
        elif arg == "--cleanup":
            o.cleanup = True
        elif arg == "--dry-run":
            o.dry_run = True
        elif arg == "--smoke":
            o.smoke = True
        elif arg in ("-h", "--help"):
            print(USAGE, end="")
            sys.exit(0)
        elif arg == "--":
            o.render_args = argv[i + 1 :]
            break
        else:
            eprint(USAGE.rstrip("\n"))
            raise Die(f"unknown option {arg}")
        i += 1
    if o.legacy and not o.smoke:
        # The 2023-24 stack: small GPUs, no LongCat or Qwen3 downloads.
        o.setup_args = [a for a in o.setup_args if a != "--skip-legacy"] + ["--skip-longcat"]
        o.render_args = ["--motion", "musetalk", "--tts", "kokoro"] + o.render_args
        for flag, attr, value in (("--max-price", "max_price", "0.60"), ("--max-minutes", "max_minutes", "150"),
                                  ("--volume-gb", "volume_gb", "100")):
            if flag not in given:
                setattr(o, attr, value)
    if o.smoke:
        # Nothing heavy is installed, so a short fuse and a small volume do.
        if "--max-minutes" not in given:
            o.max_minutes = "15"
        if "--volume-gb" not in given:
            o.volume_gb = "10"
        if "--max-price" not in given:
            o.max_price = "1.00"
    o.cloud = o.cloud.upper()
    if o.cloud not in ("COMMUNITY", "SECURE", "ANY"):
        raise Die("--cloud must be COMMUNITY, SECURE or ANY")
    if not re.fullmatch(r"[0-9]+", o.max_minutes) or int(o.max_minutes) < 10:
        raise Die("--max-minutes must be a whole number, at least 10")
    if not re.fullmatch(r"[0-9]+(\.[0-9]+)?", o.max_price):
        raise Die("--max-price must be a number")
    if not re.fullmatch(r"[0-9]+", o.volume_gb):
        raise Die("--volume-gb must be a whole number")
    if "--no-volume" in given and "--volume" in given:
        raise Die("--volume and --no-volume contradict each other")
    if o.volume_id and not re.fullmatch(r"[A-Za-z0-9_-]+", o.volume_id):
        raise Die("--volume must be a RunPod global volume id")
    return o


def load_dotenv(path: Path) -> None:
    """Read KEY=VALUE lines from a .env file into os.environ. Variables
    already set in the environment win. Blank lines, # comments and a
    leading `export ` are allowed; one layer of quotes is stripped."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, sep, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not sep or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        os.environ.setdefault(key, value)


def api_key() -> str:
    key = os.environ.get("RUNPOD_API_KEY", "")
    config = Path.home() / ".runpod" / "config.toml"
    if not key and config.is_file():
        for line in config.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r'^\s*apikey\s*=\s*"(.*)".*$', line)
            if m:
                key = m.group(1)
                break
    if not key:
        raise Die("set RUNPOD_API_KEY (runpod.io > Settings > API Keys) or run: runpodctl config --apiKey ...")
    return key


# -------------------------------------------------------------- API calls


def ssl_context() -> ssl.SSLContext:
    """Default trust store; python.org builds on macOS ship without one, so
    fall back to certifi or the system bundle at /etc/ssl/cert.pem."""
    try:
        import certifi  # type: ignore

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        pass
    ctx = ssl.create_default_context()
    if not ctx.get_ca_certs() and not os.environ.get("SSL_CERT_FILE") and os.path.isfile("/etc/ssl/cert.pem"):
        ctx.load_verify_locations("/etc/ssl/cert.pem")
    return ctx


class Response:
    def __init__(self, status: int, body: str) -> None:
        self.status = status  # 0 means a network error (curl's 000)
        self.body = body

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 400

    @property
    def status_text(self) -> str:
        return f"{self.status:03d}"

    def json(self):
        try:
            return json.loads(self.body)
        except ValueError:
            return None

    def detail(self) -> str:
        data = self.json()
        if isinstance(data, dict):
            for key in ("detail", "title", "message"):
                if data.get(key):
                    return str(data[key])[:400]
        return ""


class RunPodApi:
    def __init__(self, base: str, key: str) -> None:
        self.base = base
        self.key = key
        self.ctx = ssl_context() if base.startswith("https:") else None

    def __call__(self, method: str, path: str, body=None) -> Response:
        data = None
        headers = {"Authorization": f"Bearer {self.key}", "User-Agent": "avatar-pod-render"}
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(self.base + path, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=60, context=self.ctx) as resp:
                return Response(resp.status, resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as exc:
            try:
                text = exc.read().decode("utf-8", errors="replace")
            except Exception:
                text = ""
            return Response(exc.code, text)
        except ssl.SSLCertVerificationError as exc:
            eprint(f"TLS certificate check failed for {self.base}: {exc}. "
                   "Fix: pip3 install certifi (or run Python's 'Install Certificates' command).")
            return Response(0, "")
        except (urllib.error.URLError, OSError, ValueError):
            return Response(0, "")


class Pods:
    """Pod lifecycle calls shared by the render and --cleanup."""

    def __init__(self, api: RunPodApi) -> None:
        self.api = api

    def gone(self, pod_id: str) -> tuple[bool, Response]:
        r = self.api("GET", f"/pods/{pod_id}")
        if r.ok:
            data = r.json() or {}
            return data.get("status") == "TERMINATED", r
        return r.status == 404, r

    def terminate(self, pod_id: str) -> bool:
        for i in range(1, 9):
            self.api("DELETE", f"/pods/{pod_id}")
            sleep(3)
            is_gone, r = self.gone(pod_id)
            if is_gone:
                log(f"pod {pod_id} terminated (confirmed by the API)")
                return True
            log(f"pod {pod_id} still listed (HTTP {r.status_text}), retrying delete ({i}/8)")
            sleep(i * 5)
        could_not_confirm(pod_id)
        return False

    def list_ours(self) -> list[str]:
        pods: list[dict] = []
        cursor = ""
        while True:
            r = self.api("GET", "/pods?limit=500" + (f"&cursor={cursor}" if cursor else ""))
            if not r.ok:
                raise Die(f"could not list pods (HTTP {r.status_text}) {r.detail()}")
            data = r.json() or {}
            pods += data.get("pods") or []
            page = data.get("pagination") or {}
            if page.get("hasNextPage") is not True:
                break
            cursor = str(page.get("nextCursor"))
        return [
            p["id"] for p in pods
            if p.get("status") != "TERMINATED" and str(p.get("name", "")).startswith(CLEANUP_PREFIXES)
        ]

    def find_by_name(self, name: str) -> str:
        r = self.api("GET", "/pods?limit=500")
        if not r.ok:
            return ""
        data = r.json() or {}
        for p in data.get("pods") or []:
            if p.get("name") == name and p.get("status") != "TERMINATED":
                return str(p.get("id") or "")
        return ""

    def cleanup_all(self) -> int:
        ids = self.list_ours()
        if not ids:
            log(f"no {' '.join(p + '*' for p in CLEANUP_PREFIXES)} pods found")
            return 0
        rc = 0
        for pod_id in ids:
            log(f"terminating {pod_id}")
            if not self.terminate(pod_id):
                rc = 1
        return rc


def could_not_confirm(pod_id: str) -> None:
    eprint(f"""
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
  COULD NOT CONFIRM POD {pod_id} IS TERMINATED. It may still be billing.
  Terminate it in the RunPod console (Pods), or run:
    ./runpod/pod_render.sh --cleanup
  Its own watchdog deletes it at the --max-minutes limit regardless.
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!""")


# ------------------------------------------------------------- GPU choice


def gpu_candidates(api: RunPodApi, o: Options) -> list[tuple[str, str, object]]:
    """(cloud, gpu id, price) in the order they are tried."""
    clouds = ["COMMUNITY", "SECURE"] if o.cloud == "ANY" else [o.cloud]
    rows = []
    for c in clouds:
        path = f"/catalog/gpus?include=AVAILABILITY&product=POD&cloud={c}"
        r = api("GET", path)
        # Console keys made with "All" lack catalog:read, while older keys
        # that have it cannot use exec. RUNPOD_CATALOG_API_KEY lets a second
        # key read the catalog only; everything else uses RUNPOD_API_KEY.
        if r.status == 403 and "catalog:read" in r.detail():
            alt = os.environ.get("RUNPOD_CATALOG_API_KEY", "")
            if not alt:
                raise Die("this RunPod API key cannot read the GPU catalog (it lacks catalog:read). "
                          "Set RUNPOD_CATALOG_API_KEY to a key that can (any older full-access key works); "
                          "it is used only to list GPUs.")
            if api.key != alt:
                api = RunPodApi(api.base, alt)
                log("reading the GPU catalog with RUNPOD_CATALOG_API_KEY")
                r = api("GET", path)
        if not r.ok:
            raise Die(f"could not read the GPU catalog (HTTP {r.status_text}) {r.detail()}")
        for g in (r.json() or {}).get("gpus") or []:
            price = (g.get("price") or {}).get("community" if c == "COMMUNITY" else "secure")
            rows.append({
                "cloud": c, "id": g.get("id"), "avail": g.get("availability"), "price": price,
                "ok": g.get("community" if c == "COMMUNITY" else "secure"),
            })

    def priced(row) -> bool:
        return row["ok"] is True and isinstance(row["price"], (int, float)) and row["price"] > 0

    if o.gpus:
        # Keep the caller's order; within a GPU, cheaper cloud first. Stock is
        # not required: the create call is the real test.
        picked = [r for r in rows if priced(r) and r["id"] in o.gpus]
        picked.sort(key=lambda r: (o.gpus.index(r["id"]), r["price"]))
    elif o.smoke:
        # Any CUDA card proves the plumbing. Catalog stock is only a hint, so
        # cards it lists without stock are still tried, after the rest.
        max_price = float(o.max_price)
        picked = [
            r for r in rows
            if priced(r) and r["price"] <= max_price and str(r["id"]).startswith("NVIDIA")
        ]
        picked.sort(key=lambda r: (r["avail"] == "NONE", r["price"]))
    else:
        max_price = float(o.max_price)
        picked = [
            r for r in rows
            if priced(r) and r["avail"] != "NONE" and r["price"] <= max_price
            and r["id"] in (LEGACY_GPUS if o.legacy else LONGCAT_GPUS)
        ]
        picked.sort(key=lambda r: r["price"])
    return [(r["cloud"], r["id"], r["price"]) for r in picked]


# ---------------------------------------------------------------- the pod


def watchdog_cmd(max_minutes: int) -> str:
    """Container start command. The pod deletes itself after max_minutes.

    RUNPOD_POD_ID and RUNPOD_API_KEY (a key scoped to this pod) are set by
    RunPod inside every pod. If every delete fails it stops the container,
    which at least ends GPU billing. Then it hands over to the image's
    normal start script. This stays shell: it runs before anything else.
    """
    secs = max_minutes * 60
    return (
        "mkdir -p /workspace/job; ( sleep " + str(secs) + "; "
        'echo "$(date -u) watchdog: max-minutes reached, deleting pod"; '
        f"for u in {API}/pods/${{RUNPOD_POD_ID}} https://rest.runpod.io/v1/pods/${{RUNPOD_POD_ID}}; do "
        'curl -sf -m 30 -X DELETE -H "Authorization: Bearer ${RUNPOD_API_KEY}" $u && exit 0; done; '
        "runpodctl remove pod ${RUNPOD_POD_ID} || runpodctl pod delete ${RUNPOD_POD_ID} "
        "|| runpodctl stop pod ${RUNPOD_POD_ID} || kill -TERM 1 "
        ") >/workspace/job/watchdog.log 2>&1 & "
        f"echo $(($(date +%s) + {max_minutes} * 60)) > /workspace/job/watchdog.deadline; "
        "if [ -x /start.sh ]; then exec /start.sh; else exec sleep infinity; fi"
    )


def create_body(o: Options, pod_name: str, cloud: str, gpu: str) -> dict:
    return {
        "name": pod_name,
        "image": o.image,
        "cloud": cloud,
        "gpu": {"id": gpu, "count": 1, "minCudaVersion": MIN_CUDA},
        "disk": CONTAINER_GB,
        "mounts": ({"global": [{"volumeId": o.volume_id, "path": "/workspace"}]} if o.volume_id
                   else {"persistent": {"size": int(o.volume_gb), "path": "/workspace"}}),
        "entrypoint": ["bash", "-c", watchdog_cmd(int(o.max_minutes))],
    }


# ------------------------------------------------------- output plumbing


class Tee:
    """Copy a stream to the launcher log. Console write errors (a closed
    terminal) are ignored so teardown keeps running."""

    def __init__(self, stream, logfile) -> None:
        self.stream = stream
        self.logfile = logfile

    def write(self, text: str) -> int:
        try:
            self.logfile.write(text)
            self.logfile.flush()
        except (OSError, ValueError):
            pass
        try:
            self.stream.write(text)
        except (OSError, ValueError):
            pass
        return len(text)

    def flush(self) -> None:
        for s in (self.stream, self.logfile):
            try:
                s.flush()
            except (OSError, ValueError):
                pass

    def isatty(self) -> bool:
        return False


def aws(*args: str, capture: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["aws", *args], stdout=subprocess.PIPE if capture else None,
                          stderr=subprocess.STDOUT if capture else None, check=False)


# ------------------------------------------------------------- the launcher


JOB_EXIT_MESSAGES = {
    12: "could not install the aws CLI on the pod (exit 12)",
    13: "the pod could not write to {uri} (exit 13)",
    14: "the image has no python3 to run the job (exit 14)",
    10: "clone failed on the pod (exit 10); log: {uri}/logs/pod-run.log",
    11: "clone failed on the pod (exit 11); log: {uri}/logs/pod-run.log",
    20: "setup.sh failed (exit 20); log: {uri}/logs/setup.log",
    30: "make_video.sh failed (exit 30); logs: {uri}/logs/ and {uri}/work/",
    31: "make_video.sh failed (exit 31); logs: {uri}/logs/ and {uri}/work/",
    40: "render succeeded but some uploads failed (exit 40); see the log above",
    50: "smoke test: the GPU check failed on the pod (exit 50); log: {uri}/logs/pod-run.log",
}


class Launcher:
    def __init__(self, o: Options, api: RunPodApi) -> None:
        self.o = o
        self.api = api
        self.pods = Pods(api)
        self.max_minutes = int(o.max_minutes)
        self.transcript = Path(o.transcript or REPO_ROOT / "transcripts" / "sample.txt")
        if not o.smoke and not self.transcript.is_file():
            raise Die(f"transcript not found: {self.transcript}")
        self.stamp = time.strftime("%Y%m%d-%H%M%S")
        self.out_dir = Path(o.out_dir or REPO_ROOT / "test-output" / self.stamp)
        self.pod_name = (SMOKE_PREFIX if o.smoke else NAME_PREFIX) + self.stamp
        self.out_name = "smoke" if o.smoke else "render"
        self.out_file = f"{self.out_name}.txt" if o.smoke else f"{self.out_name}.mp4"

        if not o.s3:
            raise Die("say where results go: --s3 s3://BUCKET[/PREFIX], or set AVATAR_S3_URI "
                      "in the repo's .env (cp .env.example .env)")
        m = re.fullmatch(r"s3://([a-z0-9][a-z0-9.-]+[a-z0-9])(/.*)?", o.s3)
        if not m:
            raise Die("--s3 must look like s3://bucket or s3://bucket/prefix")
        self.bucket = m.group(1)
        prefix = m.group(2) or ""
        prefix = prefix[1:] if prefix.startswith("/") else prefix
        prefix = prefix[:-1] if prefix.endswith("/") else prefix
        self.run_key = (prefix + "/" if prefix else "") + f"runs/{self.stamp}" + ("-smoke" if o.smoke else "")
        self.run_uri = f"s3://{self.bucket}/{self.run_key}"
        self.region = "us-east-1"

        # Teardown state.
        self.pod_id = ""
        self.create_attempted = False
        self.transport = ""
        self.last_exec_error = ""
        self.finished = False

    # -------------------------------------------------------------- the job

    def job_config(self) -> dict:
        return {
            "mode": "smoke" if self.o.smoke else "render",
            "pod_name": self.pod_name,
            "branch": self.o.branch,
            "repo_url": REPO_URL,
            "remote_dir": REMOTE_DIR,
            "transcript_name": self.transcript.name,
            "out_name": self.out_name,
            "run_uri": self.run_uri,
            "setup_args": self.o.setup_args,
            "render_args": self.o.render_args,
        }

    def dry_run(self, candidates) -> int:
        print("GPU candidates, tried in order (cloud | gpu | $/hr):")
        for c, g, p in candidates:
            print(f"  {c}|{g}|{fmt_num(p)}")
        print()
        c, g, _ = candidates[0]
        print(f"Pod request (POST {API}/pods), first candidate:")
        print(json.dumps(create_body(self.o, self.pod_name, c, g), indent=2))
        print()
        print(f"Results would go to {self.run_uri}/")
        print()
        print(f"Job that runs detached on the pod: runpod/pod_job.py, with {JOB_DIR}/config.json:")
        print(json.dumps(self.job_config(), indent=2))
        return 0

    # ---------------------------------------------------------- S3 creds

    def s3_credentials(self) -> str:
        r = aws("s3api", "get-bucket-location", "--bucket", self.bucket,
                "--query", "LocationConstraint", "--output", "text")
        text = r.stdout.decode(errors="replace").rstrip("\n")
        if r.returncode != 0:
            raise Die(f"cannot read bucket {self.bucket}: {text}")
        self.region = "us-east-1" if text in ("None", "") else text

        token_seconds = min((self.max_minutes + 30) * 60, 129600)
        policy = json.dumps({
            "Version": "2012-10-17",
            "Statement": [{
                "Effect": "Allow",
                "Action": ["s3:PutObject", "s3:AbortMultipartUpload", "s3:ListMultipartUploadParts"],
                "Resource": f"arn:aws:s3:::{self.bucket}/{self.run_key}/*",
            }],
        }, separators=(",", ":"))
        r = aws("sts", "get-federation-token", "--name", f"avatar-{self.stamp}",
                "--duration-seconds", str(token_seconds), "--policy", policy, "--output", "json")
        text = r.stdout.decode(errors="replace")
        if r.returncode != 0:
            raise Die(f"could not mint scoped S3 credentials (aws sts get-federation-token): {text.rstrip()}")
        try:
            creds = json.loads(text)["Credentials"]
        except (ValueError, KeyError, TypeError):
            raise Die("could not parse the federation token from aws sts get-federation-token") from None
        return (
            f"AWS_ACCESS_KEY_ID={creds['AccessKeyId']}\n"
            f"AWS_SECRET_ACCESS_KEY={creds['SecretAccessKey']}\n"
            f"AWS_SESSION_TOKEN={creds['SessionToken']}\n"
            f"AWS_DEFAULT_REGION={self.region}\n"
        )

    # ------------------------------------------------- talking to the pod

    def rexec(self, cmd: str, quiet: bool = False) -> tuple[int, str]:
        """Run a bash command on the pod through RunPod's exec API (no SSH key
        or public IP needed). Each call must finish within 25 seconds, and
        cmd must stay under 4 KB. Returns (exit code, stdout)."""
        body = {"command": ["bash", "-c", cmd], "timeoutSeconds": 25}
        r = Response(0, "")
        for i in range(1, 7):
            r = self.api("POST", f"/pods/{self.pod_id}/exec", body)
            if r.ok:
                data = r.json() or {}
                out = data.get("stdout") or ""
                if data.get("timedOut"):
                    code = 124
                else:
                    code = data.get("exitCode")
                    code = 1 if code is None else int(code)
                if code != 0:
                    err = str(data.get("stderr") or "").strip()
                    self.last_exec_error = f"exit {code}" + (f": {err[:300]}" if err else "")
                return code, str(out)
            if r.status in (409, 429, 502, 503, 504, 0):
                sleep(i * 3)
                continue
            break
        self.last_exec_error = f"HTTP {r.status_text} {r.detail() or r.body[:300]}".strip()
        if not quiet:
            eprint(f"exec failed: {self.last_exec_error}")
        return 1, ""

    def put_file(self, src: bytes, dst: str, mode: str = "644") -> bool:
        """Copy bytes onto the pod in chunks small enough for one exec call."""
        b64 = base64.b64encode(src).decode()
        first = True
        while b64 or first:
            chunk, b64 = b64[:3000], b64[3000:]
            if first:
                cmd = f"umask 077; printf %s '{chunk}' > '{dst}.b64'"
                first = False
            else:
                cmd = f"printf %s '{chunk}' >> '{dst}.b64'"
            if self.rexec(cmd)[0] != 0:
                return False
        return self.rexec(f"base64 -d '{dst}.b64' > '{dst}' && rm -f '{dst}.b64' && chmod {mode} '{dst}'")[0] == 0

    # ------------------------------------------------------------- phases

    def create_pod(self, candidates) -> None:
        for c, g, price in candidates:
            for attempt in (1, 2, 3):
                log(f"creating {self.pod_name}: {g}, {c}, ${fmt_num(price)}/hr")
                self.create_attempted = True
                r = self.api("POST", "/pods", create_body(self.o, self.pod_name, c, g))
                if r.ok:
                    data = r.json() or {}
                    if r.status == 202:
                        log("request was queued instead of placed; cancelling it")
                        qid = data.get("id")
                        if qid:
                            self.api("DELETE", f"/queued-pods/{qid}")
                        break
                    self.pod_id = str(data.get("id") or "")
                    if not self.pod_id:
                        eprint(r.body)
                        raise Die("create returned no pod id")
                    return
                detail = r.detail()
                if r.status in (400, 403, 404, 409):
                    log(f"  not placed (HTTP {r.status_text}): {detail}")
                    break
                if r.status == 402:
                    raise Die(f"RunPod says the balance is too low (HTTP 402): {detail}")
                if r.status == 422:
                    data = r.json()
                    errors = data.get("errors", data) if isinstance(data, dict) else (data if data is not None else r.body)
                    raise Die(f"RunPod rejected the pod request (HTTP 422): {json.dumps(errors)[:800]}")
                # 429, 5xx or a network error. A timeout can hide a pod that was
                # created anyway, so look for it by name before retrying.
                log(f"  HTTP {r.status_text} {detail}; checking for a half-created pod")
                sleep(10)
                self.pod_id = self.pods.find_by_name(self.pod_name)
                if self.pod_id:
                    return
                sleep(attempt * 10)
        raise Die("no candidate GPU could be placed. If every attempt said the same thing, "
                  "the request itself is wrong; otherwise retry later or raise --max-price.")

    def wait_until_running(self) -> None:
        log("waiting for the container to start")
        status = ""
        info: dict = {}
        for i in range(1, 121):
            r = self.api("GET", f"/pods/{self.pod_id}")
            if r.ok:
                info = r.json() or {}
                status = str(info.get("status") or "")
            if status == "RUNNING":
                break
            if status in ("EXITED", "ERROR", "TERMINATED"):
                raise Die(f"pod went to {status} before it started")
            if i >= 120:
                raise Die(f"pod was still {status or 'unknown'} after 20 minutes")
            sleep(10)
        gpu = (info.get("gpu") or {}).get("id") or "?"
        cost = info["cost"] if info.get("cost") is not None else "?"
        log(f"running on {gpu} in {info.get('dataCenterId') or '?'}, ${fmt_num(cost)}/hr")

        # Log each new reason the probe fails, and keep an eye on the pod
        # itself: a container that crash-loops never answers exec.
        seen = ""
        for i in range(1, 61):
            if self.rexec("true", quiet=True)[0] == 0:
                self.transport = "exec"
                break
            if self.last_exec_error != seen:
                seen = self.last_exec_error
                log(f"  exec not answering yet: {seen}")
            if seen.startswith(("HTTP 401", "HTTP 403")):
                raise Die(f"RunPod refused to run commands on the pod ({seen}). The API key needs "
                          "permission to run commands on pods: create one at runpod.io > Settings > "
                          "API Keys with that access and put it in RUNPOD_API_KEY.")
            if i % 6 == 0:
                r = self.api("GET", f"/pods/{self.pod_id}")
                if r.ok:
                    info = r.json() or {}
                    status = str(info.get("status") or "?")
                    log(f"  pod status {status}, uptime {info.get('uptimeSeconds', '?')}s, "
                        f"last status change: {info.get('lastStatusChange') or '?'}")
                    if status in ("EXITED", "ERROR", "TERMINATED"):
                        raise Die(f"pod went to {status} while waiting for it to answer commands")
            if i >= 60:
                raise Die(f"the pod never answered commands within 10 minutes (last error: {seen or '?'})")
            sleep(10)
        deadline = self.rexec("date -u -d @$(cat /workspace/job/watchdog.deadline) 2>/dev/null || echo MISSING")[1]
        log(f"pod answers; watchdog deadline: {deadline.strip()}")
        if self.rexec(f"pgrep -fx 'sleep {self.max_minutes * 60}' >/dev/null")[0] != 0:
            log("warning: could not confirm the pod watchdog is running; the local trap still deletes the pod")
        key_check = self.rexec(
            'curl -s -o /dev/null -m 20 -w %{http_code} -H "Authorization: Bearer ${RUNPOD_API_KEY}" '
            + API + "/pods/${RUNPOD_POD_ID}"
        )[1]
        log(f"watchdog's pod key can read its own pod: HTTP {key_check.strip() or '?'}")

    def start_job(self, aws_env: str) -> None:
        if self.o.smoke:
            log("smoke test: uploading the job script and scoped S3 credentials")
        else:
            log(f"uploading {self.transcript.name}, the job script and scoped S3 credentials")
            if not self.put_file(self.transcript.read_bytes(), f"{JOB_DIR}/transcript.txt"):
                raise Die("could not copy the transcript")
        if not self.put_file(JOB_SOURCE.read_bytes(), f"{JOB_DIR}/job.py", "755"):
            raise Die("could not copy the job script")
        config = json.dumps(self.job_config(), indent=2).encode()
        if not self.put_file(config, f"{JOB_DIR}/config.json"):
            raise Die("could not copy the job config")
        if not self.put_file(aws_env.encode(), f"{JOB_DIR}/aws.env", "600"):
            raise Die("could not copy the S3 credentials")
        code, _ = self.rexec(
            f"rm -f {JOB_DIR}/rc; if command -v python3 >/dev/null 2>&1; then "
            f"setsid nohup python3 {JOB_DIR}/job.py {JOB_DIR}/config.json >/dev/null 2>&1 < /dev/null & echo started; "
            f"else echo 14 > {JOB_DIR}/rc; fi"
        )
        if code != 0:
            raise Die("could not start the job")
        log("job started; streaming its log")

    def stream_until_done(self) -> int:
        """Stream the pod's log until the job writes its exit code. Hiccups
        are retried; the job itself keeps running on the pod."""
        offset = 0
        misses = 0
        while True:
            sleep(20)
            code, out = self.rexec(f"stat -c %s {JOB_DIR}/run.log 2>/dev/null || echo 0", quiet=True)
            size = out.strip()
            if code == 0 and size.isdigit():
                misses = 0
                total = int(size)
                while total > offset:
                    n = min(total - offset, 400000)
                    code, chunk = self.rexec(f"tail -c +{offset + 1} {JOB_DIR}/run.log | head -c {n}", quiet=True)
                    if code != 0:
                        break
                    sys.stdout.write(chunk)
                    sys.stdout.flush()
                    offset += n
            else:
                misses += 1
                if misses >= 45:
                    raise Die("lost contact with the pod for 15 minutes")
            rc = re.sub(r"[^0-9]", "", self.rexec(f"cat {JOB_DIR}/rc 2>/dev/null", quiet=True)[1])
            if rc:
                print()
                return int(rc)

    def report(self) -> None:
        log(f"artifacts in {self.run_uri}/:")
        r = aws("s3", "ls", "--recursive", f"{self.run_uri}/")
        for line in r.stdout.decode(errors="replace").splitlines():
            parts = line.split(None, 3)
            if len(parts) == 4:
                print(f"  {parts[2]:>10}  {parts[3]}")
        r = aws("s3", "presign", f"{self.run_uri}/{self.out_file}", "--expires-in", "604800",
                "--region", self.region)
        url = r.stdout.decode(errors="replace").strip() if r.returncode == 0 else ""
        if url:
            log(f"7-day link to the {'smoke artifact' if self.o.smoke else 'video'}: {url}")
        if self.o.download:
            r = aws("s3", "cp", "--only-show-errors", "--recursive", "--exclude", "*",
                    "--include", f"{self.out_name}.*", f"{self.run_uri}/", f"{self.out_dir}/", capture=False)
            if r.returncode == 0:
                log(f"downloaded to {self.out_dir}")
        print(f"OUTPUT={self.run_uri}/{self.out_file}")

    def check_volume(self) -> None:
        """The volume must exist, and no other job may be using it: two
        setups or renders in one /workspace would trample each other."""
        r = self.api("GET", f"/global-volumes/{self.o.volume_id}")
        if r.status == 404:
            raise Die(f"global volume {self.o.volume_id} not found (RunPod console > Storage), "
                      "or run with --no-volume")
        if not r.ok:
            raise Die(f"could not read global volume {self.o.volume_id} (HTTP {r.status_text}) {r.detail()}")
        busy = self.pods.list_ours()
        if busy:
            raise Die(f"another avatar pod is still up ({', '.join(busy)}) and may be using volume "
                      f"{self.o.volume_id}. Wait for it, run ./runpod/pod_render.sh --cleanup, "
                      "or use --no-volume.")
        name = (r.json() or {}).get("name") or ""
        log(f"using global volume {self.o.volume_id}{f' ({name})' if name else ''} at /workspace; "
            "setup only installs what is missing")

    def run(self) -> int:
        candidates = gpu_candidates(self.api, self.o)
        if not candidates:
            raise Die(f"no allowed GPU has stock at or under ${self.o.max_price}/hr right now. "
                      "Retry later, raise --max-price, or name one with --gpu.")
        if self.o.dry_run:
            return self.dry_run(candidates)
        if self.o.volume_id:
            self.check_volume()
        print(f"{len(candidates)} GPU candidate(s), tried cheapest first: "
              + ", ".join(f"{g} {c} ${fmt_num(p)}" for c, g, p in candidates[:8])
              + (" ..." if len(candidates) > 8 else ""), flush=True)

        if not shutil.which("aws"):
            raise Die("the aws CLI is not installed (on a Mac: brew install awscli)")
        aws_env = self.s3_credentials()

        self.out_dir.mkdir(parents=True, exist_ok=True)
        logfile = open(self.out_dir / "launcher.log", "a", encoding="utf-8")
        sys.stdout = Tee(sys.__stdout__, logfile)  # type: ignore[assignment]
        sys.stderr = Tee(sys.__stderr__, logfile)  # type: ignore[assignment]
        log(f"results will go to {self.run_uri}/ ({self.region}); launcher log: {self.out_dir}/launcher.log")

        # From here on the pod is torn down however this ends.
        rc = 1
        try:
            install_stop_handlers()
            rc = self.render(candidates, aws_env)
        except Die as exc:
            eprint(f"error: {exc}")
            rc = 1
        except Stop as exc:
            log(exc.reason)
            rc = exc.code
        except KeyboardInterrupt:
            log("interrupted")
            rc = 130
        except BaseException as exc:  # noqa: BLE001 - anything else still tears down
            import traceback

            traceback.print_exc()
            rc = exc.code if isinstance(exc, SystemExit) and isinstance(exc.code, int) else 1
        finally:
            rc = self.teardown(rc)
            logfile.close()
        return rc

    def render(self, candidates, aws_env: str) -> int:
        self.create_pod(candidates)
        log(f"pod {self.pod_id} created; it deletes itself after {self.max_minutes} minutes no matter what")
        self.wait_until_running()
        self.start_job(aws_env)
        rc = self.stream_until_done()
        if rc == 0:
            log("smoke test passed: pod, GPU, clone and S3 upload all work" if self.o.smoke
                else "setup, render and upload succeeded")
        else:
            msg = JOB_EXIT_MESSAGES.get(rc, f"job ended with exit {rc}; log: {{uri}}/logs/pod-run.log")
            raise Die(msg.format(uri=self.run_uri))
        self.finished = True
        self.report()
        return 0

    def teardown(self, rc: int) -> int:
        guard_teardown()
        try:
            if not self.pod_id and self.create_attempted:
                # Stopped while a create call was in flight: the pod may exist
                # (or appear shortly) even though we never saw its id.
                for _ in range(4):
                    self.pod_id = self.pods.find_by_name(self.pod_name)
                    if self.pod_id:
                        break
                    sleep(5)
            if self.pod_id:
                if self.transport:
                    tail = self.rexec("tail -c 4000 /workspace/job/run.log; cat /workspace/job/watchdog.log",
                                      quiet=True)[1]
                    try:
                        (self.out_dir / "pod-run-tail.log").write_text(tail, encoding="utf-8")
                    except OSError:
                        pass
                if self.o.keep and self.finished:
                    log(f"--keep: leaving pod {self.pod_id} up. "
                        f"Its watchdog deletes it at the {self.max_minutes}-minute mark.")
                    log("delete now: ./runpod/pod_render.sh --cleanup")
                else:
                    log(f"terminating pod {self.pod_id}")
                    if not self.pods.terminate(self.pod_id):
                        rc = 1
        except (KeyboardInterrupt, Stop):
            could_not_confirm(self.pod_id or self.pod_name)
            rc = rc or 1
        log(f"launcher exit {rc}")
        aws("s3", "cp", "--only-show-errors", str(self.out_dir / "launcher.log"), f"{self.run_uri}/logs/launcher.log")
        return rc


# ---------------------------------------------------------------- signals

_SIGNALS = {signal.SIGINT: (130, "interrupted"), signal.SIGTERM: (143, "terminated")}
if hasattr(signal, "SIGHUP"):
    _SIGNALS[signal.SIGHUP] = (129, "hangup")


def install_stop_handlers() -> None:
    def handler(signum, _frame):
        code, reason = _SIGNALS[signum]
        raise Stop(code, reason)

    for sig in _SIGNALS:
        signal.signal(sig, handler)


def guard_teardown() -> None:
    """While the pod is being deleted, the first signal is ignored with a
    note; a second one abandons teardown (the pod's watchdog still runs)."""
    seen = {"n": 0}

    def handler(signum, _frame):
        seen["n"] += 1
        if seen["n"] == 1:
            log("still deleting the pod; send the signal again to abandon teardown")
            return
        for sig in _SIGNALS:
            signal.signal(sig, signal.SIG_DFL)
        code, reason = _SIGNALS[signum]
        raise Stop(code, reason)

    for sig in _SIGNALS:
        signal.signal(sig, handler)


# -------------------------------------------------------------------- main


def main(argv: list[str]) -> int:
    try:
        load_dotenv(Path(os.environ.get("AVATAR_ENV_FILE") or REPO_ROOT / ".env"))
        o = parse_args(argv)
        api = RunPodApi(API, api_key())
        if o.cleanup:
            return Pods(api).cleanup_all()
        return Launcher(o, api).run()
    except Die as exc:
        eprint(f"error: {exc}")
        return 1
    except Stop as exc:
        eprint(exc.reason)
        return exc.code
    except KeyboardInterrupt:
        eprint("interrupted")
        return 130


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
