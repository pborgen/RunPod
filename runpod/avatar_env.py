"""Shared paths and environment for the pod-side scripts.

Imported by make_video.py, setup_pod.py, download_weights.py and gen_faces.py.
Stdlib only, Python 3.8+.
"""

from __future__ import annotations

import os
import shlex
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT / "runpod" / "env.local.sh"


def read_env_file(path: Path) -> dict[str, str]:
    """Parse the `export KEY=VALUE` lines that setup_pod.py writes.

    Values are shell-quoted; `$PATH` / `${PATH}` references are expanded
    against the current environment, the same way `source` would.
    """
    values: dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return values
    for raw in text.splitlines():
        line = raw.strip()
        if not line.startswith("export ") or "=" not in line:
            continue
        key, _, value = line[len("export ") :].partition("=")
        key = key.strip()
        try:
            parts = shlex.split(value, comments=True)
        except ValueError:
            continue
        values[key] = os.path.expandvars(parts[0] if parts else "")
        os.environ[key] = values[key]
    return values


def load() -> None:
    """Set the cache and tool paths every pipeline step expects."""
    if ENV_FILE.is_file():
        read_env_file(ENV_FILE)
    env = os.environ
    env.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
    env.setdefault("HUGGINGFACE_HUB_CACHE", str(Path(env["HF_HOME"]) / "hub"))
    env.setdefault("TORCH_HOME", str(ROOT / ".cache" / "torch"))
    env.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))
    env["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    env.setdefault("PYTHONWARNINGS", "ignore")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env["PYTHONUNBUFFERED"] = "1"
    if (ROOT / ".tools" / "bin").is_dir():
        prepend_path(ROOT / ".tools" / "bin", ROOT / ".tools" / "ffmpeg")


def prepend_path(*dirs: Path | str) -> None:
    parts = [str(d) for d in dirs]
    current = os.environ.get("PATH", "")
    os.environ["PATH"] = os.pathsep.join(parts + ([current] if current else []))


def ffmpeg() -> str:
    """The repo's static ffmpeg, else the one on PATH, else ''."""
    local = ROOT / ".tools" / "ffmpeg" / "ffmpeg"
    if local.is_file() and os.access(local, os.X_OK):
        return str(local)
    return shutil.which("ffmpeg") or ""


def venv_python(name: str) -> Path:
    return ROOT / name / "bin" / "python"


def quote(args: list[str] | tuple[str, ...]) -> str:
    return " ".join(shlex.quote(str(a)) for a in args)
