#!/usr/bin/env python3
"""Transcript -> talking-head video.

Defaults: Sam (persona/face.png), voice persona_c, MuseTalk, liveliness 1.3,
512px, transparent background (mp4 + VP9 webm + ProRes 4444 mov).

Run as ./make_video.sh (repo root) or python3 runpod/make_video.py.
Stdlib only; each stage runs in its own virtualenv.
"""

from __future__ import annotations

import fnmatch
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import avatar_env  # noqa: E402

ROOT = avatar_env.ROOT

USAGE = """\
Usage: ./make_video.sh TRANSCRIPT [OUTPUT] [options]

Defaults: voice persona_c, motion musetalk,
liveliness 1.3, output size 512, background transparent (mp4 + webm + mov).

Options (PowerShell names work too, for example --Voice or -Voice):
  --face PATH              source still (default: persona/face.png, Sam)
  --voice SPEC             Kokoro id, voices/*.pt name, blend, or .pt path
  --speed N                default 1.0
  --motion MODE            musetalk (default), natural, or still
  --pose-style N           SadTalker pose style 0-45 (default 0)
  --expression-scale N     SadTalker expression scale (default 1.0)
  --liveliness N           LivePortrait multiplier (default 1.3)
  --mouth-margin N         MuseTalk jaw margin (default 10)
  --size 256|512           SadTalker render size (default 256)
  --output-size N          final height in px (default 512)
  --background MODE        transparent (default), green, or none
  --alpha MODE             none (default), webm, mov, or both
                           transparent forces both
  --matte-model NAME       resnet50 (default) or mobilenetv3
  --no-enhance             still mode: skip GFPGAN
  --keep-temp              keep the work folder
  --dry-run                print the plan and commands, then exit
"""

# flag -> (attribute, lowercase the value)
VALUE_FLAGS = {
    "--face": ("face", False),
    "--voice": ("voice", False),
    "--speed": ("speed", False),
    "--motion": ("motion", True),
    "--pose-style": ("pose_style", False),
    "--posestyle": ("pose_style", False),
    "--expression-scale": ("expression_scale", False),
    "--expressionscale": ("expression_scale", False),
    "--liveliness": ("liveliness", False),
    "--mouth-margin": ("mouth_margin", False),
    "--mouthmargin": ("mouth_margin", False),
    "--size": ("size", False),
    "--output-size": ("output_size", False),
    "--outputsize": ("output_size", False),
    "--background": ("background", True),
    "--alpha": ("alpha", True),
    "--matte-model": ("matte_model", True),
    "--mattemodel": ("matte_model", True),
    "--output": ("output", False),
    "--transcript": ("transcript", False),
}
# Canonical name used in "needs a value" errors.
FLAG_NAMES = {
    "--posestyle": "--pose-style",
    "--expressionscale": "--expression-scale",
    "--mouthmargin": "--mouth-margin",
    "--outputsize": "--output-size",
    "--mattemodel": "--matte-model",
}

NUMBER = re.compile(r"[0-9]+([.][0-9]+)?")
INTEGER = re.compile(r"[0-9]+")


class Options:
    def __init__(self) -> None:
        self.transcript = ""
        self.output = ""
        self.face = ""
        self.voice = "persona_c"
        self.speed = "1.0"
        self.motion = "musetalk"
        self.pose_style = "0"
        self.expression_scale = "1.0"
        self.no_enhance = False
        self.size = "256"
        self.keep_temp = False
        self.output_size = "512"
        self.background = "transparent"
        self.alpha = "none"
        self.matte_model = "resnet50"
        self.liveliness = "1.3"
        self.mouth_margin = "10"
        self.dry_run = False


def fail(message: str) -> None:
    print(f"error: {message}", file=sys.stderr)
    sys.exit(1)


def canon_flag(arg: str) -> str:
    """Lowercase, and turn PowerShell-style -Voice into --voice."""
    raw = arg.lower()
    if raw == "--" or (len(raw) == 2 and raw[0] == "-" and raw[1] != "-"):
        return raw
    if raw.startswith("-") and not raw.startswith("--"):
        raw = "-" + raw
    return raw


def parse_args(argv: list[str]) -> Options:
    opts = Options()

    def positional(value: str) -> None:
        if not opts.transcript:
            opts.transcript = value
        elif not opts.output:
            opts.output = value
        else:
            fail(f"unexpected argument {value}")

    i = 0
    while i < len(argv):
        arg = argv[i]
        flag = canon_flag(arg)
        if flag in ("--help", "-h"):
            print(USAGE, end="")
            sys.exit(0)
        elif flag in ("--dry-run", "--dryrun"):
            opts.dry_run = True
        elif flag in ("--keep-temp", "--keeptemp"):
            opts.keep_temp = True
        elif flag in ("--no-enhance", "--noenhance"):
            opts.no_enhance = True
        elif flag in VALUE_FLAGS:
            attr, lower = VALUE_FLAGS[flag]
            if i + 1 >= len(argv):
                fail(f"{FLAG_NAMES.get(flag, flag)} needs a value")
            value = argv[i + 1]
            setattr(opts, attr, value.lower() if lower else value)
            i += 1
        elif flag == "--":
            for rest in argv[i + 1 :]:
                positional(rest)
            break
        elif flag.startswith("-"):
            print(f"error: unknown option {arg}", file=sys.stderr)
            print("run ./make_video.sh --help", file=sys.stderr)
            sys.exit(1)
        else:
            positional(arg)
        i += 1
    return opts


def strip_ext(path: str) -> str:
    """bash ${path%.*} on the file name: drop the last extension."""
    head, tail = os.path.split(path)
    if "." in tail:
        tail = tail[: tail.rfind(".")]
    return os.path.join(head, tail) if head else tail


def validate(opts: Options) -> None:
    if not opts.transcript:
        print(USAGE, end="", file=sys.stderr)
        sys.exit(1)
    if not os.path.isfile(opts.transcript):
        fail(f"transcript not found: {opts.transcript}")
    opts.transcript = os.path.realpath(opts.transcript)

    if not opts.face:
        opts.face = str(ROOT / "persona" / "face.png")
    if not os.path.isfile(opts.face):
        fail(f"face not found: {opts.face}")
    opts.face = os.path.realpath(opts.face)

    if not opts.output:
        stem = os.path.basename(opts.transcript)
        if "." in stem:
            stem = stem[: stem.rfind(".")]
        opts.output = str(ROOT / "output" / f"{stem}.mp4")
    opts.output = os.path.realpath(opts.output)

    if opts.motion not in ("musetalk", "natural", "still"):
        fail("--motion must be musetalk, natural, or still")
    if opts.background not in ("transparent", "green", "none"):
        fail("--background must be transparent, green, or none")
    if opts.alpha not in ("none", "webm", "mov", "both"):
        fail("--alpha must be none, webm, mov, or both")
    if opts.matte_model not in ("resnet50", "mobilenetv3"):
        fail("--matte-model must be resnet50 or mobilenetv3")
    if opts.size not in ("256", "512"):
        fail("--size must be 256 or 512")
    if not INTEGER.fullmatch(opts.pose_style) or int(opts.pose_style) > 45:
        fail("--pose-style must be an integer from 0 to 45")
    for name, value in (
        ("--speed", opts.speed),
        ("--expression-scale", opts.expression_scale),
        ("--liveliness", opts.liveliness),
    ):
        if not NUMBER.fullmatch(value):
            fail(f"{name} must be a number, got {value}")
    if not INTEGER.fullmatch(opts.mouth_margin):
        fail("--mouth-margin must be an integer >= 0")
    if not INTEGER.fullmatch(opts.output_size) or int(opts.output_size) < 1:
        fail("--output-size must be a positive integer")

    # A transparent background always writes both alpha files.
    if opts.background == "transparent":
        opts.alpha = "both"


class Job:
    """The work folder, the log, and how commands run (or are printed)."""

    def __init__(self, opts: Options) -> None:
        self.opts = opts
        self.dry_run = opts.dry_run
        if self.dry_run:
            self.dir = ROOT / "work" / "DRYRUN"
        else:
            stamp = time.strftime("%Y%m%d_%H%M%S")
            self.dir = ROOT / "work" / f"{stamp}_{secrets.randbits(24):06x}"
            self.dir.mkdir(parents=True, exist_ok=True)
            Path(opts.output).parent.mkdir(parents=True, exist_ok=True)
            (self.dir / "log.txt").write_text(
                f"transcript={opts.transcript}\n"
                f"output={opts.output}\n"
                f"face={opts.face}\n"
                f"voice={opts.voice}\n"
                f"motion={opts.motion}\n",
                encoding="utf-8",
            )
        self.log = self.dir / "log.txt"

    def require_py(self, name: str) -> str:
        py = avatar_env.venv_python(name)
        if not self.dry_run and not os.access(py, os.X_OK):
            fail(f"missing {py}. Run: bash runpod/setup.sh")
        return str(py)

    def run(self, args: list[str], cwd: Path | None = None) -> None:
        args = [str(a) for a in args]
        if self.dry_run:
            if cwd is not None:
                print(f"DRY-RUN cd {cwd}")
            print("DRY-RUN " + avatar_env.quote(args))
            return
        out = self.dir / ".cmd.out"
        with open(out, "wb") as fh:
            try:
                rc = subprocess.call(args, stdout=fh, stderr=subprocess.STDOUT, cwd=cwd)
            except OSError as exc:
                fh.write(f"{args[0]}: {exc}\n".encode())
                rc = 127
        # Drop progress-bar lines, keep the rest.
        kept = [
            line
            for line in out.read_bytes().splitlines(keepends=True)
            if b"%|" not in line and "━".encode() not in line
        ]
        with open(self.log, "ab") as fh:
            fh.writelines(kept)
        out.unlink()
        if rc != 0:
            print(f"command failed (exit {rc}):", file=sys.stderr)
            print(" " + avatar_env.quote(args), file=sys.stderr)
            print(f"see {self.log}", file=sys.stderr)
            tail = self.log.read_bytes().splitlines(keepends=True)[-40:]
            sys.stderr.flush()
            sys.stderr.buffer.write(b"".join(tail))
            sys.stderr.flush()
            sys.exit(1)


def newest_mp4(folder: Path, exclude: str = "") -> str:
    if not folder.is_dir():
        return ""
    found = [
        p
        for p in folder.iterdir()
        if p.is_file() and p.name.endswith(".mp4") and not (exclude and fnmatch.fnmatchcase(p.name, exclude))
    ]
    if not found:
        return ""
    return str(max(found, key=lambda p: p.stat().st_mtime))


def first_named(folder: Path, name: str) -> str:
    for dirpath, _dirs, files in os.walk(folder):
        if name in files:
            return os.path.join(dirpath, name)
    return ""


def render(opts: Options, job: Job, ff: str) -> None:
    jd = job.dir
    started = time.time()
    print(f"[1/3] TTS (Kokoro, voice {opts.voice})...")
    wav = str(jd / "speech.wav")
    job.run([job.require_py("tts-venv"), ROOT / "tts.py", opts.transcript, wav,
             "--voice", opts.voice, "--speed", opts.speed])

    if opts.motion == "still":
        print("[2/3] Talking head (SadTalker, still)...")
        still_args = [
            job.require_py("sadtalker-venv"), "inference.py",
            "--driven_audio", wav,
            "--source_image", opts.face,
            "--result_dir", jd / "st",
            "--still",
            "--preprocess", "full",
            "--size", opts.size,
            "--expression_scale", opts.expression_scale,
        ]
        if not opts.no_enhance:
            still_args += ["--enhancer", "gfpgan"]
        job.run(still_args, cwd=ROOT / "SadTalker")
        vid = str(jd / "st" / "talking.mp4") if job.dry_run else newest_mp4(jd / "st")
    else:
        print(f"[2/3] Talking head (SadTalker motion, pose {opts.pose_style} -> LivePortrait)...")
        job.run([
            job.require_py("sadtalker-venv"), "inference.py",
            "--driven_audio", wav,
            "--source_image", opts.face,
            "--result_dir", jd / "st",
            "--preprocess", "crop",
            "--size", opts.size,
            "--pose_style", opts.pose_style,
            "--expression_scale", opts.expression_scale,
        ], cwd=ROOT / "SadTalker")
        if job.dry_run:
            drv = str(jd / "st" / "driving.mp4")
        else:
            drv = newest_mp4(jd / "st")
            if not drv:
                fail(f"SadTalker produced no driving video. See {job.log}")
        job.run([
            job.require_py("lp-venv"), "inference.py",
            "-s", opts.face,
            "-d", drv,
            "-o", jd / "lp",
            "--driving_option", "expression-friendly",
            "--driving_multiplier", opts.liveliness,
        ], cwd=ROOT / "LivePortrait")
        vid = str(jd / "lp" / "talking.mp4") if job.dry_run else newest_mp4(jd / "lp", "*_concat*")
        if opts.motion == "musetalk":
            if not job.dry_run and not vid:
                fail(f"LivePortrait produced no video. See {job.log}")
            print(f"[2b] Lip sync (MuseTalk 1.5, jaw margin {opts.mouth_margin})...")
            lp_scaled = str(jd / "lp_scaled.mp4")
            job.run([ff, "-y", "-loglevel", "error", "-i", vid, "-vf", "fps=25", "-an",
                     "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", lp_scaled])
            if '"' in lp_scaled or '"' in wav:
                fail("paths contain a double quote; MuseTalk's yaml cannot quote them")
            if job.dry_run:
                print(f"DRY-RUN write {jd / 'mt.yaml'} (video={lp_scaled}, audio={wav})")
            else:
                (jd / "mt.yaml").write_text(
                    f'task_0:\n video_path: "{lp_scaled}"\n audio_path: "{wav}"\n', encoding="utf-8"
                )
            job.run([
                job.require_py("musetalk-venv"),
                "-m", "scripts.inference",
                "--inference_config", jd / "mt.yaml",
                "--result_dir", jd / "mt",
                "--unet_model_path", "models/musetalkV15/unet.pth",
                "--unet_config", "models/musetalkV15/musetalk.json",
                "--version", "v15",
                "--use_float16",
                "--ffmpeg_path", os.path.dirname(ff),
                "--output_vid_name", "mt.mp4",
                "--extra_margin", opts.mouth_margin,
            ], cwd=ROOT / "MuseTalk")
            if job.dry_run:
                vid = str(jd / "mt" / "v15" / "mt.mp4")
            else:
                vid = first_named(jd / "mt", "mt.mp4")
                if not vid:
                    fail(f"MuseTalk produced no video. See {job.log}")

    if not job.dry_run and not vid:
        fail(f"no video produced. See {job.log}")

    print("[3/3] Encoding H.264/AAC...")
    need_matte = opts.background != "none" or opts.alpha != "none"
    enc = str(jd / "scaled.mp4") if need_matte else opts.output
    job.run([
        ff, "-y", "-loglevel", "error",
        "-i", vid, "-i", wav,
        "-map", "0:v:0", "-map", "1:a:0",
        "-vf", f"scale=-2:{opts.output_size}:flags=lanczos",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart",
        enc,
    ])

    if need_matte:
        print(f"[3b] Background matting (RobustVideoMatting {opts.matte_model})...")
        matte_args = [
            job.require_py("lp-venv"), ROOT / "matte.py", enc, wav,
            "--ffmpeg", ff, "--model", opts.matte_model,
        ]
        if opts.background == "green":
            matte_args += ["--green", opts.output]
        elif job.dry_run:
            print("DRY-RUN cp " + avatar_env.quote([enc, opts.output]))
        else:
            shutil.copyfile(enc, opts.output)
        base = strip_ext(opts.output)
        alpha_files = {
            "mov": [base + ".mov"],
            "webm": [base + ".webm"],
            "both": [base + ".mov", base + ".webm"],
            "none": [],
        }[opts.alpha]
        for path in alpha_files:
            matte_args += ["--alpha", path]
        matte_started = time.time()
        job.run(matte_args)
        if not job.dry_run:
            print(f"Matting took {int(time.time() - matte_started)}s")
        for path in alpha_files:
            print(f"ALPHA={path}")

    if not job.dry_run:
        print(f"Done in {int(time.time() - started)}s")


def main(argv: list[str]) -> int:
    sys.stdout.reconfigure(line_buffering=True)  # type: ignore[attr-defined]
    avatar_env.load()
    opts = parse_args(argv)
    validate(opts)

    ff = avatar_env.ffmpeg()
    if not ff:
        if opts.dry_run:
            ff = "ffmpeg"
        else:
            fail("ffmpeg not found. Run: bash runpod/setup.sh")
    if "/" in ff:
        avatar_env.prepend_path(os.path.dirname(ff))

    job = Job(opts)
    for key in ("face", "voice", "motion", "liveliness", "output_size", "background", "alpha",
                "size", "pose_style", "expression_scale", "mouth_margin", "matte_model", "speed"):
        print(f"{key}={getattr(opts, key)}")
    print(f"no_enhance={int(opts.no_enhance)}")

    try:
        render(opts, job, ff)
    except BaseException as exc:
        failed = not (isinstance(exc, SystemExit) and exc.code in (0, None))
        if failed and not job.dry_run and job.dir.is_dir():
            print(f"Job folder kept: {job.dir}", file=sys.stderr)
        raise

    if not job.dry_run and not opts.keep_temp:
        shutil.rmtree(job.dir, ignore_errors=True)
    print(f"OUTPUT={opts.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
