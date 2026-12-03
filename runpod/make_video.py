#!/usr/bin/env python3
"""Transcript -> talking-head video.

Defaults: Sam (persona/face.png), Qwen3-TTS cloning the Kokoro persona_c
voice, LongCat-Video-Avatar 1.6 at 720p, 512px output, transparent background
(mp4 + VP9 webm + ProRes 4444 mov). The older SadTalker/LivePortrait/MuseTalk
stack is still there: --motion musetalk|natural|still with --tts kokoro.

Run as ./make_video.sh (repo root) or python3 runpod/make_video.py.
Stdlib only; each stage runs in its own virtualenv.
"""

from __future__ import annotations

import fnmatch
import json
import math
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import avatar_env  # noqa: E402

ROOT = avatar_env.ROOT

USAGE = """\
Usage: ./make_video.sh TRANSCRIPT [OUTPUT] [options]

Defaults: tts qwen3 (cloning Kokoro persona_c), motion longcat at 720p,
output size 512, background transparent (mp4 + webm + mov).

Options (PowerShell names work too, for example --Voice or -Voice):
  --face PATH              source still (default: persona/face.png, Sam)
  --tts ENGINE             qwen3 (default) or kokoro
  --voice SPEC             Kokoro id, voices/*.pt name, blend, or .pt path.
                           With qwen3 this is the voice it clones, unless
                           --voice-ref is given.
  --voice-ref WAV          qwen3: clone this recording instead (5-15 s, clean)
  --voice-ref-text TEXT    qwen3: exact words spoken in --voice-ref
  --speed N                Kokoro speed, default 1.0
  --motion MODE            longcat (default), musetalk, natural, or still
  --resolution R           longcat: 720p (default) or 480p
  --prompt TEXT            longcat: scene description it is conditioned on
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
    "--tts": ("tts", True),
    "--voice-ref": ("voice_ref", False),
    "--voiceref": ("voice_ref", False),
    "--voice-ref-text": ("voice_ref_text", False),
    "--voicereftext": ("voice_ref_text", False),
    "--resolution": ("resolution", True),
    "--prompt": ("prompt", False),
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
    "--voiceref": "--voice-ref",
    "--voicereftext": "--voice-ref-text",
}

# What Kokoro says to make the reference clip Qwen3-TTS clones (about 10 s).
REF_TEXT = ("Hi there, thanks for stopping by. Today I want to walk you through something "
            "simple, practical, and genuinely useful, one clear step at a time.")
DEFAULT_PROMPT = ("A person speaks directly to the camera with natural facial expressions, subtle head "
                  "movement and blinking. Head and shoulders framing, steady camera, plain background.")
# LongCat-Video-Avatar: 93 frames for the first segment, 80 more per
# continuation segment, at 25 fps.
LC_FPS, LC_FIRST, LC_NEXT = 25, 93, 80

NUMBER = re.compile(r"[0-9]+([.][0-9]+)?")
INTEGER = re.compile(r"[0-9]+")


class Options:
    def __init__(self) -> None:
        self.transcript = ""
        self.output = ""
        self.face = ""
        self.voice = "persona_c"
        self.tts = "qwen3"
        self.voice_ref = ""
        self.voice_ref_text = ""
        self.speed = "1.0"
        self.motion = "longcat"
        self.resolution = "720p"
        self.prompt = DEFAULT_PROMPT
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

    if opts.motion not in ("longcat", "musetalk", "natural", "still"):
        fail("--motion must be longcat, musetalk, natural, or still")
    if opts.tts not in ("qwen3", "kokoro"):
        fail("--tts must be qwen3 or kokoro")
    if opts.resolution not in ("480p", "720p"):
        fail("--resolution must be 480p or 720p")
    if opts.voice_ref:
        if opts.tts != "qwen3":
            fail("--voice-ref needs --tts qwen3")
        if not os.path.isfile(opts.voice_ref):
            fail(f"voice reference not found: {opts.voice_ref}")
        if not opts.voice_ref_text.strip():
            fail("--voice-ref needs --voice-ref-text with the exact words spoken in it")
        opts.voice_ref = os.path.realpath(opts.voice_ref)
    if not opts.prompt.strip():
        fail("--prompt must not be empty")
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
                f"tts={opts.tts}\n"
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


def wav_seconds(path: str) -> float:
    with wave.open(path, "rb") as w:
        return w.getnframes() / float(w.getframerate())


def longcat_segments(seconds: float) -> int:
    """Segments needed so the generated video covers the whole clip."""
    frames = math.ceil(seconds * LC_FPS)
    if frames <= LC_FIRST:
        return 1
    return 1 + math.ceil((frames - LC_FIRST) / LC_NEXT)


def speech(opts: Options, job: Job, wav: str) -> None:
    if opts.tts == "kokoro":
        print(f"[1/3] TTS (Kokoro, voice {opts.voice})...")
        job.run([job.require_py("tts-venv"), ROOT / "tts.py", opts.transcript, wav,
                 "--voice", opts.voice, "--speed", opts.speed])
        return
    if opts.voice_ref:
        ref, ref_text = opts.voice_ref, opts.voice_ref_text
        print(f"[1/3] TTS (Qwen3-TTS 1.7B, cloning {os.path.basename(ref)})...")
    else:
        # Kokoro says a fixed line in the chosen voice once; Qwen3 clones it.
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", opts.voice)
        ref, ref_text = str(ROOT / "voices" / f"ref_{safe}_{opts.speed}.wav"), REF_TEXT
        print(f"[1/3] TTS (Qwen3-TTS 1.7B, cloning Kokoro {opts.voice})...")
        if job.dry_run or not os.path.isfile(ref):
            if not job.dry_run:
                os.makedirs(os.path.dirname(ref), exist_ok=True)
            job.run([job.require_py("tts-venv"), ROOT / "tts.py", REF_TEXT, ref, "--text",
                     "--voice", opts.voice, "--speed", opts.speed])
    job.run([job.require_py("qwen3tts-venv"), ROOT / "qwen_tts_clone.py", opts.transcript, wav,
             "--ref-audio", ref, "--ref-text", ref_text])


def longcat(opts: Options, job: Job, wav: str) -> str:
    """Face still + speech -> talking video (with audio) via LongCat-Video-Avatar 1.6."""
    jd = job.dir
    if job.dry_run:
        segments = "AUTO"
    else:
        segments = str(longcat_segments(wav_seconds(wav)))
    print(f"[2/3] Talking head (LongCat-Video-Avatar 1.6, {opts.resolution}, {segments} segment(s))...")
    spec = {"prompt": opts.prompt, "cond_image": opts.face, "cond_audio": {"person1": wav}}
    spec_path = jd / "longcat.json"
    if job.dry_run:
        print(f"DRY-RUN write {spec_path} ({json.dumps(spec)})")
    else:
        spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    ckpt = ROOT / "models" / "longcat" / "LongCat-Video-Avatar-1.6"
    py = job.require_py("longcat-venv")
    # Single GPU. Settings from the 1.6 model card: distilled 8 steps that
    # mix the two LoRAs (mix_steps 4, mix_alpha 1.0).
    job.run([
        os.path.join(os.path.dirname(py), "torchrun"), "--standalone", "--nproc_per_node=1",
        "run_demo_avatar_single_audio_to_video.py",
        "--context_parallel_size=1",
        f"--checkpoint_dir={ckpt}",
        "--stage_1=ai2v",
        f"--input_json={spec_path}",
        f"--output_dir={jd / 'lc'}",
        "--model_type", "avatar-v1.6",
        "--use_distill", "--mix_steps=4", "--mix_alpha=1.0",
        f"--resolution={opts.resolution}",
        f"--num_segments={segments}",
        "--ref_img_index=10", "--mask_frame_range=0",
    ], cwd=ROOT / "LongCat-Video")
    if job.dry_run:
        return str(jd / "lc" / "video.mp4")
    vid = newest_mp4(jd / "lc")
    if not vid:
        fail(f"LongCat-Video-Avatar produced no video. See {job.log}")
    return vid


def render(opts: Options, job: Job, ff: str) -> None:
    jd = job.dir
    started = time.time()
    wav = str(jd / "speech.wav")
    speech(opts, job, wav)

    if opts.motion == "longcat":
        vid = longcat(opts, job, wav)
    elif opts.motion == "still":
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
    for key in ("face", "tts", "voice", "voice_ref", "motion", "resolution", "liveliness", "output_size", "background", "alpha",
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
