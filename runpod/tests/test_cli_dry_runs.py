"""Dry runs of the pod-side commands: they print plans and touch nothing.

These were checked line for line against the old bash scripts when the
scripts moved to Python; the cases here pin that output.
Run: python3 -m unittest discover runpod/tests
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fakes import env_with  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent


def run(*args: str, **env: str) -> tuple[int, str]:
    proc = subprocess.run(list(args), cwd=ROOT, capture_output=True, text=True, timeout=60,
                          env=env_with(**env))
    return proc.returncode, proc.stdout + proc.stderr


class MakeVideoTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="make-video-test-")).resolve()  # /var -> /private/var on macOS
        (self.tmp / "bin").mkdir()
        ff = self.tmp / "bin" / "ffmpeg"
        ff.write_text("#!/bin/sh\nexit 0\n")
        ff.chmod(0o755)
        self.transcript = self.tmp / "hello.txt"
        self.transcript.write_text("Hello.\n")
        self.path = f"{self.tmp / 'bin'}{os.pathsep}{os.environ['PATH']}"

    def mv(self, *args: str) -> tuple[int, str]:
        return run("./make_video.sh", *args, PATH=self.path)

    def test_default_plan(self) -> None:
        rc, out = self.mv(str(self.transcript), "--dry-run")
        self.assertEqual(rc, 0, out)
        job = ROOT / "work" / "DRYRUN"
        ref = ROOT / "voices" / "ref_persona_c_1.0.wav"
        for expected in (
            "tts=qwen3", "voice=persona_c", "motion=longcat", "resolution=720p", "alpha=both",
            f"{ROOT}/tts-venv/bin/python {ROOT}/tts.py 'Hi there, thanks for stopping by.",
            f"{ref} --text --voice persona_c --speed 1.0",
            f"DRY-RUN {ROOT}/qwen3tts-venv/bin/python {ROOT}/qwen_tts_clone.py {self.transcript} "
            f"{job}/speech.wav --ref-audio {ref} --ref-text 'Hi there,",
            f"DRY-RUN cd {ROOT}/LongCat-Video",
            f"DRY-RUN {ROOT}/longcat-venv/bin/torchrun --standalone --nproc_per_node=1 "
            "run_demo_avatar_single_audio_to_video.py --context_parallel_size=1 "
            f"--checkpoint_dir={ROOT}/models/longcat/LongCat-Video-Avatar-1.6 --stage_1=ai2v "
            f"--input_json={job}/longcat.json --output_dir={job}/lc --model_type avatar-v1.6 "
            "--use_distill --mix_steps=4 --mix_alpha=1.0 --resolution=720p --num_segments=AUTO",
            f'"cond_image": "{ROOT}/persona/face.png", "cond_audio": {{"person1": "{job}/speech.wav"}}',
            "scale=-2:512:flags=lanczos",
            f"--alpha {ROOT}/output/hello.mov --alpha {ROOT}/output/hello.webm",
            f"OUTPUT={ROOT}/output/hello.mp4",
        ):
            self.assertIn(expected, out)
        self.assertNotIn("SadTalker", out)
        self.assertNotIn("MuseTalk", out)
        self.assertFalse(job.exists())

    def test_voice_ref_skips_kokoro(self) -> None:
        ref = self.tmp / "me.wav"
        ref.write_bytes(b"RIFF")
        rc, out = self.mv(str(self.transcript), "--dry-run", "--voice-ref", str(ref),
                          "--voice-ref-text", "Hello there.", "--resolution", "480p")
        self.assertEqual(rc, 0, out)
        self.assertNotIn("tts.py", out)
        self.assertIn(f"--ref-audio {ref} --ref-text 'Hello there.'", out)
        self.assertIn("--resolution=480p", out)

    def test_legacy_plan(self) -> None:
        rc, out = self.mv(str(self.transcript), "--dry-run", "--motion", "musetalk", "--tts", "kokoro")
        self.assertEqual(rc, 0, out)
        job = ROOT / "work" / "DRYRUN"
        for expected in (
            "voice=persona_c", "motion=musetalk", "liveliness=1.3", "alpha=both", "no_enhance=0",
            f"DRY-RUN {ROOT}/tts-venv/bin/python {ROOT}/tts.py {self.transcript} {job}/speech.wav "
            "--voice persona_c --speed 1.0",
            f"DRY-RUN cd {ROOT}/SadTalker",
            "--preprocess crop --size 256 --pose_style 0 --expression_scale 1.0",
            "--driving_option expression-friendly --driving_multiplier 1.3",
            "[2b] Lip sync (MuseTalk 1.5, jaw margin 10)...",
            "--use_float16 --ffmpeg_path " + str(self.tmp / "bin"),
            "scale=-2:512:flags=lanczos",
            f"--alpha {ROOT}/output/hello.mov --alpha {ROOT}/output/hello.webm",
            f"ALPHA={ROOT}/output/hello.webm",
            f"OUTPUT={ROOT}/output/hello.mp4",
        ):
            self.assertIn(expected, out)
        self.assertFalse(job.exists())

    def test_powershell_names_and_still_mode(self) -> None:
        out_file = self.tmp / "o" / "x.mp4"
        rc, out = self.mv(str(self.transcript), str(out_file), "--dry-run", "-Motion", "Still", "-Tts", "Kokoro",
                          "--NoEnhance", "-Voice", "am_puck:0.6,am_liam:0.4", "--background", "none")
        self.assertEqual(rc, 0, out)
        self.assertIn("--still --preprocess full", out)
        self.assertNotIn("gfpgan", out)
        self.assertIn("no_enhance=1", out)
        self.assertIn("alpha=none", out)
        self.assertNotIn("matting", out.lower())
        self.assertIn(f"OUTPUT={out_file}", out)

    def test_errors(self) -> None:
        t = str(self.transcript)
        for args, msg in (
            ([t, "--motion", "dance"], "error: --motion must be longcat, musetalk, natural, or still"),
            ([t, "--tts", "espeak"], "error: --tts must be qwen3 or kokoro"),
            ([t, "--resolution", "1080p"], "error: --resolution must be 480p or 720p"),
            ([t, "--voice-ref", "/nope.wav"], "error: voice reference not found: /nope.wav"),
            ([t, "--voice-ref", t], "error: --voice-ref needs --voice-ref-text"),
            ([t, "--pose-style", "46"], "error: --pose-style must be an integer from 0 to 45"),
            ([t, "--speed", "fast"], "error: --speed must be a number, got fast"),
            ([t, "--output-size", "0"], "error: --output-size must be a positive integer"),
            ([t, "--voice"], "error: --voice needs a value"),
            ([t, "-x"], "error: unknown option -x"),
            ([t, "a", "b"], "error: unexpected argument b"),
            (["/nope.txt"], "error: transcript not found: /nope.txt"),
            ([t, "--face", "/nope.png"], "error: face not found: /nope.png"),
        ):
            rc, out = self.mv("--dry-run", *args)
            self.assertEqual(rc, 1, args)
            self.assertIn(msg, out)

    def test_missing_venv_is_reported(self) -> None:
        rc, out = self.mv(str(self.transcript), "--keep-temp")
        if (ROOT / "tts-venv").exists():
            self.skipTest("a real tts-venv is installed here")
        self.assertEqual(rc, 1)
        self.assertIn("tts-venv/bin/python. Run: bash runpod/setup.sh", out)
        self.assertIn("Job folder kept:", out)
        kept = out.split("Job folder kept: ")[1].split()[0]
        self.assertTrue(Path(kept, "log.txt").is_file())
        import shutil

        shutil.rmtree(kept)


class OtherDryRunsTest(unittest.TestCase):
    def test_setup_dry_run_default(self) -> None:
        rc, out = run("bash", "runpod/setup.sh", "--dry-run", "--skip-echomimic", "--skip-legacy")
        self.assertEqual(rc, 0, out)
        for expected in (
            "DRY-RUN clone https://github.com/meituan-longcat/LongCat-Video.git",
            "skipping SadTalker, LivePortrait and MuseTalk clones",
            "DRY-RUN venv longcat-venv python 3.10 torch==2.6.0+cu124 flash-attn==2.7.4.post1",
            "DRY-RUN venv qwen3tts-venv python 3.12 torch==2.11.0+cu128 torchaudio==2.11.0+cu128",
            "DRY-RUN venv lp-venv python 3.10",
            "DRY-RUN hf meituan-longcat/LongCat-Video-Avatar-1.6",
            "--ignore 'base_model_int8/*'",
            "--ignore 'dit/*'",
            "DRY-RUN hf Qwen/Qwen3-TTS-12Hz-1.7B-Base --to-cache",
            "rvm_resnet50_fp32.torchscript",
        ):
            self.assertIn(expected, out)
        self.assertNotIn("DRY-RUN venv musetalk-venv", out)
        self.assertNotIn("DRY-RUN hf SG161222/RealVisXL", out)

    def test_setup_refuses_skipping_both(self) -> None:
        rc, out = run("bash", "runpod/setup.sh", "--dry-run", "--skip-legacy", "--skip-longcat")
        self.assertEqual(rc, 1)
        self.assertIn("leave nothing to render with", out)

    def test_setup_dry_run(self) -> None:
        rc, out = run("bash", "runpod/setup.sh", "--dry-run", "--skip-echomimic", "--skip-longcat")
        self.assertEqual(rc, 0, out)
        for expected in (
            "DRY-RUN venv tts-venv python 3.12",
            "DRY-RUN venv musetalk-venv python 3.10 torch==2.0.1+cu118 mmcv==2.0.1 chumpy==0.70",
            "skipping echomimic-venv",
            "skipping EchoMimic clone",
            "DRY-RUN clone https://github.com/TMElyralab/MuseTalk.git",
            "DRY-RUN hf hexgrad/Kokoro-82M --to-cache",
            "skipping EchoMimic weights",
            "dry-run only; nothing was installed or downloaded",
        ):
            self.assertIn(expected, out)

    def test_setup_unknown_option(self) -> None:
        rc, out = run("bash", "runpod/setup.sh", "--nope")
        self.assertEqual(rc, 1)
        self.assertIn("error: unknown option --nope", out)

    def test_gen_faces_list(self) -> None:
        rc, out = run("./gen_faces.sh", "--list")
        self.assertEqual(rc, 0, out)
        self.assertIn("faces2: jordan_a, jordan_b", out)

    def test_render_from_mac_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp, "t.txt")
            t.write_text("x")
            rc, out = run(sys.executable, "runpod/render_from_mac.py", str(t), str(Path(tmp, "d", "sam.mp4")),
                          "--dry-run", "--voice", "persona_b",
                          RUNPOD_HOST="root@192.0.2.1", RUNPOD_PORT="40180", RUNPOD_KEY="/k")
        self.assertEqual(rc, 0, out)
        self.assertIn("DRY-RUN scp -P 40180 -o StrictHostKeyChecking=accept-new -i /k", out)
        self.assertIn("'cd /workspace/RunPod && ./make_video.sh /workspace/RunPod/work/inbox/t.txt "
                      "/workspace/RunPod/output/sam.mp4 --voice persona_b'", out)


if __name__ == "__main__":
    unittest.main()
