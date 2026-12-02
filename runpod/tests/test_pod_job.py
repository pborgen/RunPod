"""pod_job.py (the on-pod job) against a stub repo and a fake aws CLI.

Checks the exit codes the launcher relies on, what gets uploaded, and that
the S3 credentials file is removed when the job ends.
Run: python3 -m unittest discover runpod/tests
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fakes import env_with, install_fake_aws, read_aws_keys  # noqa: E402

JOB = Path(__file__).resolve().parent.parent / "pod_job.py"

SETUP_SH = """#!/bin/sh
echo "setup args: $*"
exit ${STUB_SETUP_RC:-0}
"""
MAKE_VIDEO_SH = """#!/bin/sh
echo "render args: $*"
[ -n "$STUB_RENDER_RC" ] && exit "$STUB_RENDER_RC"
mkdir -p work/20261202_000000_abcdef
echo log > work/20261202_000000_abcdef/log.txt
[ -n "$STUB_NO_OUTPUT" ] && exit 0
mkdir -p "$(dirname "$2")"
echo mp4 > "$2"
echo webm > "${2%.mp4}.webm"
exit 0
"""


def git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                   env=env_with(GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.invalid",
                                GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@example.invalid"))


class PodJobTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="pod-job-test-"))
        repo = self.tmp / "origin"
        (repo / "runpod").mkdir(parents=True)
        (repo / "runpod" / "setup.sh").write_text(SETUP_SH)
        (repo / "make_video.sh").write_text(MAKE_VIDEO_SH)
        (repo / "make_video.sh").chmod(0o755)
        git(repo, "init", "-q", "-b", "main")
        git(repo, "add", ".")
        git(repo, "commit", "-q", "-m", "stub")
        self.repo = repo
        self.job_dir = self.tmp / "job"
        self.job_dir.mkdir()
        (self.job_dir / "transcript.txt").write_text("Hi.\n")
        (self.job_dir / "aws.env").write_text("AWS_ACCESS_KEY_ID=ASIAFAKE\nAWS_SECRET_ACCESS_KEY=s/+=\n")
        self.awscli = self.tmp / "awscli"
        install_fake_aws(self.awscli / "bin")
        self.s3 = self.tmp / "s3"
        self.aws_log = self.tmp / "aws.log"

    def run_job(self, mode: str = "render", **env: str) -> int:
        config = {
            "mode": mode,
            "pod_name": "avatar-job-test", "branch": "main", "repo_url": str(self.repo),
            "remote_dir": str(self.tmp / "RunPod"), "transcript_name": "my script.txt",
            "out_name": "smoke" if mode == "smoke" else "render", "run_uri": "s3://bucket/runs/20261202-000000",
            "setup_args": ["--skip-echomimic"], "render_args": ["--voice", "persona_b"],
            "job_dir": str(self.job_dir), "awscli_dir": str(self.awscli),
        }
        cfg = self.job_dir / "config.json"
        cfg.write_text(json.dumps(config))
        env.setdefault("PATH", os.environ["PATH"])
        proc = subprocess.run([sys.executable, str(JOB), str(cfg)], timeout=120,
                              env=env_with(FAKE_AWS_LOG=str(self.aws_log), FAKE_S3_DIR=str(self.s3), **env))
        rc_file = (self.job_dir / "rc").read_text().strip()
        self.assertEqual(int(rc_file), proc.returncode, self.log())
        self.assertFalse((self.job_dir / "aws.env").exists(), "credentials must be removed")
        return proc.returncode

    def log(self) -> str:
        return (self.job_dir / "run.log").read_text()

    def uploaded(self) -> list[str]:
        return sorted(str(p.relative_to(self.s3)) for p in self.s3.rglob("*") if p.is_file())

    def test_success(self) -> None:
        self.assertEqual(self.run_job(), 0, self.log())
        log = self.log()
        self.assertIn("setup args: --skip-echomimic", log)
        self.assertIn("render args: work/inbox/my script.txt output/render.mp4 --voice persona_b", log)
        self.assertIn("job exit 0", log)
        self.assertEqual(self.uploaded(), [
            "runs/20261202-000000/logs/pod-run.log",
            "runs/20261202-000000/logs/setup.log",
            "runs/20261202-000000/logs/started.txt",
            "runs/20261202-000000/render.mp4",
            "runs/20261202-000000/render.webm",
            "runs/20261202-000000/work/20261202_000000_abcdef/log.txt",
        ])
        self.assertIn("setup args", (self.job_dir / "setup.log").read_text())
        # The aws CLI got the scoped credentials from aws.env.
        self.assertEqual(read_aws_keys(self.aws_log), {"ASIAFAKE"})

    def test_setup_failure(self) -> None:
        self.assertEqual(self.run_job(STUB_SETUP_RC="3"), 20)
        self.assertIn("runs/20261202-000000/logs/setup.log", self.uploaded())

    def test_render_failure(self) -> None:
        self.assertEqual(self.run_job(STUB_RENDER_RC="1"), 30)

    def test_render_without_output(self) -> None:
        self.assertEqual(self.run_job(STUB_NO_OUTPUT="1"), 31)
        self.assertIn("wrote no render.mp4", self.log())

    def test_s3_not_writable(self) -> None:
        self.assertEqual(self.run_job(FAKE_AWS_FAIL_CP="1"), 13)
        self.assertIn("cannot write to s3://bucket/runs/20261202-000000", self.log())

    def test_clone_failure(self) -> None:
        (self.repo / ".git").rename(self.repo / "not-git")
        self.assertEqual(self.run_job(), 10)

    # ---------------------------------------------------------- smoke mode

    def fake_gpu(self, cuda: bool = True) -> dict:
        """A fake nvidia-smi on PATH and a fake torch on PYTHONPATH."""
        bin_dir = self.tmp / "gpu-bin"
        bin_dir.mkdir(exist_ok=True)
        smi = bin_dir / "nvidia-smi"
        smi.write_text("#!/bin/sh\necho 'NVIDIA RTX A5000 fake'\n")
        smi.chmod(0o755)
        torch = self.tmp / "pylib" / "torch"
        torch.mkdir(parents=True, exist_ok=True)
        (torch / "__init__.py").write_text(
            "import types\n"
            "__version__ = '2.4.0-fake'\n"
            "version = types.SimpleNamespace(cuda='12.4')\n"
            "class _T:\n"
            "    def __matmul__(self, other): return self\n"
            "def randn(*a, **k): return _T()\n"
            f"cuda = types.SimpleNamespace(is_available=lambda: {cuda}, synchronize=lambda: None,\n"
            "                              get_device_name=lambda i: 'NVIDIA RTX A5000')\n"
        )
        return {"PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "PYTHONPATH": str(self.tmp / "pylib")}

    def test_smoke_success_skips_setup_and_render(self) -> None:
        self.assertEqual(self.run_job("smoke", **self.fake_gpu()), 0, self.log())
        log = self.log()
        self.assertNotIn("setup args", log)
        self.assertNotIn("render args", log)
        self.assertIn("matmul ok", log)
        self.assertEqual(self.uploaded(), [
            "runs/20261202-000000/logs/pod-run.log",
            "runs/20261202-000000/logs/started.txt",
            "runs/20261202-000000/smoke.txt",
        ])
        smoke = (self.s3 / "runs/20261202-000000/smoke.txt").read_text()
        self.assertIn("NVIDIA RTX A5000 fake", smoke)
        self.assertIn("device NVIDIA RTX A5000", smoke)
        self.assertEqual(read_aws_keys(self.aws_log), {"ASIAFAKE"})

    def test_smoke_without_cuda_fails_but_uploads(self) -> None:
        self.assertEqual(self.run_job("smoke", **self.fake_gpu(cuda=False)), 50, self.log())
        self.assertIn("CUDA is not available", self.log())
        self.assertIn("runs/20261202-000000/smoke.txt", self.uploaded())


if __name__ == "__main__":
    unittest.main()
