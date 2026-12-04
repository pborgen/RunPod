"""pod_render.py against a fake RunPod API and a fake aws CLI.

Checks the GPU plan, the pod request, the files sent to the pod, and above
all that the pod is deleted on success, failure, and every signal.
Run: python3 -m unittest discover runpod/tests
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fakes import FakeRunPod, env_with, install_fake_aws, read_aws_log  # noqa: E402

RUNPOD = Path(__file__).resolve().parent.parent
SCRIPT = RUNPOD / "pod_render.py"


class PodRenderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="pod-render-test-"))
        install_fake_aws(self.tmp / "bin")
        self.aws_log = self.tmp / "aws.log"
        self.fake = FakeRunPod().__enter__()
        self.addCleanup(self.fake.__exit__)

    def env(self, **extra: str) -> dict:
        base = {
            "PATH": f"{self.tmp / 'bin'}{os.pathsep}{os.environ['PATH']}",
            "HOME": str(self.tmp),
            "RUNPOD_API_URL": self.fake.url,
            "RUNPOD_API_KEY": "test-key",
            "AVATAR_SLEEP_SCALE": "0.001",
            "FAKE_AWS_LOG": str(self.aws_log),
            "AVATAR_S3_URI": "",
            "AVATAR_ENV_FILE": str(self.tmp / "no.env"),  # never the developer's real .env
        }
        base.update(extra)
        return env_with(**base)

    def launch(self, *args: str, **extra: str) -> subprocess.Popen:
        return subprocess.Popen(
            [sys.executable, str(SCRIPT), "--out-dir", str(self.tmp / "out"), *args],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=self.env(**extra), text=True,
        )

    def run_render(self, *args: str, **extra: str) -> tuple[int, str]:
        proc = self.launch(*args, **extra)
        out, _ = proc.communicate(timeout=60)
        return proc.returncode, out

    def assert_pod_deleted(self, out: str) -> None:
        self.assertEqual(len(self.fake.pods), 1, out)
        pod_id = next(iter(self.fake.pods))
        self.assertIn(pod_id, self.fake.deleted, out)
        self.assertIn(f"pod {pod_id} terminated (confirmed by the API)", out)

    # -------------------------------------------------------------- plans

    def test_dry_run_plan(self) -> None:
        # Default: LongCat-Video-Avatar + Qwen3-TTS on an 80 GB card.
        rc, out = self.run_render("--s3", "s3://avatar-renders-299427288298", "--dry-run")
        self.assertEqual(rc, 0, out)
        lines = out.splitlines()
        start = lines.index("GPU candidates, tried in order (cloud | gpu | $/hr):")
        self.assertEqual(lines[start + 1 : start + 4], [
            "  COMMUNITY|NVIDIA H100 80GB HBM3|1.99",
            "  SECURE|NVIDIA A100 80GB PCIe|2.09",
            "  SECURE|NVIDIA H100 80GB HBM3|2.99",
        ])
        self.assertEqual(lines[start + 4], "")
        self.assertNotIn("Blackwell", out)  # no torch 2.6 support
        self.assertNotIn("H200", out)  # over --max-price 3.50
        self.assertNotIn("A5000", out)  # too small
        body = json.loads(out[out.index("{", out.index("Pod request")) : out.index("\n}\n") + 2])
        self.assertEqual(body["gpu"]["id"], "NVIDIA H100 80GB HBM3")
        self.assertEqual(body["mounts"], {"persistent": {"size": 200, "path": "/workspace"}})
        self.assertIn("sleep 10800;", body["entrypoint"][2])
        config = json.loads(out[out.index("{", out.index("Job that runs")) :])
        self.assertEqual(config["setup_args"], ["--skip-echomimic", "--skip-legacy"])
        self.assertEqual(config["render_args"], [])

    def test_legacy_dry_run_plan(self) -> None:
        rc, out = self.run_render("--s3", "s3://avatar-renders-299427288298", "--dry-run", "--legacy",
                                  "--", "--voice", "persona_b")
        self.assertEqual(rc, 0, out)
        lines = out.splitlines()
        start = lines.index("GPU candidates, tried in order (cloud | gpu | $/hr):")
        self.assertEqual(lines[start + 1 : start + 5], [
            "  COMMUNITY|NVIDIA RTX A5000|0.16",
            "  SECURE|NVIDIA RTX A5000|0.27",
            "  COMMUNITY|NVIDIA GeForce RTX 4090|0.34",
            "  SECURE|NVIDIA L4|0.43",
        ])
        self.assertNotIn("H100", out)  # not allowed
        self.assertNotIn("A4000", out)  # no stock
        self.assertNotIn("4090|0.69", out)  # over --max-price
        self.assertEqual(self.fake.pods, {})
        self.assertFalse(any(m != "GET" for m, _ in self.fake.requests))
        body = json.loads(out[out.index("{", out.index("Pod request")) : out.index("\n}\n") + 2])
        self.assertEqual(body["gpu"], {"id": "NVIDIA RTX A5000", "count": 1, "minCudaVersion": "12.4"})
        self.assertEqual(body["mounts"], {"persistent": {"size": 100, "path": "/workspace"}})
        cmd = body["entrypoint"][2]
        self.assertIn("sleep 9000;", cmd)
        config = json.loads(out[out.index("{", out.index("Job that runs")) :])
        self.assertEqual(config["setup_args"], ["--skip-echomimic", "--skip-longcat"])
        self.assertEqual(config["render_args"], ["--motion", "musetalk", "--tts", "kokoro", "--voice", "persona_b"])
        self.assertIn(f"for u in {self.fake.url}/pods/${{RUNPOD_POD_ID}} https://rest.runpod.io/v1/pods/", cmd)
        self.assertTrue(cmd.endswith("if [ -x /start.sh ]; then exec /start.sh; else exec sleep infinity; fi"))
        self.assertIn("s3://avatar-renders-299427288298/runs/", out)

    def test_named_gpus_keep_order_and_ignore_price(self) -> None:
        rc, out = self.run_render("--s3", "s3://b-1/p/", "--dry-run", "--gpu", "NVIDIA GeForce RTX 4090",
                                  "--gpu", "NVIDIA RTX A5000", "--cloud", "secure")
        self.assertEqual(rc, 0, out)
        self.assertIn("  SECURE|NVIDIA GeForce RTX 4090|0.69\n  SECURE|NVIDIA RTX A5000|0.27\n", out)
        self.assertIn("s3://b-1/p/runs/", out)

    def test_bad_options(self) -> None:
        for args, msg in (
            (["--cloud", "moon"], "--cloud must be COMMUNITY, SECURE or ANY"),
            (["--max-minutes", "5"], "--max-minutes must be a whole number, at least 10"),
            (["--max-price", "cheap"], "--max-price must be a number"),
            (["--bogus"], "unknown option --bogus"),
            (["--s3", "http://x"], "--s3 must look like s3://bucket"),
            (["--volume", "v1", "--no-volume"], "--volume and --no-volume contradict each other"),
            (["--volume", "a b"], "--volume must be a RunPod global volume id"),
            ([], "say where results go"),
        ):
            rc, out = self.run_render(*args)
            self.assertEqual(rc, 1, out)
            self.assertIn(f"error: {msg}", out)
        self.assertEqual(self.fake.pods, {})

    def test_s3_default_from_dotenv(self) -> None:
        env_file = self.tmp / ".env"
        env_file.write_text("# results\nexport AVATAR_S3_URI=\"s3://from-dotenv/pre\"  \nJUNK LINE\n")
        env = self.env(AVATAR_ENV_FILE=str(env_file))
        del env["AVATAR_S3_URI"]
        proc = subprocess.run([sys.executable, str(SCRIPT), "--smoke", "--dry-run"], capture_output=True,
                              text=True, env=env, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("s3://from-dotenv/pre/runs/", proc.stdout)
        # --s3 still wins over .env
        rc, out = self.run_render("--s3", "s3://flag-wins", "--dry-run", AVATAR_ENV_FILE=str(env_file))
        self.assertEqual(rc, 0, out)
        self.assertIn("s3://flag-wins/runs/", out)

    def test_environment_beats_dotenv(self) -> None:
        env_file = self.tmp / ".env"
        env_file.write_text("AVATAR_S3_URI=s3://from-dotenv\n")
        rc, out = self.run_render("--dry-run", AVATAR_ENV_FILE=str(env_file), AVATAR_S3_URI="s3://from-env")
        self.assertEqual(rc, 0, out)
        self.assertIn("s3://from-env/runs/", out)

    def test_api_key_from_runpodctl_config(self) -> None:
        (self.tmp / ".runpod").mkdir()
        (self.tmp / ".runpod" / "config.toml").write_text('apikey = "from-config"\n')
        proc = subprocess.run([sys.executable, str(SCRIPT), "--cleanup"], capture_output=True, text=True,
                              env=self.env(RUNPOD_API_KEY=""), timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(self.fake.auth, {"Bearer from-config"})

    def test_smoke_dry_run_plan(self) -> None:
        rc, out = self.run_render("--s3", "s3://avatar-renders-299427288298", "--smoke", "--dry-run")
        self.assertEqual(rc, 0, out)
        lines = out.splitlines()
        start = lines.index("GPU candidates, tried in order (cloud | gpu | $/hr):")
        self.assertEqual(lines[start + 1 : start + 7], [
            "  COMMUNITY|NVIDIA RTX A5000|0.16",
            "  SECURE|NVIDIA RTX A5000|0.27",
            "  COMMUNITY|NVIDIA GeForce RTX 4090|0.34",
            "  SECURE|NVIDIA L4|0.43",
            "  SECURE|NVIDIA GeForce RTX 4090|0.69",
            "  COMMUNITY|NVIDIA RTX A4000|0.09",  # no stock listed: tried last
        ])
        self.assertEqual(lines[start + 7], "")
        body = json.loads(out[out.index("{", out.index("Pod request")) : out.index("\n}\n") + 2])
        self.assertRegex(body["name"], r"^avatar-test-\d{8}-\d{6}$")  # --cleanup covers it
        self.assertEqual(body["mounts"], {"persistent": {"size": 10, "path": "/workspace"}})
        self.assertIn("sleep 900;", body["entrypoint"][2])  # 15-minute watchdog
        self.assertRegex(out, r"s3://avatar-renders-299427288298/runs/\d{8}-\d{6}-smoke/")
        self.assertIn('"mode": "smoke"', out)
        self.assertEqual(self.fake.pods, {})

    def test_smoke_keeps_explicit_limits(self) -> None:
        rc, out = self.run_render("--s3", "s3://b-1", "--smoke", "--dry-run", "--max-minutes", "30",
                                  "--volume-gb", "20")
        self.assertEqual(rc, 0, out)
        self.assertIn("sleep 1800;", out)
        self.assertIn('"size": 20', out)

    # ------------------------------------------------------------ cleanup

    # ------------------------------------------------------ global volume

    def test_volume_dry_run_mounts_global_volume(self) -> None:
        rc, out = self.run_render("--s3", "s3://b-1", "--dry-run", RUNPOD_VOLUME_ID="gvol1")
        self.assertEqual(rc, 0, out)
        body = json.loads(out[out.index("{", out.index("Pod request")) : out.index("\n}\n") + 2])
        self.assertEqual(body["mounts"], {"global": [{"volumeId": "gvol1", "path": "/workspace"}]})
        rc, out = self.run_render("--s3", "s3://b-1", "--dry-run", "--no-volume", RUNPOD_VOLUME_ID="gvol1")
        self.assertEqual(rc, 0, out)
        body = json.loads(out[out.index("{", out.index("Pod request")) : out.index("\n}\n") + 2])
        self.assertEqual(body["mounts"], {"persistent": {"size": 200, "path": "/workspace"}})

    def test_volume_run_mounts_it_and_deletes_pod(self) -> None:
        rc, out = self.run_render("--s3", "s3://avatar-renders-299427288298", "--volume", "gvol1")
        self.assertEqual(rc, 0, out)
        self.assert_pod_deleted(out)
        self.assertIn("using global volume gvol1 (avatar-setup) at /workspace", out)
        pod = next(iter(self.fake.pods.values()))
        self.assertEqual(pod["request"]["mounts"], {"global": [{"volumeId": "gvol1", "path": "/workspace"}]})

    def test_missing_volume_creates_nothing(self) -> None:
        rc, out = self.run_render("--s3", "s3://b-1", "--volume", "nope")
        self.assertEqual(rc, 1, out)
        self.assertIn("error: global volume nope not found", out)
        self.assertEqual(self.fake.pods, {})

    def test_busy_volume_creates_nothing(self) -> None:
        self.fake.extra_pods = [{"id": "x", "name": "avatar-job-20261201-000000", "status": "RUNNING"}]
        rc, out = self.run_render("--s3", "s3://b-1", "--volume", "gvol1")
        self.assertEqual(rc, 1, out)
        self.assertIn("another avatar pod is still up (x)", out)
        self.assertEqual(self.fake.pods, {})

    def test_cleanup_terminates_only_our_pods_across_pages(self) -> None:
        self.fake.page_size = 2
        self.fake.extra_pods = [
            {"id": "a", "name": "avatar-job-20261201-000000", "status": "RUNNING"},
            {"id": "b", "name": "someone-else", "status": "RUNNING"},
            {"id": "c", "name": "avatar-test-20261130-000000", "status": "EXITED"},
            {"id": "d", "name": "avatar-job-old", "status": "TERMINATED"},
            {"id": "e", "name": "avatar-job-20261202-000000", "status": "RUNNING"},
        ]
        # The fake reports extra pods as gone once deleted.
        self.fake.pods.update({p["id"]: dict(p) for p in self.fake.extra_pods})
        self.fake.extra_pods = []
        rc, out = self.run_render("--cleanup")
        self.assertEqual(rc, 0, out)
        self.assertEqual(sorted(set(self.fake.deleted)), ["a", "c", "e"])

    def test_cleanup_with_nothing_to_do(self) -> None:
        rc, out = self.run_render("--cleanup")
        self.assertEqual(rc, 0, out)
        self.assertIn("no avatar-job-* avatar-test-* pods found", out)

    # ------------------------------------------------------ full runs

    def test_success_uploads_job_and_deletes_pod(self) -> None:
        transcript = self.tmp / "my script.txt"
        transcript.write_text("Hello there.\n")
        rc, out = self.run_render("--s3", "s3://avatar-renders-299427288298", "--transcript", str(transcript),
                                  "--", "--voice", "persona_b")
        self.assertEqual(rc, 0, out)
        self.assert_pod_deleted(out)
        self.assertIn("setup, render and upload succeeded", out)
        self.assertIn("render ok", out)  # streamed log
        self.assertIn("7-day link to the video: https://example.invalid/render.mp4?sig", out)
        self.assertRegex(out, r"OUTPUT=s3://avatar-renders-299427288298/runs/\d{8}-\d{6}/render\.mp4")

        files = self.fake.files
        self.assertEqual(files["/workspace/job/transcript.txt"], b"Hello there.\n")
        self.assertEqual(files["/workspace/job/job.py"], (RUNPOD / "pod_job.py").read_bytes())
        config = json.loads(files["/workspace/job/config.json"])
        self.assertEqual(config["transcript_name"], "my script.txt")
        self.assertEqual(config["render_args"], ["--voice", "persona_b"])
        self.assertEqual(config["setup_args"], ["--skip-echomimic", "--skip-legacy"])
        self.assertEqual(config["branch"], "main")
        aws_env = files["/workspace/job/aws.env"].decode()
        self.assertIn("AWS_ACCESS_KEY_ID=ASIAFAKE\n", aws_env)
        self.assertIn("AWS_SECRET_ACCESS_KEY=secret/+=\n", aws_env)
        self.assertIn("AWS_DEFAULT_REGION=us-east-1\n", aws_env)
        self.assertNotIn("secret/+=", out)

        calls = read_aws_log(self.aws_log)
        fed = next(c for c in calls if c[:2] == ["sts", "get-federation-token"])
        self.assertEqual(fed[fed.index("--duration-seconds") + 1], str((180 + 30) * 60))
        policy = json.loads(fed[fed.index("--policy") + 1])
        resource = policy["Statement"][0]["Resource"]
        self.assertRegex(resource, r"^arn:aws:s3:::avatar-renders-299427288298/runs/\d{8}-\d{6}/\*$")
        self.assertEqual(policy["Statement"][0]["Action"],
                         ["s3:PutObject", "s3:AbortMultipartUpload", "s3:ListMultipartUploadParts"])
        self.assertEqual(calls[-1][:2], ["s3", "cp"])  # launcher log goes up last
        self.assertTrue(calls[-1][-1].endswith("/logs/launcher.log"))
        self.assertIn("launcher exit 0", (self.tmp / "out" / "launcher.log").read_text())

    def test_smoke_run_uploads_and_deletes_pod(self) -> None:
        rc, out = self.run_render("--s3", "s3://avatar-renders-299427288298", "--smoke",
                                  "--transcript", str(self.tmp / "missing.txt"))
        self.assertEqual(rc, 0, out)
        self.assert_pod_deleted(out)
        self.assertIn("smoke test passed: pod, GPU, clone and S3 upload all work", out)
        self.assertIn("7-day link to the smoke artifact:", out)
        self.assertRegex(out, r"OUTPUT=s3://avatar-renders-299427288298/runs/\d{8}-\d{6}-smoke/smoke\.txt")
        self.assertNotIn("/workspace/job/transcript.txt", self.fake.files)
        config = json.loads(self.fake.files["/workspace/job/config.json"])
        self.assertEqual(config["mode"], "smoke")
        self.assertEqual(config["out_name"], "smoke")
        calls = read_aws_log(self.aws_log)
        fed = next(c for c in calls if c[:2] == ["sts", "get-federation-token"])
        self.assertEqual(fed[fed.index("--duration-seconds") + 1], str((15 + 30) * 60))
        presign = next(c for c in calls if c[:2] == ["s3", "presign"])
        self.assertTrue(presign[2].endswith("-smoke/smoke.txt"), presign)

    def test_smoke_falls_through_unplaceable_gpus(self) -> None:
        self.fake.create_status = 400  # every card is out of capacity
        rc, out = self.run_render("--s3", "s3://bucket-x", "--smoke")
        self.assertEqual(rc, 1, out)
        creates = [p for m, p in self.fake.requests if m == "POST" and p == "/pods"]
        self.assertEqual(len(creates), 6, out)  # one try per candidate, no retries on 400
        self.assertIn("no candidate GPU could be placed", out)
        self.assertEqual(self.fake.pods, {})

    def test_smoke_gpu_failure_still_deletes_pod(self) -> None:
        self.fake.job_rc = 50
        rc, out = self.run_render("--s3", "s3://bucket-x", "--smoke")
        self.assertEqual(rc, 1, out)
        self.assertIn("error: smoke test: the GPU check failed on the pod (exit 50)", out)
        self.assert_pod_deleted(out)

    def test_smoke_ctrl_c_deletes_pod(self) -> None:
        proc = self.launch("--s3", "s3://bucket-x", "--smoke")
        self.fake.rc_after_polls = 10 ** 6
        self.fake.on_stream = lambda: proc.send_signal(signal.SIGINT)
        out, _ = proc.communicate(timeout=60)
        self.assertEqual(proc.returncode, 130, out)
        self.assert_pod_deleted(out)

    def test_job_failure_still_deletes_pod(self) -> None:
        self.fake.job_rc = 20
        rc, out = self.run_render("--s3", "s3://bucket-x")
        self.assertEqual(rc, 1, out)
        self.assertIn("error: setup.sh failed (exit 20); log: s3://bucket-x/runs/", out)
        self.assert_pod_deleted(out)
        self.assertIn("launcher exit 1", out)

    def test_keep_leaves_pod_up_only_on_success(self) -> None:
        rc, out = self.run_render("--s3", "s3://bucket-x", "--keep")
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.fake.deleted, [])
        self.assertIn("--keep: leaving pod pod1 up", out)

    def test_keep_still_deletes_on_failure(self) -> None:
        self.fake.job_rc = 30
        rc, out = self.run_render("--s3", "s3://bucket-x", "--keep")
        self.assertEqual(rc, 1, out)
        self.assert_pod_deleted(out)

    def test_unplaceable_gpus_create_nothing(self) -> None:
        self.fake.create_status = 409
        rc, out = self.run_render("--s3", "s3://bucket-x")
        self.assertEqual(rc, 1, out)
        self.assertIn("no candidate GPU could be placed", out)
        self.assertEqual(self.fake.pods, {})

    def test_low_balance_stops(self) -> None:
        self.fake.create_status = 402
        rc, out = self.run_render("--s3", "s3://bucket-x")
        self.assertEqual(rc, 1, out)
        self.assertIn("balance is too low", out)

    def signal_during_stream(self, sig: int, expected_rc: int, reason: str) -> None:
        proc = self.launch("--s3", "s3://bucket-x")
        self.fake.rc_after_polls = 10 ** 6  # the job never finishes on its own
        self.fake.on_stream = lambda: proc.send_signal(sig)
        out, _ = proc.communicate(timeout=60)
        self.assertEqual(proc.returncode, expected_rc, out)
        self.assertIn(reason, out)
        self.assert_pod_deleted(out)
        self.assertTrue((self.tmp / "out" / "pod-run-tail.log").is_file())

    def test_ctrl_c_deletes_pod(self) -> None:
        self.signal_during_stream(signal.SIGINT, 130, "interrupted")

    def test_sigterm_deletes_pod(self) -> None:
        self.signal_during_stream(signal.SIGTERM, 143, "terminated")

    def test_hangup_deletes_pod(self) -> None:
        self.signal_during_stream(signal.SIGHUP, 129, "hangup")

    def test_ctrl_c_during_create_finds_and_deletes_pod(self) -> None:
        # The pod gets created but the launcher is interrupted before it sees the id.
        self.fake.create_delay = 1.0
        proc = self.launch("--s3", "s3://bucket-x")
        deadline = time.time() + 30
        while not any(m == "POST" and p == "/pods" for m, p in self.fake.requests):
            self.assertLess(time.time(), deadline)
            time.sleep(0.02)
        proc.send_signal(signal.SIGINT)
        out, _ = proc.communicate(timeout=60)
        self.assertEqual(proc.returncode, 130, out)
        self.assert_pod_deleted(out)


if __name__ == "__main__":
    unittest.main()
