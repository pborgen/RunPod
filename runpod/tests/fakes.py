"""Test doubles: a fake RunPod REST API and a fake aws CLI. No network."""

from __future__ import annotations

import base64
import json
import os
import re
import stat
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

CATALOG = {
    "COMMUNITY": [
        {"id": "NVIDIA GeForce RTX 4090", "availability": "HIGH", "community": True, "secure": True,
         "price": {"community": 0.34, "secure": 0.69}},
        {"id": "NVIDIA RTX A5000", "availability": "LOW", "community": True, "secure": True,
         "price": {"community": 0.16, "secure": 0.27}},
        {"id": "NVIDIA H100 80GB HBM3", "availability": "HIGH", "community": True, "secure": True,
         "price": {"community": 1.99, "secure": 2.99}},
        {"id": "NVIDIA RTX A4000", "availability": "NONE", "community": True, "secure": True,
         "price": {"community": 0.09, "secure": 0.17}},
    ],
    "SECURE": [
        {"id": "NVIDIA GeForce RTX 4090", "availability": "HIGH", "community": True, "secure": True,
         "price": {"community": 0.34, "secure": 0.69}},
        {"id": "NVIDIA RTX A5000", "availability": "LOW", "community": True, "secure": True,
         "price": {"community": 0.16, "secure": 0.27}},
        {"id": "NVIDIA L4", "availability": "MEDIUM", "community": False, "secure": True,
         "price": {"community": None, "secure": 0.43}},
        {"id": "NVIDIA A100 80GB PCIe", "availability": "LOW", "community": True, "secure": True,
         "price": {"community": 1.19, "secure": 2.09}},
        {"id": "NVIDIA H100 80GB HBM3", "availability": "HIGH", "community": True, "secure": True,
         "price": {"community": 1.99, "secure": 2.99}},
        {"id": "NVIDIA H200", "availability": "HIGH", "community": True, "secure": True,
         "price": {"community": 3.59, "secure": 5.29}},
        {"id": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "availability": "HIGH", "community": True,
         "secure": True, "price": {"community": 1.69, "secure": 2.69}},
    ],
}


class FakeRunPod:
    """In-memory RunPod: pods, the exec API, and a job that finishes with job_rc."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.requests: list[tuple[str, str]] = []
        self.auth: set[str] = set()
        self.pods: dict[str, dict] = {}
        self.files: dict[str, bytes] = {}
        self.deleted: list[str] = []
        self.next_id = 1
        self.job_rc = 0
        self.rc_after_polls = 2
        self.rc_polls = 0
        self.job_started = False
        self.log = b"== start\nsetup ok\nrender ok\n"
        self.create_status = 201
        self.create_delay = 0.0
        self.on_stream = None  # callable run on the first log poll
        self.extra_pods: list[dict] = []
        self.global_volumes = {"gvol1": {"id": "gvol1", "name": "avatar-setup"}}
        self.page_size = 500
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def __enter__(self) -> "FakeRunPod":
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.server.shutdown()
        self.server.server_close()

    # ------------------------------------------------------------ routing

    def handle(self, method: str, raw_path: str, body: bytes) -> tuple[int, object]:
        url = urlparse(raw_path)
        path = url.path
        query = parse_qs(url.query)
        with self.lock:
            self.requests.append((method, raw_path))
        if method == "GET" and path == "/catalog/gpus":
            return 200, {"gpus": CATALOG[query["cloud"][0]]}
        if method == "POST" and path == "/pods":
            return self.create(json.loads(body))
        if method == "GET" and path == "/pods":
            return self.list_pods(query)
        m = re.fullmatch(r"/pods/([^/]+)(/exec)?", path)
        if m and m.group(2) and method == "POST":
            return self.exec(m.group(1), json.loads(body))
        if m and method == "GET":
            pod = self.pods.get(m.group(1))
            if not pod or pod["status"] == "TERMINATED":
                return 404, {"detail": "not found"}
            return 200, pod
        if m and method == "DELETE":
            with self.lock:
                self.deleted.append(m.group(1))
                if m.group(1) in self.pods:
                    self.pods[m.group(1)]["status"] = "TERMINATED"
            return 204, None
        m = re.fullmatch(r"/global-volumes/([^/]+)", path)
        if m and method == "GET":
            vol = self.global_volumes.get(m.group(1))
            return (200, vol) if vol else (404, {"detail": "not found"})
        if method == "DELETE" and path.startswith("/queued-pods/"):
            return 204, None
        return 404, {"detail": f"no route {method} {path}"}

    def create(self, body: dict) -> tuple[int, object]:
        import time

        if self.create_status != 201:
            return self.create_status, {"detail": "nope"}
        pod_id = f"pod{self.next_id}"
        self.next_id += 1
        self.pods[pod_id] = {"id": pod_id, "name": body["name"], "status": "RUNNING",
                             "gpu": {"id": body["gpu"]["id"]}, "dataCenterId": "US-TX-3", "cost": 0.34,
                             "request": body}
        if self.create_delay:  # the pod exists, but the caller waits for the answer
            time.sleep(self.create_delay)
        return 201, {"id": pod_id, "name": body["name"]}

    def list_pods(self, query) -> tuple[int, object]:
        everything = list(self.pods.values()) + self.extra_pods
        start = int(query.get("cursor", ["0"])[0])
        page = everything[start : start + self.page_size]
        more = start + self.page_size < len(everything)
        return 200, {"pods": page,
                     "pagination": {"hasNextPage": more, "nextCursor": str(start + self.page_size)}}

    def exec(self, pod_id: str, body: dict) -> tuple[int, object]:
        cmd = body["command"][2]
        out, code = "", 0
        m_new = re.fullmatch(r"umask 077; printf %s '([^']*)' > '([^']+)\.b64'", cmd)
        m_add = re.fullmatch(r"printf %s '([^']*)' >> '([^']+)\.b64'", cmd)
        m_dec = re.match(r"base64 -d '([^']+)\.b64'", cmd)
        m_tail = re.fullmatch(r"tail -c \+(\d+) \S+ \| head -c (\d+)", cmd)
        if cmd == "true":
            pass
        elif m_new:
            self.files[m_new.group(2) + ".b64"] = m_new.group(1).encode()
        elif m_add:
            self.files[m_add.group(2) + ".b64"] += m_add.group(1).encode()
        elif m_dec:
            self.files[m_dec.group(1)] = base64.b64decode(self.files.pop(m_dec.group(1) + ".b64"))
        elif cmd.startswith("date -u -d"):
            out = "Wed Dec  2 18:26:29 UTC 2026\n"
        elif cmd.startswith("pgrep"):
            pass
        elif cmd.startswith("curl -s -o /dev/null"):
            out = "200"
        elif cmd.startswith("rm -f /workspace/job/rc;"):
            self.job_started = True
            out = "started\n"
        elif cmd.startswith("stat -c %s"):
            if self.on_stream:
                hook, self.on_stream = self.on_stream, None
                hook()
            out = f"{len(self.log)}\n"
        elif m_tail:
            start, n = int(m_tail.group(1)) - 1, int(m_tail.group(2))
            out = self.log[start : start + n].decode()
        elif cmd.startswith("cat /workspace/job/rc"):
            self.rc_polls += 1
            if self.rc_polls >= self.rc_after_polls:
                out = f"{self.job_rc}\n"
            else:
                code = 1
        elif cmd.startswith("tail -c 4000"):
            out = "tail of run.log\n"
        else:
            return 400, {"detail": f"fake exec does not know: {cmd[:80]}"}
        return 200, {"stdout": out, "stderr": "", "exitCode": code, "timedOut": False}

    def _handler(self):
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def _serve(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                fake.auth.add(self.headers.get("Authorization", ""))
                status, payload = fake.handle(self.command, self.path, body)
                data = b"" if payload is None else json.dumps(payload).encode()
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except OSError:
                    pass  # the client went away (an interrupted launcher)

            do_GET = do_POST = do_DELETE = _serve

            def log_message(self, *args) -> None:
                pass

        return Handler


FAKE_AWS = r'''#!/usr/bin/env python3
import json, os, sys
args = sys.argv[1:]
with open(os.environ["FAKE_AWS_LOG"], "a") as fh:
    fh.write(json.dumps({"args": args, "key": os.environ.get("AWS_ACCESS_KEY_ID", "")}) + "\n")
if args[:2] == ["s3api", "get-bucket-location"]:
    print("None")
elif args[:2] == ["sts", "get-federation-token"]:
    print(json.dumps({"Credentials": {"AccessKeyId": "ASIAFAKE", "SecretAccessKey": "secret/+=",
                                      "SessionToken": "tok", "Expiration": "2026-12-02T20:00:00Z"}}))
elif args[:2] == ["s3", "ls"]:
    print("2026-12-02 10:00:00    1234567 runs/x/render.mp4")
elif args[:2] == ["s3", "presign"]:
    print("https://example.invalid/render.mp4?sig")
elif args[:2] == ["s3", "cp"]:
    if os.environ.get("FAKE_AWS_FAIL_CP"):
        sys.exit(1)
    dest_root = os.environ.get("FAKE_S3_DIR")
    if dest_root:
        src, dst = [a for a in args[2:] if not a.startswith("--")][-2:]
        rel = dst.split("/", 3)[-1] if dst.startswith("s3://") else None
        if rel is not None:
            target = os.path.join(dest_root, rel)
            if "--recursive" in args:
                import shutil
                shutil.copytree(src, target, dirs_exist_ok=True)
            else:
                os.makedirs(os.path.dirname(target), exist_ok=True)
                data = sys.stdin.buffer.read() if src == "-" else open(src, "rb").read()
                open(target, "wb").write(data)
'''


def install_fake_aws(bindir: Path) -> Path:
    bindir.mkdir(parents=True, exist_ok=True)
    path = bindir / "aws"
    path.write_text(FAKE_AWS)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def read_aws_log(path: Path) -> list[list[str]]:
    if not path.is_file():
        return []
    return [json.loads(line)["args"] for line in path.read_text().splitlines()]


def read_aws_keys(path: Path) -> set[str]:
    """The AWS_ACCESS_KEY_ID each aws call saw."""
    if not path.is_file():
        return set()
    return {json.loads(line)["key"] for line in path.read_text().splitlines()}


def env_with(**extra: str) -> dict:
    env = dict(os.environ)
    env.update(extra)
    return env
