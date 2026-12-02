#!/usr/bin/env python3
"""From a Mac (or any machine with ssh): upload a transcript, render, download.

Uses the pod's direct SSH port (the "SSH over exposed TCP" command), which
supports scp. The ssh.runpod.io proxy does not.

  export RUNPOD_HOST=root@213.192.6.97
  export RUNPOD_PORT=40180
  export RUNPOD_KEY="$HOME/.ssh/id_ed25519"   # optional if the agent has the key
  python3 runpod/render_from_mac.py transcript.txt ~/Desktop/sam.mp4 -- --voice persona_c

Flags after the two paths, or after --, are passed to make_video.sh.
Stdlib only, Python 3.8+.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys

USAGE = """\
Usage: python3 runpod/render_from_mac.py TRANSCRIPT LOCAL_OUTPUT [make_video options]

Required environment:
  RUNPOD_HOST    root@<pod public ip>
  RUNPOD_PORT    the exposed TCP port from the pod's Connect tab

Optional environment:
  RUNPOD_KEY     private key path (default: ssh uses the agent / default key)
  RUNPOD_DIR     repo on the pod (default: /workspace/RunPod)

Example:
  export RUNPOD_HOST=root@213.192.6.97
  export RUNPOD_PORT=40180
  export RUNPOD_KEY="$HOME/.ssh/id_ed25519"
  python3 runpod/render_from_mac.py transcript.txt ~/Desktop/sam.mp4

The pod must already be running and set up. This script does not start or stop it.
webm and mov files are downloaded next to LOCAL_OUTPUT when the render writes them.
"""


def q(value: str) -> str:
    return shlex.quote(value)


def fail(message: str, code: int = 1) -> None:
    print(f"error: {message}", file=sys.stderr)
    sys.exit(code)


def parse(argv: list[str]) -> tuple[bool, list[str], list[str]]:
    dry_run = False
    positional: list[str] = []
    extra: list[str] = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in ("--help", "-h"):
            print(USAGE, end="")
            sys.exit(0)
        elif arg == "--dry-run":
            dry_run = True
        elif arg == "--":
            extra += argv[i + 1 :]
            break
        elif arg.startswith("--"):
            extra.append(arg)
            if i + 1 < len(argv) and not argv[i + 1].startswith("-"):
                extra.append(argv[i + 1])
                i += 1
        elif arg.startswith("-"):
            fail(f"unknown option {arg} (pass make_video options as --voice, not -Voice)")
        else:
            positional.append(arg)
        i += 1
    return dry_run, positional, extra


def main(argv: list[str]) -> int:
    sys.stdout.reconfigure(line_buffering=True)  # type: ignore[attr-defined]
    dry_run, positional, extra = parse(argv)
    if len(positional) != 2:
        print(USAGE, end="", file=sys.stderr)
        return 1
    transcript, local_output = positional

    host = os.environ.get("RUNPOD_HOST", "")
    port = os.environ.get("RUNPOD_PORT", "")
    if not host or not port:
        fail("set RUNPOD_HOST and RUNPOD_PORT (see --help)")
    if not os.path.isfile(transcript):
        fail(f"transcript not found: {transcript}")

    remote_dir = os.environ.get("RUNPOD_DIR") or "/workspace/RunPod"
    transcript = os.path.abspath(transcript)
    os.makedirs(os.path.dirname(os.path.abspath(local_output)), exist_ok=True)
    local_output = os.path.abspath(local_output)

    remote_in = f"{remote_dir}/work/inbox/{os.path.basename(transcript)}"
    remote_out = f"{remote_dir}/output/{os.path.basename(local_output)}"

    ssh_base = ["ssh", "-p", port, "-o", "StrictHostKeyChecking=accept-new"]
    scp_base = ["scp", "-P", port, "-o", "StrictHostKeyChecking=accept-new"]
    key = os.environ.get("RUNPOD_KEY", "")
    if key:
        ssh_base += ["-i", key]
        scp_base += ["-i", key]

    # ./make_video.sh exists in every checkout, old or new, so it is what we call.
    remote_cmd = " ".join([f"cd {q(remote_dir)} && ./make_video.sh", q(remote_in), q(remote_out)]
                          + [q(a) for a in extra])

    def run(args: list[str]) -> int:
        if dry_run:
            print("DRY-RUN " + " ".join(q(a) for a in args))
            return 0
        return subprocess.call(args)

    def checked(args: list[str]) -> None:
        rc = run(args)
        if rc != 0:
            sys.exit(rc)

    print(f"uploading {os.path.basename(transcript)}")
    checked(ssh_base + [host, f"mkdir -p {q(remote_dir + '/work/inbox')} {q(remote_dir + '/output')}"])
    checked(scp_base + [transcript, f"{host}:{remote_in}"])
    print("rendering on the pod")
    if dry_run:
        run(ssh_base + [host, remote_cmd])
        print(f"DRY-RUN download {remote_out} -> {local_output}")
        print(f"DRY-RUN download webm and mov beside {local_output} when the render writes them")
        return 0

    proc = subprocess.Popen(ssh_base + [host, remote_cmd], stdout=subprocess.PIPE)
    saw_output = False
    assert proc.stdout is not None
    for raw in iter(proc.stdout.readline, b""):
        sys.stdout.buffer.write(raw)
        sys.stdout.buffer.flush()
        if raw.startswith(b"OUTPUT="):
            saw_output = True
    ssh_rc = proc.wait()
    if ssh_rc != 0:
        fail(f"remote render failed (exit {ssh_rc})", ssh_rc)
    if not saw_output:
        fail("remote render did not print OUTPUT=")

    print(f"downloading {local_output}")
    checked(scp_base + [f"{host}:{remote_out}", local_output])
    base = os.path.splitext(local_output)[0]
    remote_base = os.path.splitext(remote_out)[0]
    for ext in ("webm", "mov"):
        if subprocess.call(ssh_base + [host, f"test -f {q(remote_base + '.' + ext)}"]) == 0:
            print(f"downloading {base}.{ext}")
            checked(scp_base + [f"{host}:{remote_base}.{ext}", f"{base}.{ext}"])
    print(f"OUTPUT={local_output}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
