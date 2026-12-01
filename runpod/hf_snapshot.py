"""Download one Hugging Face repo.

Usage:
  hf_snapshot.py REPO DEST [ALLOW_GLOB ...] [--ignore GLOB]
  hf_snapshot.py REPO --to-cache
"""

from __future__ import annotations

import argparse

from huggingface_hub import snapshot_download


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("repo")
    parser.add_argument("dest", nargs="?", default="")
    parser.add_argument("patterns", nargs="*")
    parser.add_argument("--ignore", action="append", default=[])
    parser.add_argument("--to-cache", action="store_true")
    args = parser.parse_args()
    kwargs: dict[str, object] = {"repo_id": args.repo}
    if args.patterns:
        kwargs["allow_patterns"] = args.patterns
    if args.ignore:
        kwargs["ignore_patterns"] = args.ignore
    if args.to_cache:
        print(snapshot_download(**kwargs))
        return
    if not args.dest:
        raise SystemExit("dest is required unless --to-cache is set")
    kwargs["local_dir"] = args.dest
    print(snapshot_download(**kwargs))


if __name__ == "__main__":
    main()
