#!/bin/sh
# Pod bootstrap. The implementation is runpod/setup_pod.py; this shim only
# makes sure python3 exists first (a bare container image may not have it).
# Kept as shell because it runs before Python is guaranteed, and because
# pod jobs and older checkouts call `bash runpod/setup.sh`.
set -e
if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 not found; installing it with apt-get"
  if [ "$(id -u)" -eq 0 ]; then SUDO=""; else SUDO="sudo"; fi
  DEBIAN_FRONTEND=noninteractive $SUDO apt-get update -y
  DEBIAN_FRONTEND=noninteractive $SUDO apt-get install -y python3
fi
exec python3 "$(dirname "$0")/setup_pod.py" "$@"
