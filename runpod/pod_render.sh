#!/bin/sh
# Shim: the implementation is runpod/pod_render.py.
exec python3 "$(dirname "$0")/pod_render.py" "$@"
