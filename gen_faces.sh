#!/bin/sh
# Shim: the implementation is runpod/gen_faces.py.
exec python3 "$(dirname "$0")/runpod/gen_faces.py" "$@"
