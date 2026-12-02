#!/bin/sh
# Shim: the implementation is runpod/make_video.py. Kept because pod jobs,
# render_from_mac.py and older checkouts call ./make_video.sh.
exec python3 "$(dirname "$0")/runpod/make_video.py" "$@"
