#!/usr/bin/env bash
# Old name for runpod/pod_render.sh, kept so existing commands still work.
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/pod_render.sh" "$@"
