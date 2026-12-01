#!/usr/bin/env bash
# Repo-root shortcut. The implementation lives in runpod/gen_faces.sh.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${here}/runpod/gen_faces.sh" "$@"
