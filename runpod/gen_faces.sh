#!/usr/bin/env bash
# Generate persona stills with RealVisXL. See ./gen_faces.sh --help.
set -euo pipefail

_RUNPOD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib.sh
source "${_RUNPOD_DIR}/lib.sh"
avatar_load

special=0
for arg in "$@"; do
  case "${arg}" in
    --dry-run|--list|--help|-h) special=1 ;;
  esac
done

if [[ "${special}" -eq 1 ]]; then
  exec python3 "${AVATAR_ROOT}/runpod/face_catalog.py" "$@"
fi

py="$(avatar_venv_python imggen-venv)"
if [[ ! -x "${py}" ]]; then
  echo "imggen-venv is missing. From the repo root, run: bash runpod/setup.sh" >&2
  exit 1
fi
exec "${py}" "${AVATAR_ROOT}/runpod/gen_faces.py" "$@"
