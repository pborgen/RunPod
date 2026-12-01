# shellcheck shell=bash
# Shared paths for the RunPod scripts. Source this file; do not execute it.
_AVATAR_LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AVATAR_ROOT="$(cd "${_AVATAR_LIB_DIR}/.." && pwd)"

avatar_load() {
  if [[ -f "${AVATAR_ROOT}/runpod/env.local.sh" ]]; then
    # shellcheck disable=SC1091
    source "${AVATAR_ROOT}/runpod/env.local.sh"
  fi
  export HF_HOME="${HF_HOME:-${AVATAR_ROOT}/.cache/huggingface}"
  export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${HF_HOME}/hub}"
  export TORCH_HOME="${TORCH_HOME:-${AVATAR_ROOT}/.cache/torch}"
  export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${AVATAR_ROOT}/.cache}"
  export HF_HUB_DISABLE_SYMLINKS_WARNING=1
  export PYTHONWARNINGS="${PYTHONWARNINGS:-ignore}"
  export PYTHONIOENCODING="${PYTHONIOENCODING:-utf-8}"
  export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
  export PYTHONUNBUFFERED=1
  if [[ -d "${AVATAR_ROOT}/.tools/bin" ]]; then
    export PATH="${AVATAR_ROOT}/.tools/bin:${AVATAR_ROOT}/.tools/ffmpeg:${PATH}"
  fi
}

avatar_ffmpeg() {
  if [[ -x "${AVATAR_ROOT}/.tools/ffmpeg/ffmpeg" ]]; then
    echo "${AVATAR_ROOT}/.tools/ffmpeg/ffmpeg"
  elif command -v ffmpeg >/dev/null 2>&1; then
    command -v ffmpeg
  else
    echo ""
  fi
}

avatar_venv_python() {
  local name="$1"
  echo "${AVATAR_ROOT}/${name}/bin/python"
}
