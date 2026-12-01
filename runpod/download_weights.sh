#!/usr/bin/env bash
# Download model weights onto the persistent volume. Idempotent.
# Called by setup.sh. Re-running skips files that are already in place.
set -euo pipefail

_RUNPOD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib.sh
source "${_RUNPOD_DIR}/lib.sh"
if [[ -z "${HF_HOME:-}" ]]; then
  avatar_load
fi
if [[ -z "${AVATAR_DATA:-}" ]]; then
  if [[ -d /workspace && -w /workspace ]]; then
    case "${AVATAR_ROOT}" in
      /workspace|/workspace/*) AVATAR_DATA="${AVATAR_ROOT}" ;;
      *) AVATAR_DATA="/workspace/avatar-studio" ;;
    esac
  else
    AVATAR_DATA="${AVATAR_ROOT}"
  fi
fi

DRY_RUN="${DRY_RUN:-0}"
SKIP_ECHOMIMIC="${SKIP_ECHOMIMIC:-0}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --skip-echomimic) SKIP_ECHOMIMIC=1; shift ;;
    --help|-h)
      echo "Usage: bash runpod/download_weights.sh [--dry-run] [--skip-echomimic]"
      exit 0
      ;;
    *)
      echo "error: unknown option $1" >&2
      exit 1
      ;;
  esac
done

have_file() {
  local path="$1" min="$2" size
  [[ -f "${path}" ]] || return 1
  size="$(stat -c%s "${path}")"
  [[ "${size}" -ge "${min}" ]]
}

fetch() {
  local url="$1" dest="$2" min="$3"
  if have_file "${dest}" "${min}"; then
    echo "ok ${dest}"
    return 0
  fi
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "DRY-RUN curl ${url} -> ${dest}"
    return 0
  fi
  rm -f "${dest}"
  mkdir -p "$(dirname "${dest}")"
  curl -fL --retry 5 --retry-delay 2 -o "${dest}" "${url}"
  if ! have_file "${dest}" "${min}"; then
    echo "error: ${dest} is smaller than ${min} bytes after downloading ${url}" >&2
    rm -f "${dest}"
    return 1
  fi
}

hf() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf 'DRY-RUN hf'
    printf ' %q' "$@"
    printf '\n'
    return 0
  fi
  local attempt
  for attempt in 1 2 3; do
    if uv run --python 3.12 --with huggingface_hub python "${AVATAR_ROOT}/runpod/hf_snapshot.py" "$@"; then
      return 0
    fi
    echo "Hugging Face download failed (attempt ${attempt})" >&2
    sleep $((attempt * 5))
  done
  echo "error: Hugging Face download failed: $*" >&2
  return 1
}

ST="${AVATAR_DATA}/SadTalker"
LP="${AVATAR_DATA}/LivePortrait"
MT="${AVATAR_DATA}/MuseTalk"
EM="${AVATAR_DATA}/EchoMimic"
MODELS="${AVATAR_DATA}/models"

echo "downloading weights into ${AVATAR_DATA}"

# SadTalker checkpoints and GFPGAN (same URLs as dl_weights.ps1).
SAD_REL="https://github.com/OpenTalker/SadTalker/releases/download/v0.0.2-rc"
fetch "${SAD_REL}/mapping_00109-model.pth.tar" "${ST}/checkpoints/mapping_00109-model.pth.tar" 1000000
fetch "${SAD_REL}/mapping_00229-model.pth.tar" "${ST}/checkpoints/mapping_00229-model.pth.tar" 1000000
fetch "${SAD_REL}/SadTalker_V0.0.2_256.safetensors" "${ST}/checkpoints/SadTalker_V0.0.2_256.safetensors" 1000000
fetch "${SAD_REL}/SadTalker_V0.0.2_512.safetensors" "${ST}/checkpoints/SadTalker_V0.0.2_512.safetensors" 1000000
fetch "https://github.com/Winfredy/SadTalker/releases/download/v0.0.2/BFM_Fitting.zip" "${ST}/checkpoints/BFM_Fitting.zip" 1000000
fetch "https://github.com/Winfredy/SadTalker/releases/download/v0.0.2/hub.zip" "${ST}/checkpoints/hub.zip" 1000000
if [[ "${DRY_RUN}" -eq 0 ]]; then
  if [[ ! -d "${ST}/checkpoints/BFM_Fitting" ]]; then
    unzip -o -q "${ST}/checkpoints/BFM_Fitting.zip" -d "${ST}/checkpoints"
  fi
  if [[ ! -d "${ST}/checkpoints/hub" ]]; then
    unzip -o -q "${ST}/checkpoints/hub.zip" -d "${ST}/checkpoints"
  fi
else
  echo "DRY-RUN unzip SadTalker BFM_Fitting.zip and hub.zip into checkpoints/"
fi
fetch "https://github.com/xinntao/facexlib/releases/download/v0.1.0/alignment_WFLW_4HG.pth" "${ST}/gfpgan/weights/alignment_WFLW_4HG.pth" 1000000
fetch "https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth" "${ST}/gfpgan/weights/detection_Resnet50_Final.pth" 1000000
fetch "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth" "${ST}/gfpgan/weights/GFPGANv1.4.pth" 1000000
fetch "https://github.com/xinntao/facexlib/releases/download/v0.2.2/parsing_parsenet.pth" "${ST}/gfpgan/weights/parsing_parsenet.pth" 1000000

# LivePortrait.
if [[ -d "${LP}/pretrained_weights/liveportrait" ]] && find "${LP}/pretrained_weights/liveportrait" -type f -size +1M | grep -q .; then
  echo "ok LivePortrait pretrained_weights"
else
  hf KlingTeam/LivePortrait "${LP}/pretrained_weights" --ignore "*.git*" --ignore "README.md" --ignore "docs/*"
fi

# MuseTalk 1.5 and the helpers the inference script loads.
if have_file "${MT}/models/musetalkV15/unet.pth" 20000000 \
  && have_file "${MT}/models/musetalkV15/musetalk.json" 100 \
  && have_file "${MT}/models/sd-vae/diffusion_pytorch_model.bin" 20000000 \
  && have_file "${MT}/models/whisper/pytorch_model.bin" 20000000 \
  && have_file "${MT}/models/dwpose/dw-ll_ucoco_384.pth" 20000000 \
  && have_file "${MT}/models/face-parse-bisent/79999_iter.pth" 20000000 \
  && have_file "${MT}/models/face-parse-bisent/resnet18-5c106cde.pth" 20000000
then
  echo "ok MuseTalk models"
else
  hf TMElyralab/MuseTalk "${MT}/models" \
    "musetalk/musetalk.json" "musetalk/pytorch_model.bin" \
    "musetalkV15/musetalk.json" "musetalkV15/unet.pth"
  hf stabilityai/sd-vae-ft-mse "${MT}/models/sd-vae" "config.json" "diffusion_pytorch_model.bin"
  hf openai/whisper-tiny "${MT}/models/whisper" "config.json" "pytorch_model.bin" "preprocessor_config.json"
  hf yzd-v/DWPose "${MT}/models/dwpose" "dw-ll_ucoco_384.pth"
  hf ManyOtherFunctions/face-parse-bisent "${MT}/models/face-parse-bisent" "79999_iter.pth" "resnet18-5c106cde.pth"
fi

# RobustVideoMatting, used by matte.py.
fetch "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_resnet50_fp32.torchscript" "${MODELS}/rvm_resnet50_fp32.torchscript" 1000000
fetch "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.torchscript" "${MODELS}/rvm_mobilenetv3_fp32.torchscript" 1000000

# RealVisXL V5 fp16 (face generation) and Kokoro-82M (first TTS run would fetch this anyway).
if [[ -f "${MODELS}/RealVisXL_V5.0/model_index.json" ]] && find "${MODELS}/RealVisXL_V5.0" -name '*fp16.safetensors' -size +20M | grep -q .; then
  echo "ok RealVisXL_V5.0"
else
  hf SG161222/RealVisXL_V5.0 "${MODELS}/RealVisXL_V5.0" "*.json" "*.txt" "*fp16.safetensors"
fi
if [[ -d "${HF_HOME}/hub/models--hexgrad--Kokoro-82M" ]]; then
  echo "ok Kokoro-82M cache"
else
  hf hexgrad/Kokoro-82M --to-cache
fi

# EchoMimic accelerated weights. Optional experiment; not used by make_video.sh.
if [[ "${SKIP_ECHOMIMIC}" -eq 1 ]]; then
  echo "skipping EchoMimic weights"
else
  if have_file "${EM}/pretrained_weights/denoising_unet_acc.pth" 20000000 \
    && have_file "${EM}/pretrained_weights/reference_unet.pth" 20000000 \
    && have_file "${EM}/pretrained_weights/face_locator.pth" 100000 \
    && have_file "${EM}/pretrained_weights/motion_module_acc.pth" 20000000 \
    && have_file "${EM}/pretrained_weights/audio_processor/whisper_tiny.pt" 1000000 \
    && have_file "${EM}/pretrained_weights/sd-vae-ft-mse/config.json" 100 \
    && have_file "${EM}/pretrained_weights/sd-image-variations-diffusers/model_index.json" 100
  then
    echo "ok EchoMimic pretrained_weights"
  else
    hf BadToBest/EchoMimic "${EM}/pretrained_weights" \
      "denoising_unet_acc.pth" \
      "reference_unet.pth" \
      "face_locator.pth" \
      "motion_module_acc.pth" \
      "audio_processor/whisper_tiny.pt" \
      "sd-vae-ft-mse/*" \
      "sd-image-variations-diffusers/*"
  fi
fi

echo "weights step done"
