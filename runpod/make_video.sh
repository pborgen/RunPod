#!/usr/bin/env bash
# Transcript -> talking-head video. Linux port of make_video.ps1.
# Defaults: Sam (persona/face.png), voice persona_c, MuseTalk, liveliness 1.3,
# 512px, transparent background (mp4 + VP9 webm + ProRes 4444 mov).
set -euo pipefail

_RUNPOD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib.sh
source "${_RUNPOD_DIR}/lib.sh"
avatar_load

TRANSCRIPT=""
OUTPUT=""
FACE=""
VOICE="persona_c"
SPEED="1.0"
MOTION="musetalk"
POSE_STYLE="0"
EXPRESSION_SCALE="1.0"
NO_ENHANCE=0
SIZE="256"
KEEP_TEMP=0
OUTPUT_SIZE="512"
BACKGROUND="transparent"
ALPHA="none"
MATTE_MODEL="resnet50"
LIVELINESS="1.3"
MOUTH_MARGIN="10"
DRY_RUN=0
JOB=""

usage() {
  cat <<'EOF'
Usage: ./make_video.sh TRANSCRIPT [OUTPUT] [options]

Defaults match the Windows pipeline: voice persona_c, motion musetalk,
liveliness 1.3, output size 512, background transparent (mp4 + webm + mov).

Options (PowerShell names work too, for example --Voice or -Voice):
  --face PATH              source still (default: persona/face.png, Sam)
  --voice SPEC             Kokoro id, voices/*.pt name, blend, or .pt path
  --speed N                default 1.0
  --motion MODE            musetalk (default), natural, or still
  --pose-style N           SadTalker pose style 0-45 (default 0)
  --expression-scale N     SadTalker expression scale (default 1.0)
  --liveliness N           LivePortrait multiplier (default 1.3)
  --mouth-margin N         MuseTalk jaw margin (default 10)
  --size 256|512           SadTalker render size (default 256)
  --output-size N          final height in px (default 512)
  --background MODE        transparent (default), green, or none
  --alpha MODE             none (default), webm, mov, or both
                           transparent forces both
  --matte-model NAME       resnet50 (default) or mobilenetv3
  --no-enhance             still mode: skip GFPGAN
  --keep-temp              keep the work folder
  --dry-run                print the plan and commands, then exit
EOF
}

canon_flag() {
  local raw="${1,,}"
  if [[ "${raw}" == "--" || "${raw}" == -[!-] ]]; then
    printf '%s' "${raw}"
    return
  fi
  if [[ "${raw}" == -* && "${raw}" != --* ]]; then
    raw="-${raw}"
  fi
  printf '%s' "${raw}"
}

require_number() {
  local name="$1" value="$2"
  if [[ ! "${value}" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
    echo "error: ${name} must be a number, got ${value}" >&2
    exit 1
  fi
}

while [[ $# -gt 0 ]]; do
  flag="$(canon_flag "$1")"
  case "${flag}" in
    --help|-h)
      usage
      exit 0
      ;;
    --dry-run|--dryrun)
      DRY_RUN=1
      shift
      ;;
    --keep-temp|--keeptemp)
      KEEP_TEMP=1
      shift
      ;;
    --no-enhance|--noenhance)
      NO_ENHANCE=1
      shift
      ;;
    --face)
      [[ $# -ge 2 ]] || { echo "error: --face needs a value" >&2; exit 1; }
      FACE="$2"
      shift 2
      ;;
    --voice)
      [[ $# -ge 2 ]] || { echo "error: --voice needs a value" >&2; exit 1; }
      VOICE="$2"
      shift 2
      ;;
    --speed)
      [[ $# -ge 2 ]] || { echo "error: --speed needs a value" >&2; exit 1; }
      SPEED="$2"
      shift 2
      ;;
    --motion)
      [[ $# -ge 2 ]] || { echo "error: --motion needs a value" >&2; exit 1; }
      MOTION="${2,,}"
      shift 2
      ;;
    --pose-style|--posestyle)
      [[ $# -ge 2 ]] || { echo "error: --pose-style needs a value" >&2; exit 1; }
      POSE_STYLE="$2"
      shift 2
      ;;
    --expression-scale|--expressionscale)
      [[ $# -ge 2 ]] || { echo "error: --expression-scale needs a value" >&2; exit 1; }
      EXPRESSION_SCALE="$2"
      shift 2
      ;;
    --liveliness)
      [[ $# -ge 2 ]] || { echo "error: --liveliness needs a value" >&2; exit 1; }
      LIVELINESS="$2"
      shift 2
      ;;
    --mouth-margin|--mouthmargin)
      [[ $# -ge 2 ]] || { echo "error: --mouth-margin needs a value" >&2; exit 1; }
      MOUTH_MARGIN="$2"
      shift 2
      ;;
    --size)
      [[ $# -ge 2 ]] || { echo "error: --size needs a value" >&2; exit 1; }
      SIZE="$2"
      shift 2
      ;;
    --output-size|--outputsize)
      [[ $# -ge 2 ]] || { echo "error: --output-size needs a value" >&2; exit 1; }
      OUTPUT_SIZE="$2"
      shift 2
      ;;
    --background)
      [[ $# -ge 2 ]] || { echo "error: --background needs a value" >&2; exit 1; }
      BACKGROUND="${2,,}"
      shift 2
      ;;
    --alpha)
      [[ $# -ge 2 ]] || { echo "error: --alpha needs a value" >&2; exit 1; }
      ALPHA="${2,,}"
      shift 2
      ;;
    --matte-model|--mattemodel)
      [[ $# -ge 2 ]] || { echo "error: --matte-model needs a value" >&2; exit 1; }
      MATTE_MODEL="${2,,}"
      shift 2
      ;;
    --output)
      [[ $# -ge 2 ]] || { echo "error: --output needs a value" >&2; exit 1; }
      OUTPUT="$2"
      shift 2
      ;;
    --transcript)
      [[ $# -ge 2 ]] || { echo "error: --transcript needs a value" >&2; exit 1; }
      TRANSCRIPT="$2"
      shift 2
      ;;
    --)
      shift
      while [[ $# -gt 0 ]]; do
        if [[ -z "${TRANSCRIPT}" ]]; then
          TRANSCRIPT="$1"
        elif [[ -z "${OUTPUT}" ]]; then
          OUTPUT="$1"
        else
          echo "error: unexpected argument $1" >&2
          exit 1
        fi
        shift
      done
      ;;
    -*)
      echo "error: unknown option $1" >&2
      echo "run ./make_video.sh --help" >&2
      exit 1
      ;;
    *)
      if [[ -z "${TRANSCRIPT}" ]]; then
        TRANSCRIPT="$1"
      elif [[ -z "${OUTPUT}" ]]; then
        OUTPUT="$1"
      else
        echo "error: unexpected argument $1" >&2
        exit 1
      fi
      shift
      ;;
  esac
done

if [[ -z "${TRANSCRIPT}" ]]; then
  usage >&2
  exit 1
fi
if [[ ! -f "${TRANSCRIPT}" ]]; then
  echo "error: transcript not found: ${TRANSCRIPT}" >&2
  exit 1
fi
TRANSCRIPT="$(realpath "${TRANSCRIPT}")"

if [[ -z "${FACE}" ]]; then
  FACE="${AVATAR_ROOT}/persona/face.png"
fi
if [[ ! -f "${FACE}" ]]; then
  echo "error: face not found: ${FACE}" >&2
  exit 1
fi
FACE="$(realpath "${FACE}")"

if [[ -z "${OUTPUT}" ]]; then
  stem="$(basename "${TRANSCRIPT}")"
  stem="${stem%.*}"
  OUTPUT="${AVATAR_ROOT}/output/${stem}.mp4"
fi
OUTPUT="$(realpath -m "${OUTPUT}")"

case "${MOTION}" in
  musetalk|natural|still) ;;
  *) echo "error: --motion must be musetalk, natural, or still" >&2; exit 1 ;;
esac
case "${BACKGROUND}" in
  transparent|green|none) ;;
  *) echo "error: --background must be transparent, green, or none" >&2; exit 1 ;;
esac
case "${ALPHA}" in
  none|webm|mov|both) ;;
  *) echo "error: --alpha must be none, webm, mov, or both" >&2; exit 1 ;;
esac
case "${MATTE_MODEL}" in
  resnet50|mobilenetv3) ;;
  *) echo "error: --matte-model must be resnet50 or mobilenetv3" >&2; exit 1 ;;
esac
case "${SIZE}" in
  256|512) ;;
  *) echo "error: --size must be 256 or 512" >&2; exit 1 ;;
esac
if [[ ! "${POSE_STYLE}" =~ ^[0-9]+$ ]] || [[ "${POSE_STYLE}" -gt 45 ]]; then
  echo "error: --pose-style must be an integer from 0 to 45" >&2
  exit 1
fi
require_number --speed "${SPEED}"
require_number --expression-scale "${EXPRESSION_SCALE}"
require_number --liveliness "${LIVELINESS}"
if [[ ! "${MOUTH_MARGIN}" =~ ^[0-9]+$ ]]; then
  echo "error: --mouth-margin must be an integer >= 0" >&2
  exit 1
fi
if [[ ! "${OUTPUT_SIZE}" =~ ^[0-9]+$ ]] || [[ "${OUTPUT_SIZE}" -lt 1 ]]; then
  echo "error: --output-size must be a positive integer" >&2
  exit 1
fi

# Same rule as make_video.ps1: a transparent background always writes both alpha files.
if [[ "${BACKGROUND}" == transparent ]]; then
  ALPHA="both"
fi

FFMPEG="$(avatar_ffmpeg)"
if [[ -z "${FFMPEG}" ]]; then
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    FFMPEG="ffmpeg"
  else
    echo "error: ffmpeg not found. Run: bash runpod/setup.sh" >&2
    exit 1
  fi
fi
if [[ "${FFMPEG}" == */* ]]; then
  ff_dir="$(dirname "${FFMPEG}")"
  export PATH="${ff_dir}:${PATH}"
fi

require_py() {
  local py
  py="$(avatar_venv_python "$1")"
  if [[ "${DRY_RUN}" -eq 0 && ! -x "${py}" ]]; then
    echo "error: missing ${py}. Run: bash runpod/setup.sh" >&2
    exit 1
  fi
  printf '%s' "${py}"
}

# Invoked by the EXIT trap below. Shellcheck cannot see that reference.
# shellcheck disable=SC2317
on_exit() {
  local rc=$?
  if [[ "${rc}" -ne 0 && "${DRY_RUN}" -eq 0 && -n "${JOB}" && -d "${JOB}" ]]; then
    echo "Job folder kept: ${JOB}" >&2
  fi
}
trap on_exit EXIT

if [[ "${DRY_RUN}" -eq 1 ]]; then
  JOB="${AVATAR_ROOT}/work/DRYRUN"
else
  suffix="$(printf '%06x' $((RANDOM * 32768 + RANDOM)))"
  JOB="${AVATAR_ROOT}/work/$(date +%Y%m%d_%H%M%S)_${suffix}"
  mkdir -p "${JOB}" "$(dirname "${OUTPUT}")"
  {
    echo "transcript=${TRANSCRIPT}"
    echo "output=${OUTPUT}"
    echo "face=${FACE}"
    echo "voice=${VOICE}"
    echo "motion=${MOTION}"
  } > "${JOB}/log.txt"
fi

echo "face=${FACE}"
echo "voice=${VOICE}"
echo "motion=${MOTION}"
echo "liveliness=${LIVELINESS}"
echo "output_size=${OUTPUT_SIZE}"
echo "background=${BACKGROUND}"
echo "alpha=${ALPHA}"
echo "size=${SIZE}"
echo "pose_style=${POSE_STYLE}"
echo "expression_scale=${EXPRESSION_SCALE}"
echo "mouth_margin=${MOUTH_MARGIN}"
echo "matte_model=${MATTE_MODEL}"
echo "speed=${SPEED}"
echo "no_enhance=${NO_ENHANCE}"

enter_dir() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "DRY-RUN cd $1"
    return 0
  fi
  pushd "$1" >/dev/null
}

leave_dir() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    return 0
  fi
  popd >/dev/null
}

run() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf 'DRY-RUN'
    printf ' %q' "$@"
    printf '\n'
    return 0
  fi
  local rc=0
  set +e
  "$@" > "${JOB}/.cmd.out" 2>&1
  rc=$?
  set -e
  sed -e '/\%|/d' -e '/━/d' "${JOB}/.cmd.out" >> "${JOB}/log.txt" || true
  rm -f "${JOB}/.cmd.out"
  if [[ "${rc}" -ne 0 ]]; then
    echo "command failed (exit ${rc}):" >&2
    printf ' %q' "$@" >&2
    printf '\n' >&2
    echo "see ${JOB}/log.txt" >&2
    tail -n 40 "${JOB}/log.txt" >&2 || true
    exit 1
  fi
}

newest_mp4() {
  local dir="$1" exclude="${2:-}"
  if [[ ! -d "${dir}" ]]; then
    printf ''
    return 0
  fi
  local line
  if [[ -n "${exclude}" ]]; then
    line="$(find "${dir}" -maxdepth 1 -type f -name '*.mp4' ! -name "${exclude}" -printf '%T@ %p\n' | sort -n | tail -n 1 || true)"
  else
    line="$(find "${dir}" -maxdepth 1 -type f -name '*.mp4' -printf '%T@ %p\n' | sort -n | tail -n 1 || true)"
  fi
  if [[ -z "${line}" ]]; then
    printf ''
    return 0
  fi
  printf '%s' "${line#* }"
}

swap_ext() {
  printf '%s%s' "${1%.*}" "$2"
}

started="$(date +%s)"
echo "[1/3] TTS (Kokoro, voice ${VOICE})..."
wav="${JOB}/speech.wav"
run "$(require_py tts-venv)" "${AVATAR_ROOT}/tts.py" "${TRANSCRIPT}" "${wav}" --voice "${VOICE}" --speed "${SPEED}"

if [[ "${MOTION}" == still ]]; then
  echo "[2/3] Talking head (SadTalker, still)..."
  enter_dir "${AVATAR_ROOT}/SadTalker"
  still_args=(
    inference.py
    --driven_audio "${wav}"
    --source_image "${FACE}"
    --result_dir "${JOB}/st"
    --still
    --preprocess full
    --size "${SIZE}"
    --expression_scale "${EXPRESSION_SCALE}"
  )
  if [[ "${NO_ENHANCE}" -eq 0 ]]; then
    still_args+=(--enhancer gfpgan)
  fi
  run "$(require_py sadtalker-venv)" "${still_args[@]}"
  leave_dir
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    vid="${JOB}/st/talking.mp4"
  else
    vid="$(newest_mp4 "${JOB}/st")"
  fi
else
  echo "[2/3] Talking head (SadTalker motion, pose ${POSE_STYLE} -> LivePortrait)..."
  enter_dir "${AVATAR_ROOT}/SadTalker"
  run "$(require_py sadtalker-venv)" \
    inference.py \
    --driven_audio "${wav}" \
    --source_image "${FACE}" \
    --result_dir "${JOB}/st" \
    --preprocess crop \
    --size "${SIZE}" \
    --pose_style "${POSE_STYLE}" \
    --expression_scale "${EXPRESSION_SCALE}"
  leave_dir
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    drv="${JOB}/st/driving.mp4"
  else
    drv="$(newest_mp4 "${JOB}/st")"
    if [[ -z "${drv}" ]]; then
      echo "error: SadTalker produced no driving video. See ${JOB}/log.txt" >&2
      exit 1
    fi
  fi
  enter_dir "${AVATAR_ROOT}/LivePortrait"
  run "$(require_py lp-venv)" \
    inference.py \
    -s "${FACE}" \
    -d "${drv}" \
    -o "${JOB}/lp" \
    --driving_option expression-friendly \
    --driving_multiplier "${LIVELINESS}"
  leave_dir
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    vid="${JOB}/lp/talking.mp4"
  else
    vid="$(newest_mp4 "${JOB}/lp" '*_concat*')"
  fi
  if [[ "${MOTION}" == musetalk ]]; then
    if [[ "${DRY_RUN}" -eq 0 && -z "${vid}" ]]; then
      echo "error: LivePortrait produced no video. See ${JOB}/log.txt" >&2
      exit 1
    fi
    echo "[2b] Lip sync (MuseTalk 1.5, jaw margin ${MOUTH_MARGIN})..."
    lp_scaled="${JOB}/lp_scaled.mp4"
    run "${FFMPEG}" -y -loglevel error -i "${vid}" -vf fps=25 -an -c:v libx264 -crf 14 -pix_fmt yuv420p "${lp_scaled}"
    if [[ "${lp_scaled}" == *'"'* || "${wav}" == *'"'* ]]; then
      echo "error: paths contain a double quote; MuseTalk's yaml cannot quote them" >&2
      exit 1
    fi
    if [[ "${DRY_RUN}" -eq 1 ]]; then
      echo "DRY-RUN write ${JOB}/mt.yaml (video=${lp_scaled}, audio=${wav})"
    else
      {
        printf 'task_0:\n'
        printf ' video_path: "%s"\n' "${lp_scaled}"
        printf ' audio_path: "%s"\n' "${wav}"
      } > "${JOB}/mt.yaml"
    fi
    enter_dir "${AVATAR_ROOT}/MuseTalk"
    run "$(require_py musetalk-venv)" \
      -m scripts.inference \
      --inference_config "${JOB}/mt.yaml" \
      --result_dir "${JOB}/mt" \
      --unet_model_path models/musetalkV15/unet.pth \
      --unet_config models/musetalkV15/musetalk.json \
      --version v15 \
      --use_float16 \
      --ffmpeg_path "$(dirname "${FFMPEG}")" \
      --output_vid_name mt.mp4 \
      --extra_margin "${MOUTH_MARGIN}"
    leave_dir
    if [[ "${DRY_RUN}" -eq 1 ]]; then
      vid="${JOB}/mt/v15/mt.mp4"
    else
      vid="$(find "${JOB}/mt" -type f -name 'mt.mp4' -print -quit || true)"
      if [[ -z "${vid}" ]]; then
        echo "error: MuseTalk produced no video. See ${JOB}/log.txt" >&2
        exit 1
      fi
    fi
  fi
fi

if [[ "${DRY_RUN}" -eq 0 && -z "${vid}" ]]; then
  echo "error: no video produced. See ${JOB}/log.txt" >&2
  exit 1
fi

echo "[3/3] Encoding H.264/AAC..."
need_matte=0
if [[ "${BACKGROUND}" != none || "${ALPHA}" != none ]]; then
  need_matte=1
fi
if [[ "${need_matte}" -eq 1 ]]; then
  enc="${JOB}/scaled.mp4"
else
  enc="${OUTPUT}"
fi
run "${FFMPEG}" -y -loglevel error \
  -i "${vid}" -i "${wav}" \
  -map 0:v:0 -map 1:a:0 \
  -vf "scale=-2:${OUTPUT_SIZE}:flags=lanczos" \
  -c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p \
  -c:a aac -b:a 192k -shortest -movflags +faststart \
  "${enc}"

if [[ "${need_matte}" -eq 1 ]]; then
  echo "[3b] Background matting (RobustVideoMatting ${MATTE_MODEL})..."
  matte_args=(
    "$(require_py lp-venv)"
    "${AVATAR_ROOT}/matte.py"
    "${enc}"
    "${wav}"
    --ffmpeg "${FFMPEG}"
    --model "${MATTE_MODEL}"
  )
  if [[ "${BACKGROUND}" == green ]]; then
    matte_args+=(--green "${OUTPUT}")
  elif [[ "${DRY_RUN}" -eq 1 ]]; then
    printf 'DRY-RUN cp %q %q\n' "${enc}" "${OUTPUT}"
  else
    cp -f "${enc}" "${OUTPUT}"
  fi
  case "${ALPHA}" in
    mov) matte_args+=(--alpha "$(swap_ext "${OUTPUT}" .mov)") ;;
    webm) matte_args+=(--alpha "$(swap_ext "${OUTPUT}" .webm)") ;;
    both)
      matte_args+=(--alpha "$(swap_ext "${OUTPUT}" .mov)")
      matte_args+=(--alpha "$(swap_ext "${OUTPUT}" .webm)")
      ;;
    none) ;;
  esac
  matte_started="$(date +%s)"
  run "${matte_args[@]}"
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    echo "Matting took $(( $(date +%s) - matte_started ))s"
  fi
  case "${ALPHA}" in
    mov) echo "ALPHA=$(swap_ext "${OUTPUT}" .mov)" ;;
    webm) echo "ALPHA=$(swap_ext "${OUTPUT}" .webm)" ;;
    both)
      echo "ALPHA=$(swap_ext "${OUTPUT}" .mov)"
      echo "ALPHA=$(swap_ext "${OUTPUT}" .webm)"
      ;;
    none) ;;
  esac
fi

if [[ "${DRY_RUN}" -eq 0 ]]; then
  echo "Done in $(( $(date +%s) - started ))s"
  if [[ "${KEEP_TEMP}" -eq 0 ]]; then
    rm -rf "${JOB}"
    JOB=""
  fi
fi
echo "OUTPUT=${OUTPUT}"
exit 0
