#!/usr/bin/env bash
# From a Mac (or any machine with ssh): upload a transcript, render, download.
# Uses the pod's direct SSH port (the "SSH over exposed TCP" command), which
# supports scp. The ssh.runpod.io proxy does not.
#
#   export RUNPOD_HOST=root@213.192.6.97
#   export RUNPOD_PORT=40180
#   export RUNPOD_KEY="$HOME/.ssh/id_ed25519"   # optional if the agent has the key
#   ./runpod/render_from_mac.sh transcript.txt ~/Desktop/sam.mp4 -- --voice persona_c
#
# Flags after the two paths, or after --, are passed to make_video.sh.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: ./runpod/render_from_mac.sh TRANSCRIPT LOCAL_OUTPUT [make_video options]

Required environment:
  RUNPOD_HOST    root@<pod public ip>
  RUNPOD_PORT    the exposed TCP port from the pod's Connect tab

Optional environment:
  RUNPOD_KEY     private key path (default: ssh uses the agent / default key)
  RUNPOD_DIR     repo on the pod (default: /workspace/RunPod)

Example:
  export RUNPOD_HOST=root@213.192.6.97
  export RUNPOD_PORT=40180
  export RUNPOD_KEY="$HOME/.ssh/id_ed25519"
  ./runpod/render_from_mac.sh transcript.txt ~/Desktop/sam.mp4

The pod must already be running and set up. This script does not start or stop it.
webm and mov files are downloaded next to LOCAL_OUTPUT when the render writes them.
EOF
}

DRY_RUN=0
POSITIONAL=()
EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --help|-h)
      usage
      exit 0
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --)
      shift
      while [[ $# -gt 0 ]]; do
        EXTRA+=("$1")
        shift
      done
      ;;
    --*)
      EXTRA+=("$1")
      shift
      if [[ $# -gt 0 && "$1" != --* && "$1" != -* ]]; then
        EXTRA+=("$1")
        shift
      fi
      ;;
    -*)
      echo "error: unknown option $1 (pass make_video options as --voice, not -Voice)" >&2
      exit 1
      ;;
    *)
      POSITIONAL+=("$1")
      shift
      ;;
  esac
done

if [[ ${#POSITIONAL[@]} -ne 2 ]]; then
  usage >&2
  exit 1
fi
TRANSCRIPT="${POSITIONAL[0]}"
LOCAL_OUTPUT="${POSITIONAL[1]}"

if [[ -z "${RUNPOD_HOST:-}" || -z "${RUNPOD_PORT:-}" ]]; then
  echo "error: set RUNPOD_HOST and RUNPOD_PORT (see --help)" >&2
  exit 1
fi
if [[ ! -f "${TRANSCRIPT}" ]]; then
  echo "error: transcript not found: ${TRANSCRIPT}" >&2
  exit 1
fi

RUNPOD_DIR="${RUNPOD_DIR:-/workspace/RunPod}"
transcript_dir="$(cd "$(dirname "${TRANSCRIPT}")" && pwd)"
TRANSCRIPT="${transcript_dir}/$(basename "${TRANSCRIPT}")"
mkdir -p "$(dirname "${LOCAL_OUTPUT}")"
output_dir="$(cd "$(dirname "${LOCAL_OUTPUT}")" && pwd)"
LOCAL_OUTPUT="${output_dir}/$(basename "${LOCAL_OUTPUT}")"

remote_in="${RUNPOD_DIR}/work/inbox/$(basename "${TRANSCRIPT}")"
remote_out="${RUNPOD_DIR}/output/$(basename "${LOCAL_OUTPUT}")"

SSH_BASE=(ssh -p "${RUNPOD_PORT}" -o StrictHostKeyChecking=accept-new)
SCP_BASE=(scp -P "${RUNPOD_PORT}" -o StrictHostKeyChecking=accept-new)
if [[ -n "${RUNPOD_KEY:-}" ]]; then
  SSH_BASE+=(-i "${RUNPOD_KEY}")
  SCP_BASE+=(-i "${RUNPOD_KEY}")
fi

remote_cmd="cd $(printf '%q' "${RUNPOD_DIR}") && ./make_video.sh $(printf '%q' "${remote_in}") $(printf '%q' "${remote_out}")"
if [[ ${#EXTRA[@]} -gt 0 ]]; then
  for arg in "${EXTRA[@]}"; do
    remote_cmd="${remote_cmd} $(printf '%q' "${arg}")"
  done
fi

run_ssh() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf 'DRY-RUN'
    printf ' %q' "${SSH_BASE[@]}" "${RUNPOD_HOST}" "$1"
    printf '\n'
    return 0
  fi
  "${SSH_BASE[@]}" "${RUNPOD_HOST}" "$1"
}

run_scp_up() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf 'DRY-RUN'
    printf ' %q' "${SCP_BASE[@]}" "$1" "${RUNPOD_HOST}:$2"
    printf '\n'
    return 0
  fi
  "${SCP_BASE[@]}" "$1" "${RUNPOD_HOST}:$2"
}

run_scp_down() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf 'DRY-RUN'
    printf ' %q' "${SCP_BASE[@]}" "${RUNPOD_HOST}:$1" "$2"
    printf '\n'
    return 0
  fi
  "${SCP_BASE[@]}" "${RUNPOD_HOST}:$1" "$2"
}

echo "uploading $(basename "${TRANSCRIPT}")"
run_ssh "mkdir -p $(printf '%q' "${RUNPOD_DIR}/work/inbox") $(printf '%q' "${RUNPOD_DIR}/output")"
run_scp_up "${TRANSCRIPT}" "${remote_in}"
echo "rendering on the pod"
if [[ "${DRY_RUN}" -eq 1 ]]; then
  run_ssh "${remote_cmd}"
  echo "DRY-RUN download ${remote_out} -> ${LOCAL_OUTPUT}"
  echo "DRY-RUN download webm and mov beside ${LOCAL_OUTPUT} when the render writes them"
  exit 0
fi

log="$(mktemp)"
set +e
"${SSH_BASE[@]}" "${RUNPOD_HOST}" "${remote_cmd}" | tee "${log}"
ssh_rc=${PIPESTATUS[0]}
set -e
if [[ "${ssh_rc}" -ne 0 ]]; then
  echo "error: remote render failed (exit ${ssh_rc})" >&2
  rm -f "${log}"
  exit "${ssh_rc}"
fi
if ! grep -q '^OUTPUT=' "${log}"; then
  echo "error: remote render did not print OUTPUT=" >&2
  rm -f "${log}"
  exit 1
fi
rm -f "${log}"

echo "downloading ${LOCAL_OUTPUT}"
run_scp_down "${remote_out}" "${LOCAL_OUTPUT}"
base="${LOCAL_OUTPUT%.*}"
remote_base="${remote_out%.*}"
for ext in webm mov; do
  if "${SSH_BASE[@]}" "${RUNPOD_HOST}" "test -f $(printf '%q' "${remote_base}.${ext}")"; then
    echo "downloading ${base}.${ext}"
    run_scp_down "${remote_base}.${ext}" "${base}.${ext}"
  fi
done
echo "OUTPUT=${LOCAL_OUTPUT}"
