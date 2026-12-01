#!/usr/bin/env bash
# One-shot test run on a throwaway RunPod GPU pod, with guaranteed teardown.
#
# Run this from the Mac (or any machine with curl, jq, ssh and scp):
#
#   export RUNPOD_API_KEY=...            # runpod.io > Settings > API Keys
#   ./runpod/test_pod.sh
#
# It creates a cheap pod, clones this repo onto it, runs runpod/setup.sh,
# renders a transcript, downloads the video and all logs, then terminates
# the pod. Teardown is layered so a forgotten pod cannot keep billing:
#
#   1. A trap on EXIT, INT, TERM and HUP terminates the pod however this
#      script ends (success, error, Ctrl-C, closed terminal), then checks
#      the API until the pod is really gone.
#   2. The pod starts with a watchdog that terminates itself after
#      --max-minutes, even if this machine sleeps, loses its network, or the
#      script is killed with kill -9.
#   3. ./runpod/test_pod.sh --cleanup terminates every pod whose name starts
#      with the test prefix, for anything that slipped through.
set -euo pipefail

API="${RUNPOD_API_URL:-https://rest.runpod.io/v1}"
NAME_PREFIX="avatar-test-"
REPO_URL="https://github.com/pborgen/runpod.git"

# Cheapest cards that fit the default 512 px Sam render (16 GB+), in order.
DEFAULT_GPUS=("NVIDIA RTX A5000" "NVIDIA GeForce RTX 3090" "NVIDIA RTX A4500" "NVIDIA RTX A4000")
GPUS=()
CLOUD="COMMUNITY"
MAX_MINUTES=150
VOLUME_GB=80
CONTAINER_GB=30
IMAGE="runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
BRANCH=""
TRANSCRIPT=""
OUT_DIR=""
SSH_KEY="${RUNPOD_KEY:-$HOME/.ssh/id_ed25519}"
SETUP_ARGS=(--skip-echomimic)
RENDER_ARGS=()
KEEP=0
DRY_RUN=0
CLEANUP_ONLY=0

usage() {
  cat <<'EOF'
Usage: ./runpod/test_pod.sh [options] [-- make_video options]

Creates a throwaway GPU pod, runs setup and one render, downloads the
results and logs, and always terminates the pod.

Required environment:
  RUNPOD_API_KEY         RunPod API key

Options:
  --gpu NAME             GPU type id, repeatable, tried in order
                         (default: RTX A5000, RTX 3090, RTX A4500, RTX A4000)
  --cloud TYPE           COMMUNITY (default, cheapest) or SECURE
  --max-minutes N        hard limit; the pod deletes itself after this
                         (default 150; first setup downloads tens of GB)
  --transcript PATH      local transcript to render
                         (default: the repo's transcripts/sample.txt)
  --branch NAME          branch of this repo to clone on the pod
                         (default: the current local branch)
  --out-dir DIR          where video and logs land
                         (default: ./test-output/<timestamp>)
  --key PATH             SSH private key; PATH.pub is sent to the pod
                         (default: $RUNPOD_KEY or ~/.ssh/id_ed25519)
  --volume-gb N          pod volume at /workspace (default 80)
  --image NAME           container image (default: a RunPod PyTorch image)
  --with-echomimic       also install EchoMimic (about 12 GB more)
  --keep                 on success, leave the pod up for poking around.
                         The --max-minutes watchdog still deletes it.
  --cleanup              terminate every pod named avatar-test-* and exit
  --dry-run              print the plan, create nothing
  -h, --help             this text

Everything after -- goes to make_video.sh, for example:
  ./runpod/test_pod.sh -- --motion still
EOF
}

die() { echo "error: $*" >&2; exit 1; }
log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPUS+=("$2"); shift 2 ;;
    --cloud) CLOUD="$(printf '%s' "$2" | tr '[:lower:]' '[:upper:]')"; shift 2 ;;
    --max-minutes) MAX_MINUTES="$2"; shift 2 ;;
    --transcript) TRANSCRIPT="$2"; shift 2 ;;
    --branch) BRANCH="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --key) SSH_KEY="$2"; shift 2 ;;
    --volume-gb) VOLUME_GB="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --with-echomimic) SETUP_ARGS=(); shift ;;
    --keep) KEEP=1; shift ;;
    --cleanup) CLEANUP_ONLY=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    --) shift; RENDER_ARGS=("$@"); break ;;
    *) usage >&2; die "unknown option $1" ;;
  esac
done

[[ ${#GPUS[@]} -gt 0 ]] || GPUS=("${DEFAULT_GPUS[@]}")
[[ "${CLOUD}" == "COMMUNITY" || "${CLOUD}" == "SECURE" ]] || die "--cloud must be COMMUNITY or SECURE"
[[ "${MAX_MINUTES}" =~ ^[0-9]+$ && "${MAX_MINUTES}" -ge 10 ]] || die "--max-minutes must be a whole number, at least 10"

for tool in curl jq ssh scp; do
  command -v "${tool}" >/dev/null 2>&1 || die "${tool} is not installed (on a Mac: brew install ${tool})"
done
if [[ "${DRY_RUN}" -eq 0 ]]; then
  [[ -n "${RUNPOD_API_KEY:-}" ]] || die "set RUNPOD_API_KEY (runpod.io > Settings > API Keys)"
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# ---------------------------------------------------------------- API calls

api() {
  # api METHOD PATH [JSON]. Sets API_STATUS and API_BODY; fails on HTTP >= 400
  # or a network error. Not meant for $(...), which would lose the globals.
  local method="$1" path="$2" body="${3:-}" out
  local args=(-sS -o "" -w '%{http_code}' -X "${method}" "${API}${path}"
              -H "Authorization: Bearer ${RUNPOD_API_KEY}")
  out="$(mktemp)"
  args[2]="${out}"
  if [[ -n "${body}" ]]; then
    args+=(-H 'Content-Type: application/json' --data "${body}")
  fi
  API_STATUS="$(curl "${args[@]}" 2>/dev/null)" || API_STATUS="000"
  API_BODY="$(cat "${out}")"
  rm -f "${out}"
  [[ "${API_STATUS}" =~ ^[0-9]+$ && "${API_STATUS}" -ge 200 && "${API_STATUS}" -lt 400 ]]
}

pod_gone() {
  # True when the API no longer knows the pod (404) or reports it terminated.
  if api GET "/pods/$1"; then
    [[ -z "${API_BODY}" || "${API_BODY}" == "null" ]] && return 0
    [[ "$(jq -r '.desiredStatus // empty' <<<"${API_BODY}" 2>/dev/null)" == "TERMINATED" ]] && return 0
    return 1
  fi
  [[ "${API_STATUS}" == "404" ]]
}

terminate_pod() {
  local id="$1" i
  for i in 1 2 3 4 5 6; do
    api DELETE "/pods/${id}" || true
    sleep 5
    if pod_gone "${id}"; then
      log "pod ${id} terminated"
      return 0
    fi
    log "pod ${id} still listed, retrying delete (${i}/6)"
    sleep $((i * 5))
  done
  cat >&2 <<EOF

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
  COULD NOT CONFIRM POD ${id} IS TERMINATED. It may still be billing.
  Terminate it in the RunPod console (Pods), or run:
    ./runpod/test_pod.sh --cleanup
  Its own watchdog deletes it at the --max-minutes limit regardless.
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
EOF
  return 1
}

cleanup_all() {
  local ids id
  api GET "/pods" || die "could not list pods (HTTP ${API_STATUS})"
  ids="$(jq -r --arg p "${NAME_PREFIX}" '.[] | select(.name | startswith($p)) | .id' <<<"${API_BODY}")"
  if [[ -z "${ids}" ]]; then
    log "no ${NAME_PREFIX}* pods found"
    return 0
  fi
  local rc=0
  while read -r id; do
    [[ -n "${id}" ]] || continue
    log "terminating ${id}"
    terminate_pod "${id}" || rc=1
  done <<<"${ids}"
  return "${rc}"
}

if [[ "${CLEANUP_ONLY}" -eq 1 ]]; then
  cleanup_all
  exit $?
fi

# ------------------------------------------------------------------ inputs

[[ -f "${SSH_KEY}" && -f "${SSH_KEY}.pub" ]] || die "need ${SSH_KEY} and ${SSH_KEY}.pub (use --key)"
TRANSCRIPT="${TRANSCRIPT:-${REPO_ROOT}/transcripts/sample.txt}"
[[ -f "${TRANSCRIPT}" ]] || die "transcript not found: ${TRANSCRIPT}"
if [[ -z "${BRANCH}" ]]; then
  BRANCH="$(git -C "${REPO_ROOT}" rev-parse --abbrev-ref HEAD 2>/dev/null || echo main)"
  [[ "${BRANCH}" != "HEAD" ]] || BRANCH="main"
fi
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/test-output/${STAMP}}"
POD_NAME="${NAME_PREFIX}${STAMP}"

# The pod deletes itself after MAX_MINUTES. RUNPOD_POD_ID and RUNPOD_API_KEY
# (a key scoped to this pod) are set by RunPod inside every pod. Then hand
# over to the image's normal start script, which sets up sshd.
WATCHDOG="( sleep $((MAX_MINUTES * 60)); \
echo watchdog: max-minutes reached, deleting pod; \
curl -sf -X DELETE -H \"Authorization: Bearer \${RUNPOD_API_KEY}\" ${API}/pods/\${RUNPOD_POD_ID} \
|| runpodctl pod delete \${RUNPOD_POD_ID} || runpodctl remove pod \${RUNPOD_POD_ID} || runpodctl pod stop \${RUNPOD_POD_ID} || runpodctl stop pod \${RUNPOD_POD_ID} \
) >/tmp/watchdog.log 2>&1 & \
echo \$((\$(date +%s) + ${MAX_MINUTES} * 60)) > /tmp/watchdog.deadline; \
exec /start.sh"

CREATE_BODY="$(jq -n \
  --arg name "${POD_NAME}" \
  --arg image "${IMAGE}" \
  --arg cloud "${CLOUD}" \
  --arg pub "$(cat "${SSH_KEY}.pub")" \
  --arg cmd "${WATCHDOG}" \
  --argjson vol "${VOLUME_GB}" \
  --argjson disk "${CONTAINER_GB}" \
  --argjson gpus "$(printf '%s\n' "${GPUS[@]}" | jq -R . | jq -s .)" \
  '{name: $name, imageName: $image, cloudType: $cloud,
    gpuTypeIds: $gpus, gpuTypePriority: "custom", gpuCount: 1,
    interruptible: false, supportPublicIp: true,
    containerDiskInGb: $disk, volumeInGb: $vol, volumeMountPath: "/workspace",
    ports: ["22/tcp"], env: {PUBLIC_KEY: $pub},
    dockerStartCmd: ["bash", "-c", $cmd]}')"

REMOTE_DIR="/workspace/RunPod"
REMOTE_TRANSCRIPT="${REMOTE_DIR}/work/inbox/$(basename "${TRANSCRIPT}")"
REMOTE_OUT="${REMOTE_DIR}/output/test.mp4"
render_q=""
for a in ${RENDER_ARGS[@]+"${RENDER_ARGS[@]}"}; do render_q+=" $(printf '%q' "${a}")"; done
setup_q=""
for a in ${SETUP_ARGS[@]+"${SETUP_ARGS[@]}"}; do setup_q+=" $(printf '%q' "${a}")"; done

# The job runs detached on the pod so a dropped SSH connection does not kill
# setup halfway. This script polls its log and exit code.
REMOTE_JOB="set -uo pipefail
exec > /workspace/test-run.log 2>&1
echo \"== \$(date -u) start\"
nvidia-smi || true
df -h /workspace || true
step() { echo; echo \"== \$(date -u) \$*\"; }
step clone ${BRANCH}
if [ ! -d ${REMOTE_DIR}/.git ]; then
  git clone --branch $(printf '%q' "${BRANCH}") ${REPO_URL} ${REMOTE_DIR} || { echo 10 > /workspace/test-run.rc; exit 10; }
fi
cd ${REMOTE_DIR} || { echo 11 > /workspace/test-run.rc; exit 11; }
git log -1 --oneline
mkdir -p $(dirname "${REMOTE_TRANSCRIPT}") && cp /workspace/test-transcript.txt ${REMOTE_TRANSCRIPT}
step setup
SECONDS=0
bash runpod/setup.sh${setup_q}
rc=\$?
echo \"setup took \${SECONDS}s, exit \${rc}\"
[ \$rc -eq 0 ] || { echo 20 > /workspace/test-run.rc; exit 20; }
step render
SECONDS=0
./make_video.sh ${REMOTE_TRANSCRIPT} ${REMOTE_OUT}${render_q}
rc=\$?
echo \"render took \${SECONDS}s, exit \${rc}\"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv || true
[ \$rc -eq 0 ] || { echo 30 > /workspace/test-run.rc; exit 30; }
step done
echo 0 > /workspace/test-run.rc"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "Pod request (POST ${API}/pods):"
  jq '.env.PUBLIC_KEY = "<your public key>"' <<<"${CREATE_BODY}"
  echo
  echo "Job that runs detached on the pod:"
  echo "${REMOTE_JOB}"
  echo
  echo "Results and logs would go to ${OUT_DIR}"
  exit 0
fi

# --------------------------------------------------------- create and clean up

mkdir -p "${OUT_DIR}"
exec > >(tee -a "${OUT_DIR}/launcher.log") 2>&1

POD_ID=""
FINISHED=0
on_exit() {
  local rc=$?
  trap - EXIT INT TERM HUP
  if [[ -n "${POD_ID}" ]]; then
    if [[ -n "${SSH_HOST:-}" ]]; then
      log "collecting logs before teardown"
      fetch_logs || true
    fi
    if [[ "${KEEP}" -eq 1 && "${FINISHED}" -eq 1 ]]; then
      log "--keep: leaving pod ${POD_ID} up. Its watchdog deletes it at the ${MAX_MINUTES}-minute mark."
      log "ssh: ssh -p ${SSH_PORT} -i ${SSH_KEY} root@${SSH_HOST}"
      log "delete now: ./runpod/test_pod.sh --cleanup"
    else
      log "terminating pod ${POD_ID}"
      terminate_pod "${POD_ID}" || rc=1
    fi
  fi
  log "results and logs: ${OUT_DIR}"
  exit "${rc}"
}
trap on_exit EXIT
trap 'log "interrupted"; exit 130' INT
trap 'log "terminated"; exit 143' TERM
trap 'log "hangup"; exit 129' HUP

log "creating ${POD_NAME} (${CLOUD}, first available of: ${GPUS[*]})"
api POST "/pods" "${CREATE_BODY}" || {
  echo "${API_BODY}" >&2
  # A timeout can hide a pod that was created anyway. Look for it by name.
  sleep 10
  if api GET "/pods"; then
    POD_ID="$(jq -r --arg n "${POD_NAME}" '[.[] | select(.name == $n) | .id][0] // empty' <<<"${API_BODY}" 2>/dev/null || true)"
  fi
  die "pod create failed (HTTP ${API_STATUS}). If no GPU was available, retry later or add --gpu / --cloud SECURE."
}
POD_ID="$(jq -r '.id // empty' <<<"${API_BODY}")"
[[ -n "${POD_ID}" ]] || { echo "${API_BODY}" >&2; die "create returned no pod id"; }
log "pod ${POD_ID} created; it deletes itself after ${MAX_MINUTES} minutes no matter what"

SSH_HOST=""
SSH_PORT=""
log "waiting for a public IP and SSH port"
for _ in $(seq 1 90); do
  info=""
  api GET "/pods/${POD_ID}" && info="${API_BODY}"
  SSH_HOST="$(jq -r '.publicIp // empty' <<<"${info}" 2>/dev/null || true)"
  SSH_PORT="$(jq -r '.portMappings["22"] // empty' <<<"${info}" 2>/dev/null || true)"
  [[ -n "${SSH_HOST}" && -n "${SSH_PORT}" ]] && break
  sleep 10
done
if [[ -z "${SSH_HOST}" || -z "${SSH_PORT}" ]]; then
  SSH_HOST=""
  die "pod never exposed SSH within 15 minutes"
fi
log "gpu: $(jq -r '.machine.gpuDisplayName // .gpu.displayName // .gpuTypeId // "?"' <<<"${info}"), \$$(jq -r '.costPerHr // "?"' <<<"${info}")/hr"
log "ssh: ssh -p ${SSH_PORT} -i ${SSH_KEY} root@${SSH_HOST}"

KNOWN_HOSTS="${OUT_DIR}/known_hosts"
SSH=(ssh -p "${SSH_PORT}" -i "${SSH_KEY}" -o StrictHostKeyChecking=accept-new
     -o UserKnownHostsFile="${KNOWN_HOSTS}" -o ConnectTimeout=15
     -o ServerAliveInterval=30 -o BatchMode=yes "root@${SSH_HOST}")
SCP=(scp -P "${SSH_PORT}" -i "${SSH_KEY}" -o StrictHostKeyChecking=accept-new
     -o UserKnownHostsFile="${KNOWN_HOSTS}" -o ConnectTimeout=15 -o BatchMode=yes)

fetch_logs() {
  "${SCP[@]}" "root@${SSH_HOST}:/workspace/test-run.log" "${OUT_DIR}/pod-run.log" 2>/dev/null || true
  "${SSH[@]}" "cd ${REMOTE_DIR} 2>/dev/null && tar czf - work/*/log.txt 2>/dev/null" \
    > "${OUT_DIR}/job-logs.tgz" 2>/dev/null || true
  [[ -s "${OUT_DIR}/job-logs.tgz" ]] || rm -f "${OUT_DIR}/job-logs.tgz"
}

for i in $(seq 1 60); do
  "${SSH[@]}" true 2>/dev/null && break
  [[ "${i}" -lt 60 ]] || die "SSH did not come up within 10 minutes"
  sleep 10
done
# shellcheck disable=SC2016  # expands on the pod
log "ssh is up; watchdog deadline: $("${SSH[@]}" 'date -u -d @$(cat /tmp/watchdog.deadline) 2>/dev/null || echo MISSING')"
if ! "${SSH[@]}" "pgrep -fx 'sleep $((MAX_MINUTES * 60))' >/dev/null" 2>/dev/null; then
  log "warning: could not confirm the pod watchdog is running; the local trap still deletes the pod"
fi

log "uploading $(basename "${TRANSCRIPT}") and starting the job"
"${SSH[@]}" "cat > /workspace/test-run.sh && rm -f /workspace/test-run.rc" <<<"${REMOTE_JOB}"
"${SCP[@]}" "${TRANSCRIPT}" "root@${SSH_HOST}:/workspace/test-transcript.txt" >/dev/null
"${SSH[@]}" "setsid nohup bash /workspace/test-run.sh >/dev/null 2>&1 < /dev/null &"

# Stream the pod's log until the job writes its exit code. SSH hiccups are
# retried; the job itself keeps running on the pod.
offset=0
rc=""
while :; do
  sleep 20
  size="$("${SSH[@]}" "stat -c %s /workspace/test-run.log 2>/dev/null || echo 0" 2>/dev/null || echo "")"
  if [[ "${size}" =~ ^[0-9]+$ && "${size}" -gt "${offset}" ]]; then
    "${SSH[@]}" "tail -c +$((offset + 1)) /workspace/test-run.log | head -c $((size - offset))" 2>/dev/null \
      && offset="${size}"
  fi
  rc="$("${SSH[@]}" "cat /workspace/test-run.rc 2>/dev/null" 2>/dev/null || true)"
  [[ -n "${rc}" ]] && break
done
echo

case "${rc}" in
  0) log "setup and render succeeded" ;;
  10|11) die "clone failed on the pod (exit ${rc}); see ${OUT_DIR}/pod-run.log" ;;
  20) die "setup.sh failed (exit ${rc}); see ${OUT_DIR}/pod-run.log" ;;
  30) die "make_video.sh failed (exit ${rc}); see ${OUT_DIR}/pod-run.log and job-logs.tgz" ;;
  *) die "job ended with exit ${rc}; see ${OUT_DIR}/pod-run.log" ;;
esac

log "downloading the render"
for ext in mp4 webm mov; do
  "${SCP[@]}" "root@${SSH_HOST}:${REMOTE_OUT%.mp4}.${ext}" "${OUT_DIR}/test.${ext}" >/dev/null 2>&1 \
    && log "got ${OUT_DIR}/test.${ext}"
done
[[ -f "${OUT_DIR}/test.mp4" ]] || die "render reported success but test.mp4 could not be downloaded"
FINISHED=1
echo "OUTPUT=${OUT_DIR}/test.mp4"
