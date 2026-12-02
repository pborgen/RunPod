#!/usr/bin/env bash
# One process: rent a GPU pod, render, upload everything to S3, delete the pod.
#
# Run this from the Mac (needs curl, jq and the aws CLI with working creds):
#
#   ./runpod/pod_render.sh --s3 s3://avatar-renders-299427288298
#   ./runpod/pod_render.sh --s3 s3://bucket/prefix --transcript t.txt -- --voice persona_c
#
# Steps: pick the cheapest suitable GPU that has stock, create the pod, clone
# this repo on it, run runpod/setup.sh and make_video.sh, upload the video,
# the job's work folder and every log to s3://.../runs/<timestamp>/, then
# terminate the pod and confirm with the API that it is gone.
#
# The pod is deleted in every case. Teardown is layered:
#
#   1. A trap on EXIT, INT, TERM and HUP terminates the pod however this
#      script ends (success, error, Ctrl-C, closed terminal), then polls the
#      API until the pod is really gone.
#   2. The pod starts with an on-pod watchdog that deletes it after
#      --max-minutes, even if this machine sleeps, loses its network, or this
#      script is killed with kill -9.
#   3. ./runpod/pod_render.sh --cleanup terminates every pod this tool made
#      (names avatar-job-* and avatar-test-*), for anything that slipped by.
#
# S3 credentials: the pod never sees your long-lived AWS keys. This script
# mints a federation token that can only write under this run's S3 prefix and
# expires 30 minutes after the watchdog deadline.
set -euo pipefail

API="${RUNPOD_API_URL:-https://api.runpod.io/v2}"
NAME_PREFIX="avatar-job-"
CLEANUP_PREFIXES=("avatar-job-" "avatar-test-")
REPO_URL="https://github.com/pborgen/runpod.git"

# GPUs the pipeline is known to run on: 16 GB+ Ampere/Ada cards that the
# pinned torch builds support. The cheapest one with stock right now wins.
ALLOWED_GPUS=(
  "NVIDIA RTX A4000" "NVIDIA RTX A4500" "NVIDIA RTX A5000"
  "NVIDIA RTX 2000 Ada Generation" "NVIDIA RTX 4000 Ada Generation"
  "NVIDIA GeForce RTX 3090" "NVIDIA GeForce RTX 3090 Ti"
  "NVIDIA GeForce RTX 4080" "NVIDIA GeForce RTX 4080 SUPER" "NVIDIA GeForce RTX 4090"
  "NVIDIA RTX A6000" "NVIDIA A40" "NVIDIA L4" "NVIDIA RTX 5000 Ada Generation"
  "NVIDIA L40" "NVIDIA L40S" "NVIDIA RTX 6000 Ada Generation"
)
GPUS=()
CLOUD="ANY"
MAX_PRICE="0.60"
MAX_MINUTES=150
VOLUME_GB=80
CONTAINER_GB=30
IMAGE="runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
MIN_CUDA="12.4"
BRANCH="main"
TRANSCRIPT=""
OUT_DIR=""
S3_BASE="${AVATAR_S3_URI:-}"
SETUP_ARGS=(--skip-echomimic)
RENDER_ARGS=()
DOWNLOAD=0
KEEP=0
DRY_RUN=0
CLEANUP_ONLY=0

usage() {
  cat <<'EOF'
Usage: ./runpod/pod_render.sh --s3 s3://BUCKET[/PREFIX] [options] [-- make_video options]

Rents a GPU pod, runs setup and one render, uploads the video, the job's
work folder and all logs to S3, and always terminates the pod.

Needs:
  RunPod API key         $RUNPOD_API_KEY, or the apikey in ~/.runpod/config.toml
  AWS credentials        whatever the aws CLI uses here (profile, env, SSO)

Options:
  --s3 URI               where results go; each run writes URI/runs/<timestamp>/
                         (or set AVATAR_S3_URI)
  --transcript PATH      local transcript to render
                         (default: the repo's transcripts/sample.txt)
  --gpu NAME             GPU type id, repeatable, tried in the order given.
                         Default: every allowed GPU with stock, cheapest first.
  --cloud TYPE           COMMUNITY, SECURE or ANY (default ANY, by price)
  --max-price USD        skip GPUs above this hourly price (default 0.60)
  --max-minutes N        hard limit; the pod deletes itself after this
                         (default 150; first setup downloads tens of GB)
  --branch NAME          branch of this repo to clone on the pod (default main)
  --out-dir DIR          local folder for the launcher log
                         (default: ./test-output/<timestamp>)
  --download             also copy the rendered video from S3 to --out-dir
  --volume-gb N          pod volume at /workspace (default 80)
  --image NAME           container image (default: a RunPod PyTorch image)
  --with-echomimic       also install EchoMimic (about 12 GB more)
  --keep                 on success, leave the pod up for poking around.
                         The --max-minutes watchdog still deletes it.
  --cleanup              terminate every avatar-job-* / avatar-test-* pod and exit
  --dry-run              show the GPU plan and the pod request, create nothing
  -h, --help             this text

Everything after -- goes to make_video.sh, for example:
  ./runpod/pod_render.sh --s3 s3://bucket -- --motion still
EOF
}

die() { echo "error: $*" >&2; exit 1; }
log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --s3) S3_BASE="$2"; shift 2 ;;
    --gpu) GPUS+=("$2"); shift 2 ;;
    --cloud) CLOUD="$(printf '%s' "$2" | tr '[:lower:]' '[:upper:]')"; shift 2 ;;
    --max-price) MAX_PRICE="$2"; shift 2 ;;
    --max-minutes) MAX_MINUTES="$2"; shift 2 ;;
    --transcript) TRANSCRIPT="$2"; shift 2 ;;
    --branch) BRANCH="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --download) DOWNLOAD=1; shift ;;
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

[[ "${CLOUD}" =~ ^(COMMUNITY|SECURE|ANY)$ ]] || die "--cloud must be COMMUNITY, SECURE or ANY"
[[ "${MAX_MINUTES}" =~ ^[0-9]+$ && "${MAX_MINUTES}" -ge 10 ]] || die "--max-minutes must be a whole number, at least 10"
[[ "${MAX_PRICE}" =~ ^[0-9]+(\.[0-9]+)?$ ]] || die "--max-price must be a number"

for tool in curl jq; do
  command -v "${tool}" >/dev/null 2>&1 || die "${tool} is not installed (on a Mac: brew install ${tool})"
done
if [[ -z "${RUNPOD_API_KEY:-}" && -f "${HOME}/.runpod/config.toml" ]]; then
  RUNPOD_API_KEY="$(sed -n 's/^[[:space:]]*apikey[[:space:]]*=[[:space:]]*"\(.*\)".*/\1/p' "${HOME}/.runpod/config.toml" | head -n 1)"
fi
[[ -n "${RUNPOD_API_KEY:-}" ]] || die "set RUNPOD_API_KEY (runpod.io > Settings > API Keys) or run: runpodctl config --apiKey ..."

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# ---------------------------------------------------------------- API calls

api() {
  # api METHOD PATH [JSON]. Sets API_STATUS and API_BODY; fails on HTTP >= 400
  # or a network error. Not meant for $(...), which would lose the globals.
  local method="$1" path="$2" body="${3:-}" out
  out="$(mktemp)"
  local args=(-sS -m 60 -o "${out}" -w '%{http_code}' -X "${method}" "${API}${path}"
              -H "Authorization: Bearer ${RUNPOD_API_KEY}")
  if [[ -n "${body}" ]]; then
    args+=(-H 'Content-Type: application/json' --data-binary @-)
  fi
  API_STATUS="$(curl "${args[@]}" 2>/dev/null <<<"${body}")" || API_STATUS="000"
  API_BODY="$(cat "${out}")"
  rm -f "${out}"
  [[ "${API_STATUS}" =~ ^[0-9]+$ && "${API_STATUS}" -ge 200 && "${API_STATUS}" -lt 400 ]]
}

api_detail() { jq -r '.detail // .title // .message // empty' <<<"${API_BODY}" 2>/dev/null | head -c 400 || true; }

pod_gone() {
  # True when the API no longer knows the pod (404) or reports it terminated.
  if api GET "/pods/$1"; then
    [[ "$(jq -r '.status // empty' <<<"${API_BODY}" 2>/dev/null)" == "TERMINATED" ]]
    return
  fi
  [[ "${API_STATUS}" == "404" ]]
}

terminate_pod() {
  local id="$1" i
  for i in 1 2 3 4 5 6 7 8; do
    api DELETE "/pods/${id}" || true
    sleep 3
    if pod_gone "${id}"; then
      log "pod ${id} terminated (confirmed by the API)"
      return 0
    fi
    log "pod ${id} still listed (HTTP ${API_STATUS}), retrying delete (${i}/8)"
    sleep $((i * 5))
  done
  cat >&2 <<EOF

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
  COULD NOT CONFIRM POD ${id} IS TERMINATED. It may still be billing.
  Terminate it in the RunPod console (Pods), or run:
    ./runpod/pod_render.sh --cleanup
  Its own watchdog deletes it at the --max-minutes limit regardless.
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
EOF
  return 1
}

list_our_pods() {
  # Prints the ids of every pod whose name has one of our prefixes.
  local cursor="" all="[]" prefixes
  prefixes="$(printf '%s\n' "${CLEANUP_PREFIXES[@]}" | jq -R . | jq -s .)"
  while :; do
    api GET "/pods?limit=500${cursor:+&cursor=${cursor}}" || die "could not list pods (HTTP ${API_STATUS}) $(api_detail)"
    all="$(jq -c --argjson a "${all}" '$a + (.pods // [])' <<<"${API_BODY}")"
    [[ "$(jq -r '.pagination.hasNextPage // false' <<<"${API_BODY}")" == "true" ]] || break
    cursor="$(jq -r '.pagination.nextCursor' <<<"${API_BODY}")"
  done
  jq -r --argjson p "${prefixes}" \
    '.[] | select(.status != "TERMINATED") | select(.name as $n | any($p[]; . as $x | $n | startswith($x))) | .id' <<<"${all}"
}

cleanup_all() {
  local ids id rc=0
  ids="$(list_our_pods)"
  if [[ -z "${ids}" ]]; then
    log "no ${CLEANUP_PREFIXES[*]/%/*} pods found"
    return 0
  fi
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

TRANSCRIPT="${TRANSCRIPT:-${REPO_ROOT}/transcripts/sample.txt}"
[[ -f "${TRANSCRIPT}" ]] || die "transcript not found: ${TRANSCRIPT}"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/test-output/${STAMP}}"
POD_NAME="${NAME_PREFIX}${STAMP}"
OUT_NAME="render"

[[ -n "${S3_BASE}" ]] || die "say where results go: --s3 s3://BUCKET[/PREFIX] (or set AVATAR_S3_URI)"
[[ "${S3_BASE}" =~ ^s3://([a-z0-9][a-z0-9.-]+[a-z0-9])(/.*)?$ ]] || die "--s3 must look like s3://bucket or s3://bucket/prefix"
S3_BUCKET="${BASH_REMATCH[1]}"
S3_PREFIX="${BASH_REMATCH[2]#/}"
S3_PREFIX="${S3_PREFIX%/}"
RUN_KEY="${S3_PREFIX:+${S3_PREFIX}/}runs/${STAMP}"
RUN_URI="s3://${S3_BUCKET}/${RUN_KEY}"

# --------------------------------------------------------------- GPU choice

CANDIDATES=()   # "CLOUD|GPU id|price" in the order they are tried

gpu_candidates() {
  local clouds=() c allowed
  case "${CLOUD}" in
    ANY) clouds=(COMMUNITY SECURE) ;;
    *) clouds=("${CLOUD}") ;;
  esac
  local rows="[]"
  for c in "${clouds[@]}"; do
    api GET "/catalog/gpus?include=AVAILABILITY&product=POD&cloud=${c}" || die "could not read the GPU catalog (HTTP ${API_STATUS}) $(api_detail)"
    rows="$(jq -c --argjson r "${rows}" --arg c "${c}" \
      '$r + [.gpus[] | {cloud: $c, id, avail: .availability,
                        price: (if $c == "COMMUNITY" then .price.community else .price.secure end),
                        ok: (if $c == "COMMUNITY" then .community else .secure end)}]' <<<"${API_BODY}")"
  done
  if [[ ${#GPUS[@]} -gt 0 ]]; then
    allowed="$(printf '%s\n' "${GPUS[@]}" | jq -R . | jq -s .)"
    # Keep the caller's order; within a GPU, cheaper cloud first. Stock is
    # not required: the create call is the real test.
    jq -r --argjson want "${allowed}" '
      [.[] | select(.ok == true and (.price // 0) > 0) | . as $g
       | ($want | index($g.id)) as $i | select($i != null) | . + {rank: $i}]
      | sort_by(.rank, .price)[] | "\(.cloud)|\(.id)|\(.price)"' <<<"${rows}"
  else
    allowed="$(printf '%s\n' "${ALLOWED_GPUS[@]}" | jq -R . | jq -s .)"
    jq -r --argjson want "${allowed}" --argjson max "${MAX_PRICE}" '
      [.[] | select(.ok == true and .avail != "NONE" and (.price // 0) > 0 and .price <= $max)
       | select(.id as $id | $want | index($id))]
      | sort_by(.price)[] | "\(.cloud)|\(.id)|\(.price)"' <<<"${rows}"
  fi
}

while IFS= read -r line; do
  [[ -n "${line}" ]] && CANDIDATES+=("${line}")
done < <(gpu_candidates)
[[ ${#CANDIDATES[@]} -gt 0 ]] || die "no allowed GPU has stock at or under \$${MAX_PRICE}/hr right now. Retry later, raise --max-price, or name one with --gpu."

# ------------------------------------------------------------------ the pod

# The pod deletes itself after MAX_MINUTES. RUNPOD_POD_ID and RUNPOD_API_KEY
# (a key scoped to this pod) are set by RunPod inside every pod. If every
# delete fails it stops the container, which at least ends GPU billing. Then
# it hands over to the image's normal start script.
WATCHDOG="mkdir -p /workspace/job; ( sleep $((MAX_MINUTES * 60)); \
echo \"\$(date -u) watchdog: max-minutes reached, deleting pod\"; \
for u in ${API}/pods/\${RUNPOD_POD_ID} https://rest.runpod.io/v1/pods/\${RUNPOD_POD_ID}; do \
curl -sf -m 30 -X DELETE -H \"Authorization: Bearer \${RUNPOD_API_KEY}\" \$u && exit 0; done; \
runpodctl remove pod \${RUNPOD_POD_ID} || runpodctl pod delete \${RUNPOD_POD_ID} \
|| runpodctl stop pod \${RUNPOD_POD_ID} || kill -TERM 1 \
) >/workspace/job/watchdog.log 2>&1 & \
echo \$((\$(date +%s) + ${MAX_MINUTES} * 60)) > /workspace/job/watchdog.deadline; \
if [ -x /start.sh ]; then exec /start.sh; else exec sleep infinity; fi"

create_body() {
  # create_body CLOUD GPU_ID
  jq -n \
    --arg name "${POD_NAME}" --arg image "${IMAGE}" --arg cloud "$1" --arg gpu "$2" \
    --arg cmd "${WATCHDOG}" --arg cuda "${MIN_CUDA}" \
    --argjson vol "${VOLUME_GB}" --argjson disk "${CONTAINER_GB}" \
    '{name: $name, image: $image, cloud: $cloud,
      gpu: {id: $gpu, count: 1, minCudaVersion: $cuda},
      disk: $disk, mounts: {persistent: {size: $vol, path: "/workspace"}},
      entrypoint: ["bash", "-c", $cmd]}'
}

# --------------------------------------------------------------- the job

q() { printf '%q' "$1"; }
REMOTE_DIR="/workspace/RunPod"
JOB_SCRIPT="$(
  echo '#!/usr/bin/env bash'
  echo "# Generated by runpod/pod_render.sh for ${POD_NAME}"
  echo "BRANCH=$(q "${BRANCH}")"
  echo "REPO_URL=$(q "${REPO_URL}")"
  echo "REMOTE_DIR=$(q "${REMOTE_DIR}")"
  echo "TRANSCRIPT_NAME=$(q "$(basename "${TRANSCRIPT}")")"
  echo "OUT_NAME=$(q "${OUT_NAME}")"
  echo "RUN_URI=$(q "${RUN_URI}")"
  printf 'SETUP_ARGS=('; for a in ${SETUP_ARGS[@]+"${SETUP_ARGS[@]}"}; do printf ' %q' "${a}"; done; echo ' )'
  printf 'RENDER_ARGS=('; for a in ${RENDER_ARGS[@]+"${RENDER_ARGS[@]}"}; do printf ' %q' "${a}"; done; echo ' )'
  cat <<'JOB'
set -uo pipefail
J=/workspace/job
exec > "${J}/run.log" 2>&1
touch "${J}/started"
set -a; . "${J}/aws.env"; set +a
AWS=/workspace/.awscli/bin/aws
step() { echo; echo "== $(date -u) $*"; }

upload() {
  local rc=0 f d
  step "upload to ${RUN_URI}"
  [ -x "${AWS}" ] || { echo "no aws cli, nothing uploaded"; return 1; }
  for f in "${REMOTE_DIR}/output/${OUT_NAME}".*; do
    [ -f "${f}" ] || continue
    "${AWS}" s3 cp --only-show-errors "${f}" "${RUN_URI}/$(basename "${f}")" || rc=1
    echo "uploaded $(basename "${f}") ($(du -h "${f}" | cut -f1))"
  done
  # The job folder make_video.sh created during this run: intermediates and log.txt.
  for d in $(find "${REMOTE_DIR}/work" -mindepth 1 -maxdepth 1 -type d -newer "${J}/started" ! -name inbox 2>/dev/null); do
    "${AWS}" s3 cp --only-show-errors --recursive "${d}" "${RUN_URI}/work/$(basename "${d}")/" || rc=1
    echo "uploaded work/$(basename "${d}") ($(du -sh "${d}" | cut -f1))"
  done
  [ -f "${J}/setup.log" ] && { "${AWS}" s3 cp --only-show-errors "${J}/setup.log" "${RUN_URI}/logs/setup.log" || rc=1; }
  echo "upload exit ${rc}"
  "${AWS}" s3 cp --only-show-errors "${J}/run.log" "${RUN_URI}/logs/pod-run.log" || rc=1
  return "${rc}"
}

finish() {
  local code="$1"
  if ! upload; then
    [ "${code}" -eq 0 ] && code=40
  fi
  rm -f "${J}/aws.env"
  echo "== $(date -u) job exit ${code}"
  echo "${code}" > "${J}/rc"
  exit "${code}"
}

echo "== $(date -u) start"
nvidia-smi || true
df -h /workspace || true

step "aws cli"
if [ ! -x "${AWS}" ]; then
  { python3 -m venv /workspace/.awscli && /workspace/.awscli/bin/pip install -q awscli; } || finish 12
fi
"${AWS}" --version
echo "job started $(date -u) on ${RUNPOD_POD_ID:-?}" | "${AWS}" s3 cp - "${RUN_URI}/logs/started.txt" \
  || { echo "cannot write to ${RUN_URI}"; finish 13; }

step "clone ${BRANCH}"
if [ ! -d "${REMOTE_DIR}/.git" ]; then
  git clone --branch "${BRANCH}" "${REPO_URL}" "${REMOTE_DIR}" || finish 10
fi
cd "${REMOTE_DIR}" || finish 11
git log -1 --oneline
mkdir -p work/inbox && cp "${J}/transcript.txt" "work/inbox/${TRANSCRIPT_NAME}"

step setup
SECONDS=0
bash runpod/setup.sh "${SETUP_ARGS[@]}" 2>&1 | tee "${J}/setup.log"
rc=${PIPESTATUS[0]}
echo "setup took ${SECONDS}s, exit ${rc}"
[ "${rc}" -eq 0 ] || finish 20

step render
SECONDS=0
./make_video.sh "work/inbox/${TRANSCRIPT_NAME}" "output/${OUT_NAME}.mp4" "${RENDER_ARGS[@]}"
rc=$?
echo "render took ${SECONDS}s, exit ${rc}"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv || true
[ "${rc}" -eq 0 ] || finish 30
[ -f "output/${OUT_NAME}.mp4" ] || { echo "make_video.sh exited 0 but wrote no ${OUT_NAME}.mp4"; finish 31; }
finish 0
JOB
)"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "GPU candidates, tried in order (cloud | gpu | \$/hr):"
  printf '  %s\n' "${CANDIDATES[@]}"
  echo
  IFS='|' read -r c g _ <<<"${CANDIDATES[0]}"
  echo "Pod request (POST ${API}/pods), first candidate:"
  create_body "${c}" "${g}"
  echo
  echo "Results would go to ${RUN_URI}/"
  echo
  echo "Job that runs detached on the pod:"
  echo "${JOB_SCRIPT}"
  exit 0
fi

command -v aws >/dev/null 2>&1 || die "the aws CLI is not installed (on a Mac: brew install awscli)"

# ----------------------------------------------------------- S3 credentials

S3_REGION="$(aws s3api get-bucket-location --bucket "${S3_BUCKET}" --query LocationConstraint --output text 2>&1)" \
  || die "cannot read bucket ${S3_BUCKET}: ${S3_REGION}"
[[ "${S3_REGION}" == "None" || -z "${S3_REGION}" ]] && S3_REGION="us-east-1"

TOKEN_SECONDS=$(( (MAX_MINUTES + 30) * 60 ))
(( TOKEN_SECONDS > 129600 )) && TOKEN_SECONDS=129600
S3_POLICY="$(jq -nc --arg arn "arn:aws:s3:::${S3_BUCKET}/${RUN_KEY}/*" \
  '{Version: "2012-10-17", Statement: [{Effect: "Allow",
    Action: ["s3:PutObject", "s3:AbortMultipartUpload", "s3:ListMultipartUploadParts"],
    Resource: $arn}]}')"
CREDS="$(aws sts get-federation-token --name "avatar-${STAMP}" --duration-seconds "${TOKEN_SECONDS}" \
  --policy "${S3_POLICY}" --output json 2>&1)" \
  || die "could not mint scoped S3 credentials (aws sts get-federation-token): ${CREDS}"
AWS_ENV_FILE="$(jq -r --arg r "${S3_REGION}" '.Credentials |
  "AWS_ACCESS_KEY_ID=\(.AccessKeyId)\nAWS_SECRET_ACCESS_KEY=\(.SecretAccessKey)\nAWS_SESSION_TOKEN=\(.SessionToken)\nAWS_DEFAULT_REGION=\($r)"' <<<"${CREDS}")"
unset CREDS

# --------------------------------------------------------- create and clean up

mkdir -p "${OUT_DIR}"
exec > >(tee -a "${OUT_DIR}/launcher.log") 2>&1
log "results will go to ${RUN_URI}/ (${S3_REGION}); launcher log: ${OUT_DIR}/launcher.log"

POD_ID=""
TRANSPORT=""
FINISHED=0
on_exit() {
  local rc=$?
  trap - EXIT INT TERM HUP
  if [[ -n "${POD_ID}" ]]; then
    if [[ -n "${TRANSPORT}" ]]; then
      rexec "tail -c 4000 /workspace/job/run.log; cat /workspace/job/watchdog.log" 2>/dev/null \
        > "${OUT_DIR}/pod-run-tail.log" || true
    fi
    if [[ "${KEEP}" -eq 1 && "${FINISHED}" -eq 1 ]]; then
      log "--keep: leaving pod ${POD_ID} up. Its watchdog deletes it at the ${MAX_MINUTES}-minute mark."
      log "delete now: ./runpod/pod_render.sh --cleanup"
    else
      log "terminating pod ${POD_ID}"
      terminate_pod "${POD_ID}" || rc=1
    fi
  fi
  log "launcher exit ${rc}"
  aws s3 cp --only-show-errors "${OUT_DIR}/launcher.log" "${RUN_URI}/logs/launcher.log" 2>/dev/null || true
  exit "${rc}"
}
trap on_exit EXIT
trap 'log "interrupted"; exit 130' INT
trap 'log "terminated"; exit 143' TERM
trap 'log "hangup"; exit 129' HUP

find_pod_by_name() {
  api GET "/pods?limit=500" || return 0
  jq -r --arg n "${POD_NAME}" '[.pods[]? | select(.name == $n and .status != "TERMINATED") | .id][0] // empty' <<<"${API_BODY}" 2>/dev/null || true
}

INFO=""
for cand in "${CANDIDATES[@]}"; do
  IFS='|' read -r c g price <<<"${cand}"
  for attempt in 1 2 3; do
    log "creating ${POD_NAME}: ${g}, ${c}, \$${price}/hr"
    if api POST "/pods" "$(create_body "${c}" "${g}")"; then
      if [[ "${API_STATUS}" == "202" ]]; then
        log "request was queued instead of placed; cancelling it"
        qid="$(jq -r '.id // empty' <<<"${API_BODY}")"
        [[ -n "${qid}" ]] && api DELETE "/queued-pods/${qid}" || true
        break
      fi
      POD_ID="$(jq -r '.id // empty' <<<"${API_BODY}")"
      INFO="${API_BODY}"
      [[ -n "${POD_ID}" ]] || { echo "${API_BODY}" >&2; die "create returned no pod id"; }
      break 2
    fi
    detail="$(api_detail)"
    case "${API_STATUS}" in
      400|403|404|409) log "  not placed (HTTP ${API_STATUS}): ${detail}"; break ;;
      402) die "RunPod says the balance is too low (HTTP 402): ${detail}" ;;
      422) die "RunPod rejected the pod request (HTTP 422): $(jq -c '.errors // .' <<<"${API_BODY}" | head -c 800)" ;;
      *)
        # 429, 5xx or a network error. A timeout can hide a pod that was
        # created anyway, so look for it by name before retrying.
        log "  HTTP ${API_STATUS} ${detail}; checking for a half-created pod"
        sleep 10
        POD_ID="$(find_pod_by_name)"
        [[ -n "${POD_ID}" ]] && break 2
        sleep $((attempt * 10))
        ;;
    esac
  done
done
[[ -n "${POD_ID}" ]] || die "no candidate GPU could be placed. If every attempt said the same thing, the request itself is wrong; otherwise retry later or raise --max-price."
log "pod ${POD_ID} created; it deletes itself after ${MAX_MINUTES} minutes no matter what"

# ------------------------------------------------------- talking to the pod

# rexec CMD: run a bash command on the pod and print its stdout. Uses the
# RunPod exec API, which needs no SSH key or public IP. Each call must finish
# within 25 seconds, and CMD must stay under 4 KB.
rexec() {
  local body out code i
  body="$(jq -nc --arg c "$1" '{command: ["bash", "-c", $c], timeoutSeconds: 25}')"
  for i in 1 2 3 4 5 6; do
    if api POST "/pods/${POD_ID}/exec" "${body}"; then
      out="$(jq -r '.stdout // ""' <<<"${API_BODY}")"
      code="$(jq -r 'if .timedOut then 124 else (.exitCode // 1) end' <<<"${API_BODY}")"
      printf '%s' "${out}"
      return "${code}"
    fi
    case "${API_STATUS}" in
      409|429|502|503|504|000) sleep $((i * 3)) ;;
      *) echo "exec failed: HTTP ${API_STATUS} $(api_detail)" >&2; return 1 ;;
    esac
  done
  echo "exec failed: HTTP ${API_STATUS} $(api_detail)" >&2
  return 1
}

# put_file LOCAL REMOTE [MODE]: copy a local file onto the pod in chunks.
put_file() {
  local src="$1" dst="$2" mode="${3:-644}" b64 chunk first=1
  b64="$(base64 < "${src}" | tr -d '\n')"
  while [[ -n "${b64}" ]]; do
    chunk="${b64:0:3000}"
    b64="${b64:3000}"
    if [[ "${first}" -eq 1 ]]; then
      rexec "umask 077; printf %s '${chunk}' > '${dst}.b64'" >/dev/null || return 1
      first=0
    else
      rexec "printf %s '${chunk}' >> '${dst}.b64'" >/dev/null || return 1
    fi
  done
  rexec "base64 -d '${dst}.b64' > '${dst}' && rm -f '${dst}.b64' && chmod ${mode} '${dst}'" >/dev/null
}

log "waiting for the container to start"
status=""
for i in $(seq 1 120); do
  if api GET "/pods/${POD_ID}"; then
    INFO="${API_BODY}"
    status="$(jq -r '.status // empty' <<<"${INFO}")"
  fi
  case "${status}" in
    RUNNING) break ;;
    EXITED|ERROR|TERMINATED) die "pod went to ${status} before it started" ;;
  esac
  [[ "${i}" -lt 120 ]] || die "pod was still ${status:-unknown} after 20 minutes"
  sleep 10
done
log "running on $(jq -r '.gpu.id // "?"' <<<"${INFO}") in $(jq -r '.dataCenterId // "?"' <<<"${INFO}"), \$$(jq -r '.cost // "?"' <<<"${INFO}")/hr"

for i in $(seq 1 60); do
  if rexec "true" 2>/dev/null; then TRANSPORT=exec; break; fi
  [[ "${i}" -lt 60 ]] || die "the pod never answered commands within 10 minutes"
  sleep 10
done
# shellcheck disable=SC2016  # expands on the pod
log "pod answers; watchdog deadline: $(rexec 'date -u -d @$(cat /workspace/job/watchdog.deadline) 2>/dev/null || echo MISSING')"
if ! rexec "pgrep -fx 'sleep $((MAX_MINUTES * 60))' >/dev/null"; then
  log "warning: could not confirm the pod watchdog is running; the local trap still deletes the pod"
fi
# shellcheck disable=SC2016
key_check="$(rexec 'curl -s -o /dev/null -m 20 -w %{http_code} -H "Authorization: Bearer ${RUNPOD_API_KEY}" '"${API}"'/pods/${RUNPOD_POD_ID}' || true)"
log "watchdog's pod key can read its own pod: HTTP ${key_check:-?}"

log "uploading $(basename "${TRANSCRIPT}"), the job script and scoped S3 credentials"
tmp="$(mktemp -d)"
printf '%s\n' "${JOB_SCRIPT}" > "${tmp}/job.sh"
( umask 077; printf '%s\n' "${AWS_ENV_FILE}" > "${tmp}/aws.env" )
put_file "${TRANSCRIPT}" /workspace/job/transcript.txt || die "could not copy the transcript"
put_file "${tmp}/job.sh" /workspace/job/job.sh 755 || die "could not copy the job script"
put_file "${tmp}/aws.env" /workspace/job/aws.env 600 || die "could not copy the S3 credentials"
rm -rf "${tmp}"
unset AWS_ENV_FILE

rexec "rm -f /workspace/job/rc; setsid nohup bash /workspace/job/job.sh >/dev/null 2>&1 < /dev/null & echo started" >/dev/null \
  || die "could not start the job"
log "job started; streaming its log"

# Stream the pod's log until the job writes its exit code. Hiccups are
# retried; the job itself keeps running on the pod.
offset=0
rc=""
misses=0
while :; do
  sleep 20
  size="$(rexec "stat -c %s /workspace/job/run.log 2>/dev/null || echo 0" 2>/dev/null || echo "")"
  if [[ "${size}" =~ ^[0-9]+$ ]]; then
    misses=0
    while [[ "${size}" -gt "${offset}" ]]; do
      n=$((size - offset)); (( n > 400000 )) && n=400000
      chunk="$(rexec "tail -c +$((offset + 1)) /workspace/job/run.log | head -c ${n}" 2>/dev/null)" || break
      printf '%s' "${chunk}"
      offset=$((offset + n))
    done
  else
    misses=$((misses + 1))
    [[ "${misses}" -lt 45 ]] || die "lost contact with the pod for 15 minutes"
  fi
  rc="$(rexec "cat /workspace/job/rc 2>/dev/null" 2>/dev/null || true)"
  rc="${rc//[^0-9]/}"
  [[ -n "${rc}" ]] && break
done
echo

case "${rc}" in
  0) log "setup, render and upload succeeded" ;;
  12) die "could not install the aws CLI on the pod (exit ${rc})" ;;
  13) die "the pod could not write to ${RUN_URI} (exit ${rc})" ;;
  10|11) die "clone failed on the pod (exit ${rc}); log: ${RUN_URI}/logs/pod-run.log" ;;
  20) die "setup.sh failed (exit ${rc}); log: ${RUN_URI}/logs/setup.log" ;;
  30|31) die "make_video.sh failed (exit ${rc}); logs: ${RUN_URI}/logs/ and ${RUN_URI}/work/" ;;
  40) die "render succeeded but some uploads failed (exit ${rc}); see the log above" ;;
  *) die "job ended with exit ${rc}; log: ${RUN_URI}/logs/pod-run.log" ;;
esac
FINISHED=1

log "artifacts in ${RUN_URI}/:"
aws s3 ls --recursive "${RUN_URI}/" | awk '{printf "  %10s  %s\n", $3, $4}'
url="$(aws s3 presign "${RUN_URI}/${OUT_NAME}.mp4" --expires-in 604800 --region "${S3_REGION}" 2>/dev/null || true)"
[[ -n "${url}" ]] && log "7-day link to the video: ${url}"
if [[ "${DOWNLOAD}" -eq 1 ]]; then
  aws s3 cp --only-show-errors --recursive --exclude '*' --include "${OUT_NAME}.*" "${RUN_URI}/" "${OUT_DIR}/" \
    && log "downloaded to ${OUT_DIR}"
fi
echo "OUTPUT=${RUN_URI}/${OUT_NAME}.mp4"
