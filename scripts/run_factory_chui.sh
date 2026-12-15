#!/usr/bin/env bash
#
# Run one shard of a batch run as a Slurm job array.
#
# The course's lesson 3.1 splits a batch over ten Jobs that run at the same
# time, and lesson 3.2 asks a run to survive being killed half way. A
# shared cluster has the same two shapes: a job array runs the shards in
# parallel, and a shard that is killed is submitted again and picks up
# where it stopped.
#
# One array element is one shard. Each element owns its own progress log,
# so two shards never write to the same file, and the summary can tell
# which job did what.
#
# Usage:
#   sbatch --array=0-4 scripts/run_factory_chui.sh
#   sbatch --export=ALL,RUN_ID=factory-1 --array=0-4 scripts/run_factory_chui.sh
#
# Environment variables:
#   RUN_ID             the name of the run directory (default factory-<date>)
#   BUDGET_USD         the run stops when it has spent this much
#   TIMEOUT_S          the run stops when it has taken this long
#   MIN_ACCEPTANCE     the run stops when the judge accepts less than this
#   PRICE_PER_HOUR     the price of the GPU per hour, for the spending limit
#   VIDEO_SAMPLE       the record ids that are animated, comma separated
#
# The plan of the run has to exist before the array is submitted, because
# every element reads the shard of records it is responsible for from it:
#
#   python -m mediagen factory plan --run-id factory-1 \
#     --run-dir "${SCRATCH_ROOT}/factory/factory-1" --shards 5
#
# The plan is written by a command that runs on the login node, because the
# compute nodes of this cluster have no route out to the internet and the
# plan needs the measurements of the earlier run, which are read from a
# file in the repository.
#
# A shard that was killed is submitted again with the same RUN_ID. The
# attempt number is read from the progress log of the shard, so the second
# run of a shard knows that it is the second run, and the records that were
# finished before the kill are not made again.
#SBATCH --job-name=factory
#SBATCH --partition=gpulong
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/lustre/users/%u/mediafactory/logs/factory_%j.out
#SBATCH --error=/scratch/lustre/users/%u/mediafactory/logs/factory_%j.err
#SBATCH --open-mode=append

set -uo pipefail

log()  { printf '%s [factory] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"; }
fail() { printf '%s [factory] ERROR: %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" >&2; }

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"

if [ -z "${MEDIAGEN_SCRATCH_ROOT:-}" ]; then
  if [ -d "${HOME}/scratch" ]; then
    MEDIAGEN_SCRATCH_ROOT="${HOME}/scratch/mediafactory"
  else
    MEDIAGEN_SCRATCH_ROOT="/scratch/lustre/users/${USER}/mediafactory"
  fi
fi
SCRATCH_ROOT="${MEDIAGEN_SCRATCH_ROOT}"
CONDA_ENV_PATH="${MEDIAGEN_CONDA_ENV_PATH:-${SCRATCH_ROOT}/conda_local/envs/mediagen}"
ENV_FILE="${MEDIAGEN_ENV_FILE:-${SCRATCH_ROOT}/chui_env.sh}"

RUN_ID="${RUN_ID:-factory-$(date -u '+%Y%m%d')}"
BUDGET_USD="${BUDGET_USD:-0}"
TIMEOUT_S="${TIMEOUT_S:-0}"
MIN_ACCEPTANCE="${MIN_ACCEPTANCE:-0}"
PRICE_PER_HOUR="${PRICE_PER_HOUR:-0.65}"
VIDEO_SAMPLE="${VIDEO_SAMPLE:-}"
PROFILE="${PROFILE:-l40s}"
RESUBMIT_ATTEMPTS="${RESUBMIT_ATTEMPTS:-3}"
RESUBMIT_ATTEMPT="${RESUBMIT_ATTEMPT:-1}"

RUN_DIR="${SCRATCH_ROOT}/factory/${RUN_ID}"
BROKEN_NODES_FILE="${SCRATCH_ROOT}/broken_nodes"

# Which shard this element is.
#
# An array element that is run by hand has no task id, and it is then the
# first shard, which is the one a reader wants to see first.
SHARD="${SLURM_ARRAY_TASK_ID:-0}"

if [ -f "${ENV_FILE}" ]; then
  # shellcheck disable=SC1090
  . "${ENV_FILE}"
fi

is_repo_dir() {
  [ -f "$1/data/origins.csv" ] || [ -f "$1/scripts/run_pipeline_chui.sh" ]
}

find_repo_dir() {
  local candidate
  for candidate in \
    "${MEDIAGEN_REPO_DIR:-}" \
    "${SLURM_SUBMIT_DIR:-}" \
    "${PWD}" \
    "$(dirname "${SCRIPT_PATH}")"; do
    if [ -n "${candidate}" ] && is_repo_dir "${candidate}"; then
      (cd "${candidate}" && pwd)
      return 0
    fi
  done
  return 1
}

REPO_DIR="$(find_repo_dir || true)"
if [ -z "${REPO_DIR}" ]; then
  fail "the repository could not be found"
  fail "Slurm runs this script from its own spool directory, so it cannot find the"
  fail "checkout by looking at itself. Submit the array from the repository:"
  fail "  cd ~/personalized-media-factory-workspace"
  fail "  sbatch --array=0-4 scripts/run_factory_chui.sh"
  exit 1
fi

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export SCRATCH_ROOT
export PYTHONPATH="${REPO_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"

cd "${REPO_DIR}" || { fail "cannot enter ${REPO_DIR}"; exit 1; }

# The clock of the job, and the startup it measures.
#
# The startup of the machine is paid once per job and not once per record,
# and it is the largest single cost of a small run. The job cannot see it
# from the inside, so it is measured here: from the moment the job starts
# to the moment the pipeline is ready to work.
JOB_STARTED="$(date +%s)"

# --------------------------------------------------------------------------
# Environment
# --------------------------------------------------------------------------

log "run id: ${RUN_ID}"
log "shard: ${SHARD}"
log "profile: ${PROFILE}"
log "repository: ${REPO_DIR}"
log "run directory: ${RUN_DIR}"

if [ -d "${CONDA_ENV_PATH}/bin" ]; then
  export PATH="${CONDA_ENV_PATH}/bin:${PATH}"
  export CONDA_PREFIX="${CONDA_ENV_PATH}"
  log "environment: ${CONDA_ENV_PATH}"
else
  fail "no conda environment at ${CONDA_ENV_PATH}; run ./scripts/setup_chui.sh first"
  exit 1
fi

mkdir -p "${RUN_DIR}" "${SCRATCH_ROOT}/logs"

SHARD_CSV="${RUN_DIR}/shard-${SHARD}.csv"
EVENTS="${RUN_DIR}/shard-${SHARD}.events.jsonl"

if [ ! -f "${SHARD_CSV}" ]; then
  fail "the shard of records is missing: ${SHARD_CSV}"
  fail "The plan of the run has to be written before the array is submitted:"
  fail "  python -m mediagen factory plan --run-id ${RUN_ID} \\"
  fail "    --run-dir \"${RUN_DIR}\" --shards 5"
  exit 1
fi

# Which attempt this is.
#
# The progress log of the shard says how far the last attempt got. A shard
# that was killed has events with an attempt number, and the next run of
# that shard is the next attempt, which is what makes the resume proof
# checkable: the records that were finished before the kill carry the
# attempt number they were finished in.
ATTEMPT="$(python - "${EVENTS}" <<'PY' 2>/dev/null || echo 1
import sys
from mediagen.factory.events import EventLog

path = sys.argv[1]
print(EventLog(path).next_attempt())
PY
)"
[ -n "${ATTEMPT}" ] || ATTEMPT=1

log "attempt: ${ATTEMPT}"

# The records that are animated.
#
# The plan knows the sample, because it picked it with the fixed seed, so
# the sample is read from the plan unless the environment names one.
if [ -z "${VIDEO_SAMPLE}" ] && [ -f "${RUN_DIR}/plan.json" ]; then
  VIDEO_SAMPLE="$(python -c "
import json, sys
plan = json.load(open(sys.argv[1]))
print(','.join(plan.get('video_sample') or []))
" "${RUN_DIR}/plan.json" 2>/dev/null || echo "")"
fi
[ -n "${VIDEO_SAMPLE}" ] && log "video sample: ${VIDEO_SAMPLE}"

# --------------------------------------------------------------------------
# The GPU check
# --------------------------------------------------------------------------
#
# A node whose driver reports no usable card cannot do any of this, and a
# shared cluster keeps its broken nodes in the pool. The node is written
# down and the job is submitted again without it.
resubmit_elsewhere() {
  local node="${SLURM_JOB_NODELIST}"
  local attempt="${RESUBMIT_ATTEMPT}"
  local max_attempts="${RESUBMIT_ATTEMPTS}"
  local excludes=""

  [ -n "${node}" ] || return 1
  [ "${attempt}" -lt "${max_attempts}" ] || return 1
  command -v sbatch >/dev/null 2>&1 || return 1

  touch "${BROKEN_NODES_FILE}" 2>/dev/null || return 1
  if ! grep -qxF "${node}" "${BROKEN_NODES_FILE}" 2>/dev/null; then
    printf '%s\n' "${node}" >> "${BROKEN_NODES_FILE}" 2>/dev/null || return 1
  fi

  excludes="$(tr '\n' ',' < "${BROKEN_NODES_FILE}" 2>/dev/null | tr ' ' ',' | sed 's/,*$//')"
  [ -n "${excludes}" ] || return 1

  log "this node cannot run the job, so it is submitted again without it"
  log "excluded nodes: ${excludes}"
  sbatch --export=ALL,RESUBMIT_ATTEMPT=$(( attempt + 1 )) --exclude="${excludes}" \
         --array="${SLURM_ARRAY_TASK_ID:-0}-${SLURM_ARRAY_TASK_ID:-0}" \
         "${REPO_DIR}/scripts/run_factory_chui.sh" || return 1
  return 0
}

if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_LIST="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | tr '\n' ' ')"
  log "GPU: ${GPU_LIST}"
  case "${GPU_LIST}" in
    *"No devices"*|*"NVML"*|*"Failed to initialize"*|*"couldn't communicate"*)
      fail "the driver on this node reports no usable GPU: ${GPU_LIST}"
      fail "node: ${SLURM_JOB_NODELIST}"
      if resubmit_elsewhere; then
        exit 0
      fi
      fail "Submit it again and let it land on another node, or name the node to skip:"
      fail "  sbatch --exclude=${SLURM_JOB_NODELIST} --array=0-4 scripts/run_factory_chui.sh"
      exit 1
      ;;
  esac
else
  log "WARNING: nvidia-smi is not available on this node"
  log "WARNING: the driver may still be reachable through the library, so the job"
  log "WARNING: continues and the model load is the judge."
fi

# The weights are checked before the job starts, because a job that discovers
# they are missing discovers it four minutes into the illustration stage,
# after the retry storm that a missing cache causes.
#
# The check touches no network: a compute node cannot ask the Hub anything,
# and the answer it can give is the one that matters, which is whether the
# cache on scratch holds the checkpoints the stages are about to load.
check_model_cache() {
  local status=0
  python "${REPO_DIR}/scripts/fetch_weights.py" --check-only || status=$?
  if [ "${status}" -eq 4 ]; then
    fail "the model weights are not in ${HUGGINGFACE_HUB_CACHE:-the Hugging Face cache}"
    fail "the compute nodes of this cluster have no route out to the internet, so"
    fail "the weights have to be fetched on the login node before the job is"
    fail "submitted:"
    fail "  cd ${REPO_DIR}"
    fail "  source ${ENV_FILE}"
    fail "  python scripts/fetch_weights.py"
    exit 1
  fi
  if [ "${status}" -ne 0 ]; then
    log "WARNING: the model cache check could not be answered (exit status ${status}),"
    log "WARNING: so the cache was not confirmed. The stages load the weights from"
    log "WARNING: the cache and name the file that is missing if they are not there."
  fi
  return 0
}

check_model_cache

# --------------------------------------------------------------------------
# The work
# --------------------------------------------------------------------------

STARTUP_S=$(( $(date +%s) - JOB_STARTED ))
log "startup: ${STARTUP_S} s"

ARGS=(
  --records "${SHARD_CSV}"
  --out "${RUN_DIR}/shard-${SHARD}"
  --run-id "${RUN_ID}"
  --profile "${PROFILE}"
  --shard "${SHARD}"
  --attempt "${ATTEMPT}"
  --events "${EVENTS}"
  --budget-usd "${BUDGET_USD}"
  --timeout-s "${TIMEOUT_S}"
  --price-per-hour "${PRICE_PER_HOUR}"
  --min-acceptance-rate "${MIN_ACCEPTANCE}"
  --verdicts "${RUN_DIR}/verdicts.jsonl"
  --startup-s "${STARTUP_S}"
  --resume
)

if [ -n "${VIDEO_SAMPLE}" ]; then
  ARGS+=(--video-sample "${VIDEO_SAMPLE}")
fi

log "worker: python -m mediagen.worker ${ARGS[*]}"
python -m mediagen.worker "${ARGS[@]}"
STATUS=$?

if [ "${STATUS}" -eq 0 ]; then
  log "shard ${SHARD} finished"
else
  fail "shard ${SHARD} finished with status ${STATUS}"
  fail "the records it finished are in ${EVENTS}, and the next attempt of this"
  fail "shard skips them:"
  fail "  sbatch --export=ALL,RUN_ID=${RUN_ID} --array=${SHARD}-${SHARD} \\"
  fail "    scripts/run_factory_chui.sh"
fi
exit "${STATUS}"
