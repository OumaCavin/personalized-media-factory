#!/usr/bin/env bash
#
# Run the Living Origin Cards pipeline as a batch job on the KENET CHUI cluster.
#
# One Slurm job, one node, one L40S, one model load per model, ten animations.
# The job writes a metrics.json in the same schema as the Nebius Job, so
# scripts/analyze.sh reads it without any change.
#
# Usage:
#   sbatch scripts/run_pipeline_chui.sh
#   N=2 sbatch scripts/run_pipeline_chui.sh
#   sbatch --partition=gpulong scripts/run_pipeline_chui.sh
#   STAGES="illustration" sbatch scripts/run_pipeline_chui.sh
#
# Environment variables:
#   N             how many records to process (default 10)
#   RUN_ID        the name of the run directory (default chui-<date>)
#   STAGES        comma separated subset of illustration, first_frame, clip
#   FORCE         set to 1 to redo the stages whose output is already there
#   CPU_OFFLOAD   set to 1 to keep the model on the CPU and move it part by part
#
# The GPU partitions of this cluster differ in the wall clock they allow, so
# the partition is compared against the limit it allows before the job starts.
# A job that asks for more time than its partition allows is either refused or
# clamped, and a job that is killed at the limit leaves an incomplete run
# behind.
#
# The output paths below are absolute, so the job can be submitted from any
# directory. The directory has to exist before the job starts, because Slurm
# opens the log file before it runs the script; setup_chui.sh creates it.
#SBATCH --job-name=mediagen
#SBATCH --partition=gpulong
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/lustre/users/%u/mediafactory/logs/pipeline_%j.out
#SBATCH --error=/scratch/lustre/users/%u/mediafactory/logs/pipeline_%j.err
#SBATCH --open-mode=append
#SBATCH --mail-type=END,FAIL,TIME_LIMIT
#SBATCH --mail-user=cavin.otieno@students.uonbi.ac.ke

set -uo pipefail

log()  { printf '%s [pipeline] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"; }
fail() { printf '%s [pipeline] ERROR: %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" >&2; }

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"

# The scratch filesystem. The environment file written by setup_chui.sh sets
# this, and it is the fallback for a job that is run by hand. The cluster
# banner asks for the calculations to run from /scratch/lustre/users/$USER,
# which is also linked as "scratch" in the home directory, so the two
# spellings are the same place.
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

N="${N:-10}"
RUN_ID="${RUN_ID:-chui-$(date -u '+%Y%m%d')}"
STAGES="${STAGES:-illustration,first_frame,clip}"
FORCE="${FORCE:-0}"
CPU_OFFLOAD="${CPU_OFFLOAD:-0}"

# How many times a job that landed on a node without a usable card may
# submit itself again. The count is carried in the environment of the new
# job, so it is the number of times that one chain has tried, not the
# number of times any job has tried.
RESUBMIT_ATTEMPTS="${RESUBMIT_ATTEMPTS:-3}"
RESUBMIT_ATTEMPT="${RESUBMIT_ATTEMPT:-1}"

OUT_DIR="${SCRATCH_ROOT}/runs/${RUN_ID}"
METRICS="${OUT_DIR}/metrics.json"

if [ -f "${ENV_FILE}" ]; then
  # shellcheck disable=SC1090
  . "${ENV_FILE}"
fi

# Where the repository is.
#
# Slurm copies the batch script into its own spool directory before it runs
# it, so the path of this file is not the path of the checkout, and a script
# that looks for the checkout by its own path finds the spool directory
# instead. That is not a corner case: it is what every sbatch submission
# does, and a job that was submitted from the checkout cannot find the
# checkout by looking at itself.
#
# Two other places know the answer. Slurm records the directory the job was
# submitted from, and the setup script writes the path of the checkout into
# the environment file, which is read just above. A candidate is only
# accepted when it holds the files the pipeline reads, so a directory that
# merely has the right name is not mistaken for the repository.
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
  fail "checkout by looking at itself. Submit the job from the repository, which is"
  fail "where it was submitted from, or name the checkout explicitly:"
  fail "  cd ~/personalized-media-factory-workspace"
  fail "  sbatch scripts/run_pipeline_chui.sh"
  exit 1
fi

# The job runs offline.
#
# The compute nodes of this cluster have no route out to the internet, so a
# load that reaches for the Hub retries five times for each of the
# configuration files it looks for, which takes about four minutes, and then
# fails with a message that names neither the node that failed nor the one
# that would have worked. Offline mode makes the load read the cache and
# nothing else, so a missing checkpoint is reported in a second and the cache
# check in the preflight has already named it.
#
# The setting is left overridable so that the script can also be run by hand
# on the login node, where the download is possible.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export SCRATCH_ROOT
export PYTHONPATH="${REPO_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"

cd "${REPO_DIR}" || { fail "cannot enter ${REPO_DIR}"; exit 1; }

FAILED_STAGES=""
COMPLETED_STAGES=""

# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

stage_requested() {
  case ",${STAGES}," in
    *",$1,"*) return 0 ;;
    *) return 1 ;;
  esac
}

mark_done() { COMPLETED_STAGES="${COMPLETED_STAGES} $1"; }
mark_failed() { FAILED_STAGES="${FAILED_STAGES} $1"; }

# Run a stage and keep everything it printed.
#
# The stage functions write their progress to stdout and their failures to
# stderr, and Slurm sends those to two different files. A summary log that
# is pasted on its own then says that a stage failed without saying why, and
# the reason has to be fetched from a second file before the failure can be
# acted on.
#
# The output of the stage is therefore teed into the summary log and into a
# file of its own, and the tail of that file is echoed when the stage fails.
# One pasted file then answers both questions: what happened, and why.
#
# The status of the stage is read from PIPESTATUS rather than from the
# pipeline, because tee succeeds even when the stage does not.
run_stage() {
  local stage="$1"
  # The job id is in the name, because a job that is submitted again writes
  # over the log of the job before it. The run that did the work is then
  # gone from the logs, and the log of the run that found the work already
  # done is what is left. That happened here: the stage logs of the run
  # that produced the assets were replaced by the logs of the run that
  # found them on disk.
  local stage_log="${SCRATCH_ROOT}/logs/stage_${stage}_${SLURM_JOB_ID:-norun}.log"
  local status=0

  mkdir -p "${SCRATCH_ROOT}/logs"
  : > "${stage_log}"
  log "stage ${stage}: running, its output is kept in ${stage_log}"
  "stage_${stage}" 2>&1 | tee -a "${stage_log}"
  status="${PIPESTATUS[0]}"
  if [ "${status}" -ne 0 ]; then
    fail "stage ${stage} exited with status ${status}"
    fail "the last lines of ${stage_log}:"
    tail -n 25 "${stage_log}" 2>/dev/null | while IFS= read -r line; do
      fail "  ${line}"
    done
  fi
  return "${status}"
}

# The free space of each filesystem. The job writes the weights cache, the
# assets and the metrics, so it is worth knowing up front how much room there
# is on each side.
report_space() {
  df -h "${HOME}" 2>/dev/null | tail -n 1 | \
    awk '{printf "    %-8s %-26s %8s used of %8s, %8s free (%s)\n", "home", $1, $3, $2, $4, $5}'
  df -h "${SCRATCH_ROOT}" 2>/dev/null | tail -n 1 | \
    awk '{printf "    %-8s %-26s %8s used of %8s, %8s free (%s)\n", "scratch", $1, $3, $2, $4, $5}'
}

# A Slurm wall clock is written D-HH:MM:SS when it is a day or more and
# HH:MM:SS when it is not, and MM:SS when it is under an hour. It is turned
# into minutes so that the limit the job was given and the limit its
# partition allows can be compared with each other.
time_to_minutes() {
  printf '%s\n' "$1" | awk '{
    clock = $0
    days = 0
    if (index(clock, "-") > 0) {
      split(clock, parts, "-")
      days = parts[1]
      clock = parts[2]
    }
    count = split(clock, parts, ":")
    if (count == 3) { h = parts[1]; m = parts[2]; s = parts[3] }
    else if (count == 2) { h = 0; m = parts[1]; s = parts[2] }
    else { h = 0; m = 0; s = parts[1] }
    printf "%d\n", days * 1440 + h * 60 + m + int((s + 59) / 60)
  }'
}

# The environment's bin directory goes on PATH, once.
#
# A conda environment is activated by putting its bin directory at the front
# of PATH. That is all `conda activate` does, and it is the part that a
# script needs, so the script does it directly. `conda activate` itself
# needs the conda shell function, which a non-interactive shell does not
# have.
put_environment_on_path() {
  case ":${PATH}:" in
    *":${CONDA_ENV_PATH}/bin:"*) ;;
    *) export PATH="${CONDA_ENV_PATH}/bin:${PATH}" ;;
  esac
  export CONDA_PREFIX="${CONDA_ENV_PATH}"
}

# The weights are checked before the first stage, because a job that discovers
# the weights are missing discovers it four minutes into the illustration
# stage, after the retry storm that a missing cache causes.
#
# The check touches no network: a compute node cannot ask the Hub anything,
# and the answer it can give is the one that matters, which is whether the
# cache on scratch holds the checkpoints the stages are about to load. The
# check used to ask the Hub first, which on a compute node has no route out
# to the internet, so it failed with "offline mode is enabled" on a job whose
# weights were sitting in the cache all along.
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
    fail "The transfer resumes, and the job finds the weights once they are there."
    return 1
  fi
  if [ "${status}" -ne 0 ]; then
    # A check that cannot be answered is not a reason to end a run. The
    # stages load the weights from the cache and report a missing file by
    # name if they are not there, which is a better answer than a job that
    # died before it started.
    log "WARNING: the model cache check could not be answered (exit status ${status}),"
    log "WARNING: so the cache was not confirmed. The stages load the weights from"
    log "WARNING: ${HUGGINGFACE_HUB_CACHE:-the Hugging Face cache} and name the file"
    log "WARNING: that is missing if they are not there."
    return 0
  fi
  return 0
}

# The environment is checked before any stage runs. An environment that was
# left half installed by a failed setup is the failure mode that costs the
# most: the job starts, allocates a GPU, and only then discovers that torch
# is not there. The check takes a second and saves the whole allocation.
preflight() {
  local problems=0

  if ! python -c "import torch" >/dev/null 2>&1; then
    fail "torch is not installed in ${CONDA_ENV_PATH}"
    problems=1
  else
    log "torch $(python -c 'import torch; print(torch.__version__)')"
  fi

  if ! python -c "import diffusers, transformers" >/dev/null 2>&1; then
    fail "diffusers or transformers is not installed in ${CONDA_ENV_PATH}"
    problems=1
  else
    log "diffusers $(python -c 'import diffusers; print(diffusers.__version__)')"
    log "transformers $(python -c 'import transformers; print(transformers.__version__)')"
  fi

  if ! python -c "import mediagen" >/dev/null 2>&1; then
    fail "the project package is not importable; check PYTHONPATH"
    problems=1
  fi

  if [ "${problems}" -ne 0 ]; then
    fail "the environment is not ready. Run ./scripts/setup_chui.sh, then submit the job again."
    exit 1
  fi

  # The weights are checked once the environment is known to be sound,
  # because a check that runs against a broken interpreter says nothing.
  check_model_cache || exit 1
}

# --------------------------------------------------------------------------
# Stage functions
# --------------------------------------------------------------------------

# The stages are three runs of the same worker, one per step, because the
# worker writes the timings of a step to its own file. A stage that is run
# again after a failure reuses the timings of the steps that already
# finished, so a resubmitted job does not redo work that is on disk.
#
# The worker merges its steps into the metrics file that is already there, so
# after the last stage the metrics file describes the whole run.
run_worker() {
  local step="$1"
  shift
  local resume=()
  if [ "${FORCE}" != "1" ]; then
    resume=(--resume)
  fi
  local startup=()
  if [ -n "${STARTUP_S}" ]; then
    startup=(--startup-s "${STARTUP_S}")
  fi
  python -m mediagen.worker \
    --records "${REPO_DIR}/data/origins.csv" \
    --out "${OUT_DIR}" \
    --n "${N}" \
    --profile l40s \
    --step "${step}" \
    --run-id "${RUN_ID}" \
    ${resume[@]+"${resume[@]}"} ${startup[@]+"${startup[@]}"} "$@"
}

stage_illustration() {
  log "illustration: drawing one illustration per origin with Sana"
  run_worker illustration
}

stage_first_frame() {
  log "first_frame: cropping every illustration to the clip shape"
  run_worker first_frame
}

stage_clip() {
  log "clip: animating every first frame with Wan2.2-TI2V-5B"
  local offload=()
  if [ "${CPU_OFFLOAD}" = "1" ]; then
    offload=(--cpu-offload)
  fi
  run_worker clip ${offload[@]+"${offload[@]}"}
}

# --------------------------------------------------------------------------
# Environment
# --------------------------------------------------------------------------

log "job ${SLURM_JOB_ID:-none} on node ${SLURM_NODELIST:-none}, partition ${SLURM_JOB_PARTITION:-none}"
log "stages requested: ${STAGES}"
log "repository: ${REPO_DIR}"
log "scratch root: ${SCRATCH_ROOT}"
log "run directory: ${OUT_DIR}"

# The wall clock the partition allows and the wall clock the job was given
# are worth comparing explicitly. A request that is larger than the
# partition allows is either refused or clamped, and a job that is killed at
# the limit leaves an incomplete run that has to be resubmitted.
#
# The limit the job was given is read from scontrol, because that is the
# limit Slurm will enforce. The limit this script asked for is read from its
# own directive, and it is the one the partition is compared against.
REQUESTED_TIME="$(sed -n 's/^#SBATCH --time=\(.*\)$/\1/p' "${SCRIPT_PATH}" | head -n 1)"
GIVEN_TIME="${REQUESTED_TIME}"
if command -v scontrol >/dev/null 2>&1 && [ -n "${SLURM_JOB_ID:-}" ]; then
  REPORTED_TIME="$(scontrol show job "${SLURM_JOB_ID}" 2>/dev/null \
    | sed -n 's/.*TimeLimit=\([^ ]*\).*/\1/p')"
  if [ -n "${REPORTED_TIME}" ]; then
    GIVEN_TIME="${REPORTED_TIME}"
  fi
fi
if [ -n "${SLURM_JOB_PARTITION:-}" ] && command -v scontrol >/dev/null 2>&1; then
  MAXTIME="$(scontrol show partition "${SLURM_JOB_PARTITION}" 2>/dev/null \
    | sed -n 's/.*MaxTime=\([^ ]*\).*/\1/p')"
  if [ -n "${MAXTIME}" ]; then
    log "partition ${SLURM_JOB_PARTITION} allows ${MAXTIME}; this job was given ${GIVEN_TIME:-unknown}"
    if [ -n "${REQUESTED_TIME}" ]; then
      ALLOWED_MINUTES="$(time_to_minutes "${MAXTIME}")"
      REQUESTED_MINUTES="$(time_to_minutes "${REQUESTED_TIME}")"
      # A partition with no limit of its own is written UNLIMITED, and that
      # is not a number of minutes. Nothing is clamped there, so there is
      # nothing to compare.
      if [ "${ALLOWED_MINUTES}" -gt 0 ] && [ "${REQUESTED_MINUTES}" -gt "${ALLOWED_MINUTES}" ]; then
        log "WARNING: the job asked for ${REQUESTED_TIME} while the partition allows ${MAXTIME}."
        log "WARNING: Slurm refuses such a request or clamps it, and a job that is killed at the"
        log "WARNING: limit leaves an incomplete run behind, so lower --time or ask for a longer"
        log "WARNING: partition."
      fi
    fi
  fi
fi

if [ -f "${ENV_FILE}" ]; then
  log "sourced ${ENV_FILE}"
else
  log "WARNING: ${ENV_FILE} not found, run ./scripts/setup_chui.sh first"
fi

# The environment is put on PATH rather than activated with `conda activate`.
#
# A Slurm job runs a non-interactive shell, and the conda shell function is
# not loaded there. `conda activate` in that shell fails with "conda: command
# not found", and the job then dies with "python: command not found" as
# well, because the environment's bin directory was never on PATH and the
# preflight finds no torch. Putting the bin directory on PATH is the part
# of the activation that matters, and it works in every shell.
if [ -d "${CONDA_ENV_PATH}/bin" ]; then
  put_environment_on_path
  log "environment: ${CONDA_ENV_PATH}"
else
  fail "no conda environment at ${CONDA_ENV_PATH}; run ./scripts/setup_chui.sh first"
  exit 1
fi

log "python: $(command -v python 2>/dev/null) $(python --version 2>&1)"

# The GPU check.
#
# nvidia-smi is the authoritative answer to whether there is a GPU here, and
# it is asked before anything expensive happens. A node that reports no
# devices is a node whose driver or whose card is not healthy, and no stage
# of this pipeline can do anything on it. The run ends here, with the name
# of the node and the command that skips it, rather than ninety seconds
# later inside the first stage, where the same information arrives as a
# CUDA error from PyTorch that names neither the node nor the reason.
#
# A node where nvidia-smi is not on PATH at all is a different matter. The
# driver may still be reachable through the library, so the run continues
# and the stages are the judge.
# The nodes whose driver could not see a card, one per line. A node that
# fails this check is written here, and every later submission leaves it
# out.
BROKEN_NODES_FILE="${SCRATCH_ROOT}/broken_nodes"

# Submit this job again, without the nodes that have already failed.
#
# A shared cluster keeps its broken nodes in the pool, so a job that lands
# on one dies and the next submission lands on the same one again. Having
# to exclude it by hand on every attempt is a trap, and the evidence that
# says which node it was is in the log of a job that has already ended.
#
# The attempt is capped, so a cluster where nothing works stops after a
# few tries rather than looping, and the count is carried in the
# environment of the new job rather than in a file, so two jobs cannot
# extend each other's reach.
resubmit_elsewhere() {
  local node="${SLURM_JOB_NODELIST:-}"
  local attempt="${RESUBMIT_ATTEMPT:-1}"
  local max_attempts="${RESUBMIT_ATTEMPTS:-3}"
  local excludes=""
  local output=""

  [ -n "${node}" ] || return 1
  # The chain may try MAX_ATTEMPTS times in all, so it may go on only
  # while the next attempt is still one of them.
  [ "$(( attempt + 1 ))" -le "${max_attempts}" ] || return 1
  command -v sbatch >/dev/null 2>&1 || return 1
  command -v python >/dev/null 2>&1 || return 1

  touch "${BROKEN_NODES_FILE}" 2>/dev/null || return 1
  if ! grep -qxF "${node}" "${BROKEN_NODES_FILE}" 2>/dev/null; then
    printf '%s\n' "${node}" >> "${BROKEN_NODES_FILE}" 2>/dev/null || return 1
  fi

  excludes="$(tr '\n' ',' < "${BROKEN_NODES_FILE}" 2>/dev/null \
    | tr ' ' ',' | sed 's/,*$//')"
  [ -n "${excludes}" ] || return 1

  log "this node cannot run the job, so it is submitted again without it"
  log "excluded nodes: ${excludes}"
  output="$(RESUBMIT_ATTEMPT=$(( attempt + 1 )) \
    sbatch --export=ALL,RESUBMIT_ATTEMPT=$(( attempt + 1 )) \
           --exclude="${excludes}" \
           "${REPO_DIR}/scripts/run_pipeline_chui.sh" 2>&1)" || {
    fail "the job could not be submitted again: ${output}"
    return 1
  }
  log "${output}"
  return 0
}

if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_LIST="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | tr '\n' ' ')"
  log "GPU: ${GPU_LIST}"
  case "${GPU_LIST}" in
    *"No devices"*|*"NVML"*|*"Failed to initialize"*|*"couldn't communicate"*)
      fail "the driver on this node reports no usable GPU: ${GPU_LIST}"
      fail "node: ${SLURM_JOB_NODELIST:-unknown}"
      # What the allocation said, what the environment said, and what the
      # node actually exposed. A card that Slurm counted but the container
      # cannot see, and a card that the driver cannot open, look the same
      # from the outside, and these three lines tell them apart.
      fail "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"
      fail "Slurm allocation: ${SLURM_JOB_GRES:-none}"
      fail "device nodes: $(ls /dev/nvidia* 2>/dev/null | tr '\n' ' ')"
      fail "The card or the driver of that node is not healthy, and every stage"
      fail "needs a working GPU, so there is nothing this job can do here."
      if resubmit_elsewhere; then
        exit 0
      fi
      fail "Submit it again and let it land on another node, or name the node"
      fail "to skip:"
      fail "  sbatch --exclude=${SLURM_JOB_NODELIST:-<node>} scripts/run_pipeline_chui.sh"
      exit 1
      ;;
  esac
else
  log "WARNING: nvidia-smi is not available on this node"
  log "WARNING: the driver may still be reachable through the library, so the"
  log "WARNING: run continues and the stages are the judge."
fi

# The resources of the partition this job landed on.
#
# The query is scontrol and not sinfo, because sinfo on this cluster prints a
# header line above its rows. A check that read the first line of
# `sinfo -o '%G'` therefore read the word "GRES", which is the name of the
# column and not a resource, and it reported a partition with no GPU in it
# for a job that had two L40S cards on it. scontrol prints the partition
# fields as "Name=value" pairs, which are unambiguous.
#
# And the check never ends the job. It warns and moves on, because the
# authoritative answer to "is there a GPU here" is nvidia-smi, which has
# already run by this point and says so.
if [ -n "${SLURM_JOB_PARTITION:-}" ] && command -v scontrol >/dev/null 2>&1; then
  PARTITION_GRES="$(scontrol show partition "${SLURM_JOB_PARTITION}" 2>/dev/null \
    | sed -n 's/.*Gres=\([^ ]*\).*/\1/p' | head -n 1)"
  if [ -z "${PARTITION_GRES}" ]; then
    log "the resources of partition ${SLURM_JOB_PARTITION} could not be read; the GPU check above is the answer"
  else
    log "partition ${SLURM_JOB_PARTITION} resources: ${PARTITION_GRES}"
    case "${PARTITION_GRES}" in
      *gpu*|*GPU*) ;;
      "(null)")
        log "WARNING: partition ${SLURM_JOB_PARTITION} declares no resources of its own"
        ;;
      *)
        log "WARNING: partition ${SLURM_JOB_PARTITION} declares ${PARTITION_GRES}, which names no GPU"
        log "WARNING: the job continues, because the GPU check above is the answer"
        ;;
    esac
  fi
fi

# The partition the setup script chose and the one this job landed on.
#
# A Slurm directive is read when the job is submitted, so the job cannot pick
# its own partition: the header asks for one and the setup script records the
# one it found. When they differ, the wall clock of the partition the job is
# on is the one that applies, and the setup script's check was made against
# the other one.
if [ -n "${MEDIAGEN_GPU_PARTITION:-}" ] && [ -n "${SLURM_JOB_PARTITION:-}" ]; then
  if [ "${MEDIAGEN_GPU_PARTITION}" != "${SLURM_JOB_PARTITION}" ]; then
    log "WARNING: the setup script chose ${MEDIAGEN_GPU_PARTITION} and this job is on"
    log "WARNING: ${SLURM_JOB_PARTITION}. The wall clock of ${SLURM_JOB_PARTITION} is"
    log "WARNING: the one that applies. To use the partition the setup chose:"
    log "WARNING:   sbatch --partition=${MEDIAGEN_GPU_PARTITION} scripts/run_pipeline_chui.sh"
  fi
fi

mkdir -p "${SCRATCH_ROOT}/logs" "${TMPDIR:-${SCRATCH_ROOT}/tmp}"

log "free space:"
report_space

preflight

# The startup of this run.
#
# On a serverless platform the startup is the time between the machine being
# created and the container running, and it is billed: on the H100 reference
# run it was 157.7 s. On a shared cluster the weights are already on the
# filesystem, so there is no image to pull, and the only startup left is the
# time between the job being started and the worker being launched. That is
# what is measured here, and it is what goes into the fixed cost of the run.
#
# The time spent waiting in the queue is reported separately, because it is
# waiting for a node rather than using one.
STARTUP_S=""
if [ -n "${SLURM_JOB_START_TIME:-}" ]; then
  NOW_EPOCH="$(date +%s)"
  STARTUP_S=$(( NOW_EPOCH - SLURM_JOB_START_TIME ))
  if [ "${STARTUP_S}" -lt 0 ]; then
    STARTUP_S=0
  fi
  log "startup: ${STARTUP_S} s since the job was started"
fi

# --------------------------------------------------------------------------
# Run the stages
# --------------------------------------------------------------------------

for stage in illustration first_frame clip; do
  if ! stage_requested "${stage}"; then
    log "stage ${stage}: not requested, skipping"
    continue
  fi
  log "stage ${stage}: starting"
  if run_stage "${stage}"; then
    mark_done "${stage}"
    log "stage ${stage}: done"
  else
    mark_failed "${stage}"
    log "stage ${stage}: FAILED"
  fi
  if [ -n "${FAILED_STAGES}" ]; then
    fail "stopping after the failure of:${FAILED_STAGES}"
    break
  fi
done

# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------

log "completed:${COMPLETED_STAGES}"
if [ -n "${FAILED_STAGES}" ]; then
  fail "failed:${FAILED_STAGES}"
fi

log "artefacts:"
for artefact in "${OUT_DIR}/metrics.json" \
                 "${OUT_DIR}/steps/illustration.json" \
                 "${OUT_DIR}/steps/first_frame.json" \
                 "${OUT_DIR}/steps/clip.json"; do
  if [ -e "${artefact}" ]; then
    log "  present  ${artefact}"
  else
    log "  missing  ${artefact}"
  fi
done

# The time the job spent waiting for a node.
#
# It is reported rather than costed: waiting for a node is not using one, so
# it does not belong in the fixed cost of the run.
# The queue time is the wait for a node, and it is reported rather than
# costed, because the cluster does not bill for it.
#
# It is only reported when it is a number that means something. This cluster
# answers a submit time of zero, and the difference between that and the
# start time is the epoch itself, which reads as a wait of fifty-seven
# years. A number that cannot be right is not reported at all.
#
# The wait is still worth having, so the submit time is looked for in two
# places. The job's own metadata is the first. The accounting database is the
# second: it keeps the real submit time even when the metadata does not, and
# the run of 29 November 2026 waited four hours and thirty-nine minutes for
# its node, which nobody knew at the time.
submit_time() {
  local submitted=""

  if command -v scontrol >/dev/null 2>&1; then
    submitted="$(scontrol show job "${SLURM_JOB_ID}" 2>/dev/null \
      | sed -n 's/.*SubmitTime=\([0-9]*\).*/\1/p' | head -n 1)"
  fi

  if [ -z "${submitted}" ] || [ "${submitted}" -le 0 ]; then
    submitted="$(submit_time_from_accounting)"
  fi

  [ -n "${submitted}" ] || return 1
  printf '%s\n' "${submitted}"
}

submit_time_from_accounting() {
  command -v sacct >/dev/null 2>&1 || return 1

  local stamp
  stamp="$(sacct -j "${SLURM_JOB_ID}" --noheader --format=Submit 2>/dev/null \
    | head -n 1 | tr -d '[:space:]')"
  [ -n "${stamp}" ] || return 1
  case "${stamp}" in
    *Unknown*|*N/A*) return 1 ;;
  esac

  date -d "${stamp}" +%s 2>/dev/null || return 1
}

queue_seconds() {
  local submitted=""
  local start="${SLURM_JOB_START_TIME:-}"
  local queue=0

  [ -n "${SLURM_JOB_ID:-}" ] || return 1
  [ -n "${start}" ] || return 1

  submitted="$(submit_time || true)"
  [ -n "${submitted}" ] || return 1

  queue=$(( start - submitted ))
  [ "${queue}" -ge 0 ] || return 1
  [ "${queue}" -le 2592000 ] || return 1

  printf '%s\n' "${queue}"
}

QUEUE_S="$(queue_seconds || true)"
if [ -n "${QUEUE_S}" ]; then
  log "queue time: ${QUEUE_S} s (waiting for a node, not using one)"
else
  log "queue time: not reported, neither the job metadata nor the accounting database gave a usable submit time"
fi

if [ -n "${FAILED_STAGES}" ]; then
  fail "the run did not produce a complete deliverable"
  exit 1
fi

if [ ! -e "${METRICS}" ]; then
  fail "no metrics file was written at ${METRICS}"
  exit 1
fi

log "the metrics are at ${METRICS}"
log "turn them into the cost table with:"
log "  scripts/analyze.sh --metrics ${METRICS}"
log "job finished"
exit 0
