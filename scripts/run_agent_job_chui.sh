#!/usr/bin/env bash
# Run one GPU job for the agent: an endpoint, keyframe options, or one clip.
#
# The course gives an agent two ways to get a GPU: an Endpoint that it starts
# and stops, and a Job that stops by itself. A shared cluster has the same two
# shapes, and this script is both of them.
#
#   MODE=endpoint   hold the GPU open and answer image requests until the
#                   agent stops the endpoint. This is the endpoint of the
#                   course, on a cluster.
#   MODE=images     make one image per prompt in one GPU start, with the
#                   model loaded once. This is the Job of the course.
#   MODE=video      animate one keyframe in one GPU start.
#
# Usage:
#   sbatch --export=ALL,MODE=endpoint scripts/run_agent_job_chui.sh
#   sbatch --export=ALL,MODE=images,REQUEST=/path/request.json \
#          scripts/run_agent_job_chui.sh
#
# Environment variables:
#   MODE      endpoint, images or video (default images)
#   RUN_ID    the name of the run directory (default agent-<date>)
#   REQUEST   the request JSON, for the images and the video modes
#   PORT      the port of the endpoint (default: a free one)
#
# The GPU heavy work is inside mediagen.agent, and the weights are on the
# shared filesystem, so the job does not pull an image and the compute nodes
# do not need a route out to the internet.
#SBATCH --job-name=agent
#SBATCH --partition=gpulong
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/lustre/users/%u/mediafactory/logs/agent_%j.out
#SBATCH --error=/scratch/lustre/users/%u/mediafactory/logs/agent_%j.err
#SBATCH --open-mode=append

set -o pipefail

log()  { printf '%s [agent] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"; }
fail() { printf '%s [agent] ERROR: %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" >&2; }

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "$BASH_SOURCE")" && pwd)"

MODE="$MEDIAGEN_AGENT_MODE"
if [ -z "$MODE" ]; then MODE=images; fi
if [ -z "$RUN_ID" ]; then RUN_ID="agent-$(date -u '+%Y%m%d-%H%M%S')"; fi
if [ -z "$RESUBMIT_ATTEMPT" ]; then RESUBMIT_ATTEMPT=1; fi
if [ -z "$RESUBMIT_ATTEMPTS" ]; then RESUBMIT_ATTEMPTS=3; fi
if [ -z "$CUDA_VISIBLE_DEVICES" ]; then CUDA_VISIBLE_DEVICES=unset; fi
if [ -z "$HF_HUB_OFFLINE" ]; then HF_HUB_OFFLINE=1; fi

# The scratch filesystem. The setup script writes this into the environment
# file, and this is the fallback for a job that is run by hand. The cluster
# banner asks for the work to be done from /scratch/lustre/users/$USER, which
# is also linked as "scratch" in the home directory, so the two spellings are
# the same place.
if [ -z "$MEDIAGEN_SCRATCH_ROOT" ]; then
  if [ -d "$HOME/scratch" ]; then
    MEDIAGEN_SCRATCH_ROOT="$HOME/scratch/mediafactory"
  else
    MEDIAGEN_SCRATCH_ROOT="/scratch/lustre/users/$USER/mediafactory"
  fi
fi
SCRATCH_ROOT="$MEDIAGEN_SCRATCH_ROOT"
CONDA_ENV_PATH="$MEDIAGEN_CONDA_ENV_PATH"
if [ -z "$CONDA_ENV_PATH" ]; then CONDA_ENV_PATH="$SCRATCH_ROOT/conda_local/envs/mediagen"; fi
ENV_FILE="$MEDIAGEN_ENV_FILE"
if [ -z "$ENV_FILE" ]; then ENV_FILE="$SCRATCH_ROOT/chui_env.sh"; fi

OUT_DIR="$SCRATCH_ROOT/agent/$RUN_ID"
BROKEN_NODES_FILE="$SCRATCH_ROOT/broken_nodes"

if [ -f "$ENV_FILE" ]; then
  # shellcheck disable=SC1090
  . "$ENV_FILE"
fi

# Where the repository is.
#
# Slurm copies the batch script into its own spool directory before it runs
# it, so the path of this file is not the path of the checkout. A candidate
# is only accepted when it holds the files the job reads, so a directory that
# merely has the right name is not mistaken for the repository.
is_repo_dir() {
  [ -f "$1/data/origins.csv" ] || [ -f "$1/scripts/run_pipeline_chui.sh" ]
}

find_repo_dir() {
  local candidate
  for candidate in \
    "$MEDIAGEN_REPO_DIR" \
    "$SLURM_SUBMIT_DIR" \
    "$PWD" \
    "$SCRIPT_DIR"; do
    if [ -n "$candidate" ] && is_repo_dir "$candidate"; then
      (cd "$candidate" && pwd)
      return 0
    fi
  done
  return 1
}

REPO_DIR="$(find_repo_dir || true)"
if [ -z "$REPO_DIR" ]; then
  fail "the repository could not be found"
  fail "Slurm runs this script from its own spool directory, so it cannot find the"
  fail "checkout by looking at itself. Submit the job from the repository, which is"
  fail "where it was submitted from, or name the checkout explicitly:"
  fail "  cd ~/personalized-media-factory-workspace"
  fail "  sbatch scripts/run_agent_job_chui.sh"
  exit 1
fi

# The job runs offline.
#
# The compute nodes of this cluster have no route out to the internet, so a
# load that reaches for the Hub retries five times for each of the
# configuration files it looks for, which takes about four minutes, and then
# fails with a message that names neither the node that failed nor the one
# that would have worked. Offline mode makes the load read the cache and
# nothing else.
export HF_HUB_OFFLINE
export SCRATCH_ROOT
export PYTHONPATH="$REPO_DIR/src"

cd "$REPO_DIR" || { fail "cannot enter $REPO_DIR"; exit 1; }

# --------------------------------------------------------------------------
# Environment
# --------------------------------------------------------------------------
log "mode: $MODE"
log "run id: $RUN_ID"
log "repository: $REPO_DIR"
log "output directory: $OUT_DIR"

if [ -d "$CONDA_ENV_PATH/bin" ]; then
  export PATH="$CONDA_ENV_PATH/bin:$PATH"
  export CONDA_PREFIX="$CONDA_ENV_PATH"
  log "environment: $CONDA_ENV_PATH"
else
  fail "no conda environment at $CONDA_ENV_PATH; run ./scripts/setup_chui.sh first"
  exit 1
fi

log "python: $(command -v python 2>/dev/null) $(python --version 2>&1)"

mkdir -p "$OUT_DIR"

# --------------------------------------------------------------------------
# The GPU check
# --------------------------------------------------------------------------
#
# nvidia-smi is the authoritative answer to whether there is a GPU here. A
# node that reports no devices is a node whose driver or whose card is not
# healthy, and no part of this job can do anything on it. The job ends here,
# with the name of the node, rather than inside the model load, where the
# same information arrives as a CUDA error that names neither the node nor
# the reason.
#
# A shared cluster keeps its broken nodes in the pool, so a job that lands on
# one dies and the next submission lands on the same one again. The node is
# written down, and the job submits itself again without it.
resubmit_elsewhere() {
  local node="$SLURM_JOB_NODELIST"
  local attempt="$RESUBMIT_ATTEMPT"
  local max_attempts="$RESUBMIT_ATTEMPTS"
  local excludes=""

  [ -n "$node" ] || return 1
  [ "$attempt" -lt "$max_attempts" ] || return 1
  command -v sbatch >/dev/null 2>&1 || return 1

  touch "$BROKEN_NODES_FILE" 2>/dev/null || return 1
  if ! grep -qxF "$node" "$BROKEN_NODES_FILE" 2>/dev/null; then
    printf '%s\n' "$node" >> "$BROKEN_NODES_FILE" 2>/dev/null || return 1
  fi

  excludes="$(tr '\n' ',' < "$BROKEN_NODES_FILE" 2>/dev/null | tr ' ' ',' | sed 's/,*$//')"
  [ -n "$excludes" ] || return 1

  log "this node cannot run the job, so it is submitted again without it"
  log "excluded nodes: $excludes"
  sbatch --export=ALL,RESUBMIT_ATTEMPT=$(( attempt + 1 )) --exclude="$excludes" \
         "$REPO_DIR/scripts/run_agent_job_chui.sh" || return 1
  return 0
}

if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_LIST="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>&1 | tr '\n' ' ')"
  log "GPU: $GPU_LIST"
  case "$GPU_LIST" in
    *"No devices"*|*"NVML"*|*"Failed to initialize"*|*"couldn't communicate"*)
      fail "the driver on this node reports no usable GPU: $GPU_LIST"
      fail "node: $SLURM_JOB_NODELIST"
      fail "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
      if resubmit_elsewhere; then
        exit 0
      fi
      fail "Submit it again and let it land on another node, or name the node to skip:"
      fail "  sbatch --exclude=$SLURM_JOB_NODELIST scripts/run_agent_job_chui.sh"
      exit 1
      ;;
  esac
else
  log "WARNING: nvidia-smi is not available on this node"
  log "WARNING: the driver may still be reachable through the library, so the job"
  log "WARNING: continues and the model load is the judge."
fi

# --------------------------------------------------------------------------
# The work
# --------------------------------------------------------------------------
case "$MODE" in
  endpoint)
    PORT="$MEDIAGEN_AGENT_PORT"
    if [ -z "$PORT" ]; then
      PORT="$(python -c 'import socket; s = socket.socket(); s.bind(("", 0)); print(s.getsockname()[1]); s.close()')"
    fi
    log "endpoint: serving on port $PORT, in $OUT_DIR"
    python -m mediagen.agent.server \
      --out "$OUT_DIR" \
      --port "$PORT" \
      --host 0.0.0.0
    status=$?
    log "the endpoint stopped with status $status"
    exit $status
    ;;
  images|video)
    if [ -z "$REQUEST" ]; then
      fail "the images and the video modes need REQUEST, the path of the request JSON"
      exit 1
    fi
    if [ ! -f "$REQUEST" ]; then
      fail "the request file is missing: $REQUEST"
      exit 1
    fi
    log "request: $REQUEST"
    python -m mediagen.agent.jobs --request "$REQUEST"
    status=$?
    log "the job finished with status $status"
    exit $status
    ;;
  *)
    fail "unknown mode: $MODE (it is endpoint, images or video)"
    exit 1
    ;;
esac
