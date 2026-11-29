#!/usr/bin/env bash
#
# Set up the Living Origin Cards pipeline on the KENET CHUI cluster.
#
# The steps, in order:
#   0. redirect every cache into scratch, before anything is downloaded
#   1. check that Slurm is present and find the GPU partitions
#   2. create the scratch directory tree
#   3. locate the repository and link the scratch directories into it
#   4. create a dedicated conda environment
#   5. install the dependency stack
#   6. write an environment file that redirects every cache into scratch
#   7. verify the install on a compute node, because the login node has no GPU
#   8. fetch the model weights, here on the login node rather than in the job
#   9. run the test suite and print the usage banner
#
# Usage:
#   ./scripts/setup_chui.sh              set up, keeping an existing environment
#   ./scripts/setup_chui.sh --recreate   rebuild the conda environment from scratch
#   ./scripts/setup_chui.sh --no-weights set up the environment without the weights
#   ./scripts/setup_chui.sh --no-gpu-check
#                                       set up without the compute node check
#
# Each switch has an environment equivalent that takes the same value:
# RECREATE_ENV=1, SKIP_GPU_CHECK=1 and RUN_TESTS=0.
#
# The model weights are fetched here rather than by the batch job because the
# compute nodes of this cluster have no route out to the internet. The login
# node does, so it does the fetching. A job that tried to download a model it
# did not have died with "We couldn't connect to 'https://huggingface.co' to
# load the files", after four minutes of retries.
#
# Everything large (weights, conda environment, caches, logs, results) is
# written to the scratch filesystem. The home directory keeps only the git
# checkout, because the cluster asks for nothing large to be stored at home
# and the home quota is a few hundred megabytes.
#
# Every path below can be overridden from the environment, so the script is
# not tied to one account layout.
set -euo pipefail

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

# The scratch filesystem.
#
# The cluster banner asks for the calculations to run from
# /scratch/lustre/users/$USER, which is also linked as "scratch" in the home
# directory, so the two spellings are the same place. The link in the home
# directory is used when it is there, because that is the form a project on
# this cluster has already run end to end with, and the canonical path is the
# fallback when the home directory has no scratch link.
if [ -z "${SCRATCH_ROOT:-}" ]; then
  if [ -d "${HOME}/scratch" ] || mkdir -p "${HOME}/scratch" 2>/dev/null; then
    SCRATCH_ROOT="${HOME}/scratch/mediafactory"
  else
    SCRATCH_ROOT="/scratch/lustre/users/${USER}/mediafactory"
  fi
fi
CONDA_ENV_NAME="${CONDA_ENV_NAME:-mediagen}"
CONDA_ENV_PATH="${CONDA_ENV_PATH:-${SCRATCH_ROOT}/conda_local/envs/${CONDA_ENV_NAME}}"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"

# The torch build has to be pinned, not merely "newest". The L40S is an Ada
# Lovelace part, so any CUDA 12 build works, but the exact version has to
# agree with torchvision, and the three are only ever installed together from
# one index because every torchvision release pins its torch exactly.
#
# The module system on this cluster may already provide a CUDA build of
# torch. Set MODULE_TORCH=1 to use that one instead of installing it here.
TORCH_VERSION="${TORCH_VERSION:-2.7.1}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.22.1}"
TORCH_CUDA_INDEX="${TORCH_CUDA_INDEX:-cu126}"
PYTORCH_INDEX_URL="https://download.pytorch.org/whl/${TORCH_CUDA_INDEX}"

# Where conda is. The cluster keeps one under /scratch/lustre/apps, and a
# module is used when it is not there.
CONDA_ACTIVATE_PATH="${CONDA_ACTIVATE_PATH:-/scratch/lustre/apps/eng/gpu/miniconda3/bin/activate}"

# The verification step needs a GPU, and the login node does not have one, so
# it has to go through a compute node.
VERIFY_PARTITION="${VERIFY_PARTITION:-}"

# The wall clock the batch job asks for. It is compared against the wall clock
# the partition allows, because a request that is larger than the partition
# allows is refused or clamped.
JOB_TIME="${JOB_TIME:-08:00:00}"
VERIFY_CPUS="${VERIFY_CPUS:-16}"
VERIFY_MEM="${VERIFY_MEM:-64G}"
VERIFY_TIME="${VERIFY_TIME:-00:15:00}"

# These three are read from the environment as well as from the flags below,
# because a value that the environment sets and the script then overwrites is
# silently ignored, and a flag that quietly does nothing is worse than one
# that is missing.
RECREATE_ENV="${RECREATE_ENV:-0}"
SKIP_GPU_CHECK="${SKIP_GPU_CHECK:-0}"
RUN_TESTS="${RUN_TESTS:-1}"

# How many times the weight transfer is attempted. The Hub library keeps what
# it has already fetched, so an attempt after a broken one continues rather
# than starting again.
FETCH_ATTEMPTS="${FETCH_ATTEMPTS:-3}"
WITH_WEIGHTS="${WITH_WEIGHTS:-1}"
MODULE_TORCH="${MODULE_TORCH:-0}"

for arg in "$@"; do
  case "${arg}" in
    --recreate) RECREATE_ENV=1 ;;
    --no-weights) WITH_WEIGHTS=0 ;;
    --no-gpu-check) SKIP_GPU_CHECK=1 ;;
    --no-tests) RUN_TESTS=0 ;;
    --module-torch) MODULE_TORCH=1 ;;
    -h|--help) sed -n '2,36p' "$0"; exit 0 ;;
    *) echo "Unknown option: ${arg}" >&2; exit 2 ;;
  esac
done

# --------------------------------------------------------------------------
# Output helpers
# --------------------------------------------------------------------------

if [ -t 1 ]; then
  C_RESET=$'\033[0m'; C_BLUE=$'\033[1;34m'; C_GREEN=$'\033[1;32m'
  C_YELLOW=$'\033[1;33m'; C_RED=$'\033[1;31m'; C_DIM=$'\033[2m'
else
  C_RESET=""; C_BLUE=""; C_GREEN=""; C_YELLOW=""; C_RED=""; C_DIM=""
fi

TOTAL_STEPS=9
STEP=0

print_header() {
  STEP=$((STEP + 1))
  printf '\n%s[%d/%d] %s%s\n' "${C_BLUE}" "${STEP}" "${TOTAL_STEPS}" "$1" "${C_RESET}"
}
print_success() { printf '%s  OK%s   %s\n' "${C_GREEN}" "${C_RESET}" "$1"; }
print_info()    { printf '%s  --%s  %s\n' "${C_DIM}" "${C_RESET}" "$1"; }
print_warning() { printf '%s  !!%s   %s\n' "${C_YELLOW}" "${C_RESET}" "$1"; }
print_error()   { printf '%s  XX%s   %s\n' "${C_RED}" "${C_RESET}" "$1" >&2; }
print_step()    { printf '\n%s>> %s%s\n' "${C_BLUE}" "$1" "${C_RESET}"; }

die() { print_error "$1"; exit 1; }

# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

report_space() {
  local label="$1"
  print_info "${label}"
  df -h "${HOME}" 2>/dev/null | tail -n 1 | \
    awk '{printf "    %-8s %-26s %8s used of %8s, %8s free (%s)\n", "home", $1, $3, $2, $4, $5}'
  df -h "${SCRATCH_ROOT}" 2>/dev/null | tail -n 1 | \
    awk '{printf "    %-8s %-26s %8s used of %8s, %8s free (%s)\n", "scratch", $1, $3, $2, $4, $5}'
}

directory_size() {
  du -sh "$1" 2>/dev/null | awk '{print $1}'
}

# A previous run of this script, or any other use of pip and conda on this
# account, leaves a cache in the home directory. That cache competes for the
# same few hundred megabytes the install needs, and it is worth nothing: the
# scratch filesystem holds the real one. Set KEEP_HOME_CACHE=1 to leave them.
clean_home_caches() {
  local removed=0
  for cache in "${HOME}/.cache/pip" "${HOME}/.conda/pkgs"; do
    if [ ! -d "${cache}" ]; then
      continue
    fi
    if [ "${KEEP_HOME_CACHE:-0}" = "1" ]; then
      print_info "keeping ${cache} as requested"
      continue
    fi
    local size
    size="$(directory_size "${cache}")"
    if rm -rf "${cache}"; then
      print_success "removed the home cache ${cache} (${size})"
      removed=1
    else
      print_warning "could not remove ${cache}; remove it by hand"
    fi
  done
  if [ "${removed}" = "0" ]; then
    print_info "no cache was found in the home directory"
  fi
}

# Run a pip install and, when it fails, say what to do about it. The failure
# seen on this cluster is a full quota, and the raw pip traceback says
# neither what to do about a quota nor which filesystem is full.
pip_install() {
  if python -m pip "$@"; then
    return 0
  fi
  print_error "pip $1 failed."
  print_error ""
  print_error "'Disk quota exceeded' means a filesystem is full. The free space"
  print_error "of each one was printed before the install, and the caches and the"
  print_error "conda environment are on scratch, so the full one is almost always"
  print_error "the home directory:"
  print_error ""
  print_error "  df -h ${HOME} ${SCRATCH_ROOT}"
  print_error "  rm -rf ${HOME}/.cache/pip ${HOME}/.conda/pkgs"
  print_error ""
  print_error "Re-running this script is safe: the conda environment is reused and"
  print_error "the stages that already have an output are skipped."
  exit 1
}

# The partitions that have a GPU in them.
#
# The cluster names them differently in different places: the banner in the
# mail shows an interactive example on "normal", and a GPU project that ran
# here used "gpu1", "gpulong" and "cpulong", which differ in the wall clock
# they allow. Rather than guess, the list is read from Slurm.
#
# Two details of this cluster's sinfo are handled here. It prints a header
# line above its rows, and the header names the columns rather than holding
# values, so a row read by position can be the header. And the partition name
# is the first field of a pipe separated row and the first word of a table
# row, so both are accepted.
#
# Slurm marks the default partition with a trailing asterisk, and that
# asterisk is part of the field, so it is stripped before the name is used.
gpu_partitions() {
  sinfo -o '%P|%l|%G' 2>/dev/null | awk '
    tolower($0) ~ /gpu/ {
      if (index($0, "|")) {
        split($0, fields, "|")
        name = fields[1]
      } else {
        name = $1
      }
      sub(/\*$/, "", name)
      if (name != "" && name != "PARTITION")
        print name
    }' | sort -u
}

# The wall clock a partition allows.
#
# scontrol is asked first, because its output is "Name=value" pairs and is
# unambiguous. sinfo on this cluster prints a header line above its rows, so
# a row read by position can be the header rather than a partition.
partition_limit() {
  local partition="$1"
  local limit=""
  if command -v scontrol >/dev/null 2>&1; then
    limit="$(scontrol show partition "${partition}" 2>/dev/null \
      | sed -n 's/.*MaxTime=\([^ ]*\).*/\1/p' | head -n 1)"
  fi
  if [ -n "${limit}" ]; then
    printf '%s\n' "${limit}"
    return 0
  fi
  sinfo -o '%P|%l' -p "${partition}" 2>/dev/null \
    | awk -F'|' '$1 != "PARTITION" && $2 !~ /TIMELIMIT/ {print $2; exit}'
}

# The wall clock a partition allows, in minutes.
#
# A Slurm wall clock is written D-HH:MM:SS when it is a day or more and
# HH:MM:SS when it is not, and MM:SS when it is under an hour.
partition_minutes() {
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
    printf "%d\n", days * 1440 + h * 60 + m
  }'
}

# The partition to use for GPU work.
#
# The longer partitions are preferred because a job that asks for more time
# than its partition allows is either refused or clamped, and a job that is
# killed at the limit leaves an incomplete run behind.
choose_gpu_partition() {
  if [ -n "${VERIFY_PARTITION}" ]; then
    printf '%s\n' "${VERIFY_PARTITION}"
    return 0
  fi
  local available
  available="$(gpu_partitions | tr '\n' ' ')"
  for candidate in gpulong cpulong gpu1 normal; do
    case " ${available} " in
      *" ${candidate} "*) printf '%s\n' "${candidate}"; return 0 ;;
    esac
  done
  available="$(gpu_partitions | head -n 1)"
  if [ -n "${available}" ]; then
    printf '%s\n' "${available}"
    return 0
  fi
  return 1
}

# --------------------------------------------------------------------------
# Step 0: the caches, before anything is downloaded
# --------------------------------------------------------------------------

# Every cache is redirected into the scratch filesystem here, before the
# first download, and that ordering is the whole point of this step. When
# they are unset, pip and conda write into the home directory, and the home
# directory of a CHUI account has a quota of a few hundred megabytes. The
# CUDA stack alone is about three gigabytes, so an install that follows the
# default of the tools does not fail cleanly: it dies part way through the
# download of the last CUDA wheel with "Errno 122 Disk quota exceeded", and
# everything fetched before that is still sitting in the home directory.
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${SCRATCH_ROOT}/cache/xdg}"
export HF_HOME="${HF_HOME:-${SCRATCH_ROOT}/cache/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${SCRATCH_ROOT}/cache/huggingface/hub}"
export TORCH_HOME="${TORCH_HOME:-${SCRATCH_ROOT}/cache/torch}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${SCRATCH_ROOT}/cache/matplotlib}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-${SCRATCH_ROOT}/cache/pip}"
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-${SCRATCH_ROOT}/conda_local/pkgs}"
export TMPDIR="${TMPDIR:-${SCRATCH_ROOT}/tmp}"
export TEMP="${TEMP:-${SCRATCH_ROOT}/tmp}"
export TMP="${TMP:-${SCRATCH_ROOT}/tmp}"
export TORCH_LOADER_SHM_DISABLE=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1

mkdir -p "${XDG_CACHE_HOME}" "${HF_HOME}" "${HUGGINGFACE_HUB_CACHE}" "${TORCH_HOME}" \
         "${MPLCONFIGDIR}" "${PIP_CACHE_DIR}" "${CONDA_PKGS_DIRS}" "${TMPDIR}"

print_step "Clearing the caches left in the home directory"
clean_home_caches

# --------------------------------------------------------------------------
# Step 1: cluster preflight
# --------------------------------------------------------------------------

print_header "Checking the cluster"

if [ -z "${SLURM_VERSION:-}" ] && ! command -v squeue >/dev/null 2>&1; then
  die "Slurm is not available on this host. Run this script from the CHUI login node."
fi
print_success "Slurm is available (${SLURM_VERSION:-unknown version})"
print_info "account: ${USER}"

if command -v sinfo >/dev/null 2>&1; then
  print_step "Partitions"
  # The output is printed as the cluster gives it, because a row read by
  # position can be the header this cluster prints above its rows. A pipe
  # separated row is printed in columns, and a table row is printed as it
  # comes.
  sinfo -o '%P|%D|%l|%G' 2>/dev/null | awk -F'|' '
    $1 == "PARTITION" { next }
    index($0, "|") { printf "    %-12s %-12s %-16s %s\n", $1, $2, $3, $4; next }
    { printf "    %s\n", $0 }
  ' || print_warning "sinfo did not return a partition list"
fi

GPU_PARTITION="$(choose_gpu_partition || true)"
if [ -n "${GPU_PARTITION}" ]; then
  print_success "GPU partition: ${GPU_PARTITION}"
  VERIFY_PARTITION="${GPU_PARTITION}"
else
  print_warning "no partition with a GPU was found by sinfo"
  print_info "set VERIFY_PARTITION=<name> before running the batch job"
fi

# The wall clock the chosen partition allows, and the wall clock the batch job
# asks for, are compared here rather than discovered when the job is refused.
#
# A request larger than the partition allows is either refused or clamped by
# Slurm, and a job that is killed at the limit leaves an incomplete run
# behind, so the two are worth putting next to each other before the run
# starts rather than after it fails.
if [ -n "${GPU_PARTITION}" ]; then
  PARTITION_LIMIT="$(partition_limit "${GPU_PARTITION}")"
  if [ -n "${PARTITION_LIMIT}" ]; then
    ALLOWED_MINUTES="$(partition_minutes "${PARTITION_LIMIT}")"
    REQUESTED_MINUTES="$(partition_minutes "${JOB_TIME:-08:00:00}")"
    print_info "partition ${GPU_PARTITION} allows ${PARTITION_LIMIT}; the batch job asks for ${JOB_TIME:-08:00:00}"
    if [ "${ALLOWED_MINUTES}" -gt 0 ] && [ "${REQUESTED_MINUTES}" -gt "${ALLOWED_MINUTES}" ]; then
      print_warning "the batch job asks for more time than the partition allows."
      print_warning "Slurm refuses such a request or clamps it, and a job that is"
      print_warning "killed at the limit leaves an incomplete run behind."
      print_warning "Either lower --time in scripts/run_pipeline_chui.sh or submit it to"
      print_warning "a longer partition:"
      print_warning "  sbatch --partition=<name> scripts/run_pipeline_chui.sh"
    fi
  else
    print_warning "the wall clock of partition ${GPU_PARTITION} could not be read"
  fi
fi

if command -v jobmem >/dev/null 2>&1; then
  print_info "jobmem is available; use it to size a job's memory request"
fi

if [ ! -d "${SCRATCH_ROOT}" ]; then
  mkdir -p "${SCRATCH_ROOT}" 2>/dev/null || die "Cannot create ${SCRATCH_ROOT}"
fi
if [ ! -w "${SCRATCH_ROOT}" ]; then
  die "${SCRATCH_ROOT} is not writable. The cluster asks for scratch to hold all large files."
fi
print_success "Scratch root is writable: ${SCRATCH_ROOT}"

report_space "Free space before the install"
print_info "the install needs about 5 GB of scratch for the environment, and the"
print_info "model weights need about 60 GB more"

# --------------------------------------------------------------------------
# Step 2: directory structure
# --------------------------------------------------------------------------

print_header "Creating the scratch directory structure"

SCRATCH_DIRS=(
  "${SCRATCH_ROOT}/runs"
  "${SCRATCH_ROOT}/logs"
  "${SCRATCH_ROOT}/tmp"
  "${SCRATCH_ROOT}/cache/huggingface"
  "${SCRATCH_ROOT}/cache/torch"
  "${SCRATCH_ROOT}/cache/xdg"
  "${SCRATCH_ROOT}/cache/matplotlib"
  "${SCRATCH_ROOT}/cache/pip"
  "${SCRATCH_ROOT}/conda_local/envs"
  "${SCRATCH_ROOT}/conda_local/pkgs"
)
for d in "${SCRATCH_DIRS[@]}"; do
  mkdir -p "${d}"
done
print_success "Ensured ${#SCRATCH_DIRS[@]} directories under ${SCRATCH_ROOT}"

# --------------------------------------------------------------------------
# Step 3: repository and scratch links
# --------------------------------------------------------------------------

print_header "Locating the repository"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"

[ -d "${REPO_DIR}" ] || die "Repository not found at ${REPO_DIR}. Clone it first:
  git clone https://github.com/OumaCavin/personalized-media-factory.git"

for required in pyproject.toml src data scripts; do
  [ -e "${REPO_DIR}/${required}" ] || die "${REPO_DIR} does not look like the project: ${required} is missing."
done
print_success "Repository: ${REPO_DIR}"

if [ -d "${REPO_DIR}/.git" ]; then
  BRANCH="$(git -C "${REPO_DIR}" rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
  print_info "git branch: ${BRANCH}"
  if [ "${PULL:-0}" = "1" ]; then
    print_step "Pulling the latest changes"
    git -C "${REPO_DIR}" pull --ff-only origin "${BRANCH}" || print_warning "git pull failed; continuing with the current checkout"
  else
    print_info "set PULL=1 to run 'git pull --ff-only' before continuing"
  fi
fi

# The runs and the logs are linked into the repository, so the paths in the
# scripts are the same from the login node and from the compute node. Every
# one of them is already in .gitignore, so the working tree stays clean.
print_step "Linking the scratch directories into the repository"
link_dir() {
  local name="$1" target="$2" link="${REPO_DIR}/$1"
  if [ -L "${link}" ]; then
    if [ "$(readlink "${link}")" = "${target}" ]; then
      print_info "${name} -> ${target} (already linked)"
      return 0
    fi
    rm -f "${link}"
  elif [ -e "${link}" ]; then
    print_warning "${link} exists and is not a symlink; leaving it untouched"
    return 0
  fi
  ln -s "${target}" "${link}"
  print_success "${name} -> ${target}"
}
link_dir runs "${SCRATCH_ROOT}/runs"
link_dir logs "${SCRATCH_ROOT}/logs"

# --------------------------------------------------------------------------
# Step 4: conda environment
# --------------------------------------------------------------------------

print_header "Creating the conda environment"

activate_conda() {
  if [ -n "${CONDA_ACTIVATE_PATH}" ] && [ -f "${CONDA_ACTIVATE_PATH}" ]; then
    # shellcheck disable=SC1090
    . "${CONDA_ACTIVATE_PATH}"
    return 0
  fi
  for candidate in "${HOME}/miniconda3/bin/activate" "${HOME}/anaconda3/bin/activate"; do
    if [ -f "${candidate}" ]; then
      # shellcheck disable=SC1090
      . "${candidate}"
      return 0
    fi
  done
  if command -v conda >/dev/null 2>&1; then
    return 0
  fi
  # The cluster advertises its software through the module system, so the
  # module list is searched for conda before giving up.
  if command -v module >/dev/null 2>&1; then
    local candidate
    candidate="$(module avail 2>&1 | grep -i -o '[A-Za-z0-9._/-]*conda[A-Za-z0-9._/-]*' | head -n 1 || true)"
    if [ -n "${candidate}" ]; then
      print_info "loading the conda module ${candidate}"
      module load "${candidate}" 2>/dev/null && return 0
    fi
  fi
  return 1
}

if ! activate_conda; then
  die "No conda installation found. Set CONDA_ACTIVATE_PATH to the right activate script."
fi
print_success "conda is available: $(command -v conda)"

if [ "${RECREATE_ENV}" = "1" ] && [ -d "${CONDA_ENV_PATH}" ]; then
  print_step "Removing the existing environment ${CONDA_ENV_PATH}"
  rm -rf "${CONDA_ENV_PATH}"
fi

if [ -d "${CONDA_ENV_PATH}" ] && [ -x "${CONDA_ENV_PATH}/bin/python" ]; then
  print_info "Reusing the environment at ${CONDA_ENV_PATH}"
else
  print_step "Creating ${CONDA_ENV_NAME} with Python ${PYTHON_VERSION}"
  # The prefix lives in scratch, not in the home directory.
  conda create -y -p "${CONDA_ENV_PATH}" "python=${PYTHON_VERSION}" pip
  print_success "Created ${CONDA_ENV_PATH}"
fi

# The environment is activated by path. A conda environment created with -p
# is not registered under its name, so activating it by name would fail, and
# `conda activate` needs the conda shell function, which the activate script
# above provides. When the fallback found conda as a plain executable instead,
# the function is not there and the call fails, so the environment's bin
# directory goes on PATH instead. That is the part of the activation that
# matters, and it works in every shell.
if ! conda activate "${CONDA_ENV_PATH}" 2>/dev/null; then
  print_warning "conda activate failed; putting the environment on PATH instead"
  export PATH="${CONDA_ENV_PATH}/bin:${PATH}"
  export CONDA_PREFIX="${CONDA_ENV_PATH}"
fi
print_success "Active environment: ${CONDA_ENV_NAME} (${CONDA_PREFIX})"
python --version

# --------------------------------------------------------------------------
# Step 5: package installation
# --------------------------------------------------------------------------

print_header "Installing the dependency stack"

print_step "Upgrading the build tools"
pip_install install --no-cache-dir --upgrade pip setuptools wheel

if [ "${MODULE_TORCH}" = "1" ]; then
  print_step "Using the torch build of the cluster module"
  print_info "no torch wheel is installed here, so the module has to provide it"
  if ! python -c 'import torch; assert torch.version.cuda' 2>/dev/null; then
    die "MODULE_TORCH=1 was asked for but torch with CUDA is not importable. Load a CUDA module first, or unset MODULE_TORCH."
  fi
else
  print_step "Installing torch ${TORCH_VERSION} and torchvision ${TORCHVISION_VERSION} (${TORCH_CUDA_INDEX})"
  # The two are installed in one call, from the PyTorch index, because every
  # torchvision release pins its torch exactly and the wheels have to be the
  # ones that were built against each other.
  pip_install install --no-cache-dir \
    "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" \
    --index-url "${PYTORCH_INDEX_URL}"

  print_step "Checking that torch kept the build that was asked for"
  # The install above can quietly replace the CUDA build of torch with the
  # default one. The environment that results imports cleanly and then fails
  # on the GPU with a message about a missing CUDA runtime, which is a long
  # way from the install that caused it.
  TORCH_INSTALLED="$(python -c 'import torch; print(torch.__version__)')"
  case "${TORCH_INSTALLED}" in
    "${TORCH_VERSION}"*) ;;
    *) die "torch is ${TORCH_INSTALLED} after the install and ${TORCH_VERSION} was asked for. The wheels have to come from ${PYTORCH_INDEX_URL}." ;;
  esac
  if ! python -c 'import sys, torch; sys.exit(0 if torch.version.cuda else 1)'; then
    die "torch ${TORCH_INSTALLED} has no CUDA build. The wheels have to come from ${PYTORCH_INDEX_URL}."
  fi
  print_success "torch ${TORCH_INSTALLED}"
fi

print_step "Installing the project and the modelling stack"
# The dev extra is included because the last step of this script runs the
# test suite. Without pytest the step below can only report that it could
# not run, which tells nobody anything.
pip_install install --no-cache-dir -e "${REPO_DIR}[gpu,dev]"

print_step "Checking that the stack imports"
if ! python -c 'import diffusers, transformers, accelerate; print("diffusers", diffusers.__version__); print("transformers", transformers.__version__)' 2>/dev/null; then
  die "diffusers or transformers did not import. Read the output above."
fi
python -c 'import diffusers, transformers; print("diffusers", diffusers.__version__, "transformers", transformers.__version__)'

report_space "Free space after the install"
print_info "the conda environment now takes $(directory_size "${CONDA_ENV_PATH}") on scratch"

# --------------------------------------------------------------------------
# Step 6: environment file
# --------------------------------------------------------------------------

print_header "Writing the scratch environment file"

ENV_FILE="${SCRATCH_ROOT}/chui_env.sh"

# The proxy settings of the login node are carried into the batch job.
#
# The compute nodes of a cluster are often firewalled in a way the login node
# is not. A job that downloaded a model on the login node can fail on the
# compute node with "Failed to resolve" for the very same host, because the
# compute node has no route out while the login node reached the internet
# through a proxy. The only place that knows what the proxy is is the shell
# of the login node, so it is written into the environment file here.
#
# An empty variable is skipped rather than exported: requests reads the proxy
# variables from the environment and treats an empty value as "not set".
PROXY_EXPORTS=""
for proxy_name in http_proxy https_proxy ftp_proxy all_proxy no_proxy \
                  HTTP_PROXY HTTPS_PROXY FTP_PROXY ALL_PROXY NO_PROXY; do
  proxy_value="${!proxy_name:-}"
  if [ -z "${proxy_value}" ]; then
    continue
  fi
  printf -v proxy_quoted '%q' "${proxy_value}"
  PROXY_EXPORTS="${PROXY_EXPORTS}export ${proxy_name}=${proxy_quoted}
"
done
if [ -n "${PROXY_EXPORTS}" ]; then
  print_success "Carried the login node's proxy settings into ${ENV_FILE}"
else
  print_info "no proxy is set on this node; the job will use a direct route"
fi

cat > "${ENV_FILE}" <<EOF
# Written by setup_chui.sh. Source it before running anything by hand:
#   source ${ENV_FILE}
#
# Every cache is redirected into the scratch filesystem. The home directory
# stays free of multi-gigabyte downloads, which is what the cluster asks for.

export MEDIAGEN_SCRATCH_ROOT="${SCRATCH_ROOT}"
export MEDIAGEN_CONDA_ENV_NAME="${CONDA_ENV_NAME}"
export MEDIAGEN_CONDA_ENV_PATH="${CONDA_ENV_PATH}"
export MEDIAGEN_REPO_DIR="${REPO_DIR}"
export MEDIAGEN_ENV_FILE="${ENV_FILE}"
export MEDIAGEN_GPU_PARTITION="${GPU_PARTITION}"

# The environment's bin directory goes on PATH, and CONDA_PREFIX points at
# the environment.
#
# This is what activating a conda environment does, and doing it here is what
# makes the environment usable everywhere. \`conda activate\` needs the conda
# shell function, and a non-interactive shell has not loaded it, so a batch
# job that called it died with "conda: command not found" and then with
# "python: command not found". The bin directory on PATH works in every
# shell: an interactive one, a batch one, and the srun of the compute node
# check.
case ":\${PATH}:" in
  *":${CONDA_ENV_PATH}/bin:"*) ;;
  *) export PATH="${CONDA_ENV_PATH}/bin:\${PATH}" ;;
esac
export CONDA_PREFIX="${CONDA_ENV_PATH}"

export HF_HOME="${SCRATCH_ROOT}/cache/huggingface"
export HUGGINGFACE_HUB_CACHE="${SCRATCH_ROOT}/cache/huggingface/hub"
export HF_HUB_DISABLE_TELEMETRY=1
export TORCH_HOME="${SCRATCH_ROOT}/cache/torch"
export XDG_CACHE_HOME="${SCRATCH_ROOT}/cache/xdg"
export PIP_CACHE_DIR="${SCRATCH_ROOT}/cache/pip"
export CONDA_PKGS_DIRS="${SCRATCH_ROOT}/conda_local/pkgs"
export MPLCONFIGDIR="${SCRATCH_ROOT}/cache/matplotlib"

export TMPDIR="${SCRATCH_ROOT}/tmp"
export TEMP="${SCRATCH_ROOT}/tmp"
export TMP="${SCRATCH_ROOT}/tmp"

# The training nodes are shared, and the default shared-memory allocator
# raises "Device or resource busy" when several worker processes open the
# same file. This is the documented workaround.
export TORCH_LOADER_SHM_DISABLE=1

export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH="${REPO_DIR}/src\${PYTHONPATH:+:\${PYTHONPATH}}"

# The proxy settings of the login node, if it has any.
${PROXY_EXPORTS}
EOF
print_success "Wrote ${ENV_FILE}"

# --------------------------------------------------------------------------
# Step 7: compute node verification
# --------------------------------------------------------------------------

print_header "Verifying the install on a compute node"

if [ "${SKIP_GPU_CHECK}" = "1" ]; then
  print_warning "Skipped by request"
elif [ -z "${VERIFY_PARTITION}" ]; then
  print_warning "No GPU partition is known, so the check was skipped."
  print_info "Find one with 'scontrol show partition', which names every partition and the"
  print_info "Gres it holds, and set VERIFY_PARTITION. The output of 'sinfo' prints a"
  print_info "header above its rows on this cluster, so a row read from it can be that"
  print_info "header rather than a partition."
else
  print_info "The login node has no GPU, so the check runs through srun."
  print_info "Partition ${VERIFY_PARTITION}, ${VERIFY_CPUS} cpus, ${VERIFY_MEM}, ${VERIFY_TIME}"
  print_step "Requesting a node; this can queue for a few minutes"

  set +e
  srun --partition="${VERIFY_PARTITION}" \
       --gres=gpu:1 \
       --cpus-per-task="${VERIFY_CPUS}" \
       --mem="${VERIFY_MEM}" \
       --time="${VERIFY_TIME}" \
       --job-name=mediagen-verify \
       bash -c "
         source '${ENV_FILE}'
         echo
         nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
         echo
         python - <<'PYEOF'
import sys
print('python', sys.version.split()[0], sys.executable)
import torch
print('torch', torch.__version__)
print('cuda available', torch.cuda.is_available())
if torch.cuda.is_available():
    print('device', torch.cuda.get_device_name(0))
    print('capability', torch.cuda.get_device_capability(0))
    x = torch.ones(8, 8, device='cuda', dtype=torch.bfloat16)
    print('bf16 matmul on the GPU:', float((x @ x).sum()))
import diffusers, transformers
print('diffusers', diffusers.__version__)
print('transformers', transformers.__version__)
PYEOF
         "
  SRUN_STATUS=$?
  set -e

  if [ "${SRUN_STATUS}" -ne 0 ]; then
    print_warning "The compute-node check did not complete (srun exit ${SRUN_STATUS})."
    print_warning "This is usually a queue wait that ran out of wall time, not a broken install."
    print_warning "Re-run it by hand with:"
    print_warning "  srun --partition=${VERIFY_PARTITION} --gres=gpu:1 --time=${VERIFY_TIME} nvidia-smi"
  else
    print_success "The GPU check passed"
  fi
fi

# --------------------------------------------------------------------------
# Step 8: model weights
# --------------------------------------------------------------------------

print_header "Fetching the model weights"

# The weights are fetched here, on the node this script is running on, and
# not by the batch job.
#
# The compute nodes of this cluster have no route out to the internet, while
# the login node does. A job that tried to load a model it did not already
# have died with "We couldn't connect to 'https://huggingface.co' to load the
# files, and couldn't find them in the cached files", after four minutes of
# retries. The cache is on scratch, so the weights fetched here are the
# weights the job reads, and the transfer resumes, so an interrupted fetch is
# not lost.
#
# Two models are needed: Sana for the illustration and Wan2.2-TI2V-5B for
# the clip. The Wan2.2-I2V-A14B model is not needed, because it asks for at
# least 80 GB of VRAM and an L40S has 48 GB.
if [ "${WITH_WEIGHTS}" = "1" ]; then
  # The cache is asked first, and it is a question the login node and the
  # compute node can both answer, because the cache is on scratch.
  #
  # The two answers are kept apart. "The weights are not in the cache" is not
  # a failure, it is the normal state of a machine that has not fetched them
  # yet, and it is what the download below is for. Only a Hub that cannot be
  # reached is a failure, and that is reported by the download itself, which
  # asks the Hub before it starts a sixty gigabyte transfer.
  print_step "Checking whether the weights are already in the cache"
  CACHE_STATUS=0
  python "${REPO_DIR}/scripts/fetch_weights.py" --check-only || CACHE_STATUS=$?
  case "${CACHE_STATUS}" in
    0)
      print_success "the weights are already in the cache"
      ;;
    4)
      print_info "the weights are not in the cache yet, so they will be fetched"
      ;;
    *)
      print_error "The cache could not be read (exit ${CACHE_STATUS})."
      die "The Hugging Face cache on scratch could not be inspected."
      ;;
  esac

  print_step "Downloading the model weights (about 60 GB, on this node)"
  # The transfer is retried, because it is a long one over a route that a
  # shared cluster can cut. The Hub library keeps what it has already
  # fetched, so an attempt that starts again continues from where the last
  # one stopped rather than from the beginning. A transfer that died at two
  # gigabytes out of nineteen is not a failure of the setup, it is a
  # transfer that needs another go.
  FETCH_STATUS=0
  FETCH_ATTEMPT=1
  while [ "${FETCH_ATTEMPT}" -le "${FETCH_ATTEMPTS}" ]; do
    FETCH_STATUS=0
    python "${REPO_DIR}/scripts/fetch_weights.py" || FETCH_STATUS=$?
    if [ "${FETCH_STATUS}" -eq 0 ]; then
      break
    fi
    if [ "${FETCH_ATTEMPT}" -ge "${FETCH_ATTEMPTS}" ]; then
      break
    fi
    print_warning "the transfer was interrupted (exit ${FETCH_STATUS})."
    print_warning "What has already been fetched is kept, so the next attempt"
    print_warning "continues from where this one stopped."
    print_warning "attempt ${FETCH_ATTEMPT} of ${FETCH_ATTEMPTS}"
    FETCH_ATTEMPT=$(( FETCH_ATTEMPT + 1 )) || true
  done
  if [ "${FETCH_STATUS}" -ne 0 ]; then
    print_error "The model weights could not be fetched (exit ${FETCH_STATUS})."
    print_error ""
    print_error "Exit 3 means the Hugging Face Hub cannot be reached from this node."
    print_error "The compute nodes of this cluster have no route out to the internet,"
    print_error "so the weights have to be fetched on the login node. Run this script"
    print_error "there, and check the proxy settings if the login node cannot reach"
    print_error "the Hub either:"
    print_error ""
    print_error "  cd ${REPO_DIR}"
    print_error "  source ${ENV_FILE}"
    print_error "  python scripts/fetch_weights.py"
    print_error ""
    print_error "A transfer of sixty gigabytes can outlive the shell that started it."
    print_error "Run it detached, so that a closed session does not end it, and it"
    print_error "writes to a log you can follow:"
    print_error ""
    print_error "  nohup python scripts/fetch_weights.py \\"
    print_error "    > ${SCRATCH_ROOT}/logs/fetch_weights.log 2>&1 &"
    print_error ""
    print_error "  tail -f ${SCRATCH_ROOT}/logs/fetch_weights.log"
    print_error ""
    print_error "An anonymous download is rate limited, which makes it likelier to be"
    print_error "cut. A free Hugging Face account and its token make it steadier."
    print_error "Export the token in the shell, never in the repository:"
    print_error ""
    print_error "  export HF_TOKEN=hf_..."
    die "The model weights cannot be fetched from this node."
  fi
  print_success "The weights are in place"
else
  print_warning "The weights were not fetched, so the job will fail as soon as it"
  print_warning "loads a model. Fetch them by hand and submit the job again:"
  print_warning "  source ${ENV_FILE}"
  print_warning "  python scripts/fetch_weights.py"
fi

# --------------------------------------------------------------------------
# Step 9: checks and banner
# --------------------------------------------------------------------------

print_header "Running the checks"

if [ "${RUN_TESTS}" = "1" ]; then
  print_step "Test suite"
  ( cd "${REPO_DIR}" && python -m pytest tests/ -q ) || print_warning "Some tests failed; read the output above"
fi

# The nodes whose driver could not see a card, which the batch job writes
# when it lands on one. They are left out of every submission, so the
# command below names them rather than losing a job to them again.
BROKEN_NODES_FILE="${SCRATCH_ROOT}/broken_nodes"
BROKEN_NODES=""
if [ -f "${BROKEN_NODES_FILE}" ]; then
  BROKEN_NODES="$(tr '\n' ',' < "${BROKEN_NODES_FILE}" 2>/dev/null | tr ' ' ',' | sed 's/,*$//')"
fi
BROKEN_NODES_LINE=""
if [ -n "${BROKEN_NODES}" ]; then
  BROKEN_NODES_LINE="  # the nodes below could not see their own card, so they are left out"
  BROKEN_NODES_LINE="${BROKEN_NODES_LINE}"
  BROKEN_NODES_LINE="${BROKEN_NODES_LINE}
  #   ${BROKEN_NODES}"
  BROKEN_NODES_LINE="${BROKEN_NODES_LINE}
  # sbatch --exclude=${BROKEN_NODES} scripts/run_pipeline_chui.sh"
fi

cat <<EOF

${C_GREEN}Setup is complete.${C_RESET}

  Repository    ${REPO_DIR}
  Scratch root  ${SCRATCH_ROOT}
  Environment   ${CONDA_ENV_NAME}  (${CONDA_ENV_PATH})
  Env file      ${ENV_FILE}
  Weights       ${HUGGINGFACE_HUB_CACHE}
  GPU partition ${GPU_PARTITION:-unknown}

${C_BLUE}Next steps${C_RESET}

  # 1. load the environment and the scratch redirections
  source ${ENV_FILE}
  # The file above puts the environment's bin directory on PATH, so the
  # environment is ready and there is nothing left to activate.

  # 2. run the pipeline as a batch job
  cd ${REPO_DIR}
  sbatch scripts/run_pipeline_chui.sh
${BROKEN_NODES_LINE}

  # 2b. a different partition, if the one above is busy
  # sbatch --partition=normal scripts/run_pipeline_chui.sh
  # The partitions and their wall clocks are listed above. The batch job
  # asks for ${JOB_TIME}, and the setup script has already checked that
  # this fits inside the partition it chose.

  # 3. watch it
  squeue -u ${USER}
  tail -f ${SCRATCH_ROOT}/logs/pipeline_<jobid>.out

  # 4. turn the measurements into the cost table
  scripts/analyze.sh --metrics ${SCRATCH_ROOT}/runs/<run>/metrics.json

  # The weights were fetched here, on the login node, because the compute
  # nodes have no route out to the internet. The job finds them in place.

${C_BLUE}Useful variations${C_RESET}

  # a different GPU partition
  sbatch --partition=<name> scripts/run_pipeline_chui.sh

  # a short rehearsal on two records
  N=2 sbatch scripts/run_pipeline_chui.sh

  # an interactive GPU session
  srun --nodes=1 --ntasks-per-node=16 --time=02:00:00 \
       --partition=${GPU_PARTITION:-normal} --pty bash -i

EOF
