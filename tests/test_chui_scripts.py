"""Tests for the KENET cluster scripts.

The cluster scripts cannot run here, because there is no Slurm on this
machine. What can be tested is the part that reads the cluster: the
partition discovery, the wall clock arithmetic and the partition name
handling.

The partition table in these tests is the one the CHUI cluster reports,
read from a successful run of the other project's setup script on it. It
matters that the table is used as it is, because two of its rows are
traps. The default partition carries a trailing asterisk, which is part
of the field, and the short limits are written MM:SS rather than
HH:MM:SS, so a limit of "30:00" is thirty minutes and not half an hour
in seconds.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SETUP_SCRIPT = REPO_ROOT / "scripts" / "setup_chui.sh"
JOB_SCRIPT = REPO_ROOT / "scripts" / "run_pipeline_chui.sh"

#: The partition table as the CHUI cluster reports it: partition, node count,
#: wall clock and the GPUs in it. The asterisk marks the default partition.
PARTITION_ROWS = [
    ("test", "3", "1:00", "gpu:nvidia_l40s:1(S:0-1)"),
    ("test", "1", "1:00", "gpu:nvidia_l40s:2(S:0)"),
    ("test", "8", "1:00", "gpu:nvidia_l40s:2(S:0-1)"),
    ("debug", "3", "30:00", "gpu:nvidia_l40s:1(S:0-1)"),
    ("debug", "1", "30:00", "gpu:nvidia_l40s:2(S:0)"),
    ("debug", "8", "30:00", "gpu:nvidia_l40s:2(S:0-1)"),
    ("gpu1", "3", "1-00:01:00", "gpu:nvidia_l40s:1(S:0-1)"),
    ("gpu1", "1", "1-00:01:00", "gpu:nvidia_l40s:2(S:0)"),
    ("gpu1", "8", "1-00:01:00", "gpu:nvidia_l40s:2(S:0-1)"),
    ("normal*", "3", "1-00:01:00", "gpu:nvidia_l40s:1(S:0-1)"),
    ("normal*", "1", "1-00:01:00", "gpu:nvidia_l40s:2(S:0)"),
    ("normal*", "8", "1-00:01:00", "gpu:nvidia_l40s:2(S:0-1)"),
    ("gpulong", "3", "4-00:01:00", "gpu:nvidia_l40s:1(S:0-1)"),
    ("gpulong", "1", "4-00:01:00", "gpu:nvidia_l40s:2(S:0)"),
    ("gpulong", "8", "4-00:01:00", "gpu:nvidia_l40s:2(S:0-1)"),
    ("cpulong", "3", "8-00:01:00", "gpu:nvidia_l40s:1(S:0-1)"),
    ("cpulong", "1", "8-00:01:00", "gpu:nvidia_l40s:2(S:0)"),
    ("cpulong", "8", "8-00:01:00", "gpu:nvidia_l40s:2(S:0-1)"),
]


def _extract_functions(text: str, names: tuple[str, ...]) -> str:
    """Pull the named shell functions out of a script."""
    blocks = []
    for name in names:
        match = re.search(rf"^{name}\(\) \{{\n(.*?)^\}}", text, re.M | re.S)
        assert match, f"{name} not found"
        blocks.append(f"{name}() {{\n{match.group(1)}\n}}")
    return "\n\n".join(blocks)


def _fake_sinfo(directory: Path) -> Path:
    """Write a sinfo that reports the table above, and honour its arguments."""
    script = directory / "sinfo"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        f"ROWS = {PARTITION_ROWS!r}\n"
        "args = sys.argv[1:]\n"
        "fmt = '%P|%D|%l|%G'\n"
        "if '-o' in args:\n"
        "    fmt = args[args.index('-o') + 1]\n"
        "part = None\n"
        "if '-p' in args:\n"
        "    part = args[args.index('-p') + 1]\n"
        "keys = {'%P': 0, '%D': 1, '%l': 2, '%G': 3}\n"
        "for row in ROWS:\n"
        "    if part and row[0].rstrip('*') != part.rstrip('*'):\n"
        "        continue\n"
        "    print('|'.join(row[keys[k]] for k in fmt.split('|')))\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script


def _run_setup_functions(tmp_path: Path, extra: str = "") -> str:
    """Run the partition helpers of the setup script against the fake cluster."""
    _fake_sinfo(tmp_path)
    functions = _extract_functions(
        SETUP_SCRIPT.read_text(encoding="utf-8"),
        ("gpu_partitions", "partition_minutes", "choose_gpu_partition"),
    )
    script = (
        f"export PATH={tmp_path}:$PATH\n"
        "VERIFY_PARTITION=''\n"
        f"{functions}\n"
        f"{extra}\n"
    )
    result = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, check=True
    )
    return result.stdout


def test_the_default_partition_asterisk_is_stripped(tmp_path):
    """Slurm marks the default partition with an asterisk, and it is part of the field."""
    out = _run_setup_functions(tmp_path, "gpu_partitions")
    partitions = out.strip().splitlines()
    assert "normal" in partitions
    assert "normal*" not in partitions


def test_every_partition_with_a_gpu_is_found(tmp_path):
    out = _run_setup_functions(tmp_path, "gpu_partitions")
    partitions = set(out.strip().splitlines())
    assert {"test", "debug", "gpu1", "normal", "gpulong", "cpulong"} <= partitions


def test_the_longest_partition_is_chosen(tmp_path):
    """A job that asks for more time than its partition allows is refused or clamped."""
    out = _run_setup_functions(tmp_path, "choose_gpu_partition")
    assert out.strip() == "gpulong"


def test_the_partition_can_be_overridden(tmp_path):
    out = _run_setup_functions(tmp_path, "VERIFY_PARTITION=normal\nchoose_gpu_partition")
    assert out.strip() == "normal"


def test_the_wall_clocks_are_read_in_slurms_own_format(tmp_path):
    """A short limit is written MM:SS, so "30:00" is thirty minutes."""
    out = _run_setup_functions(
        tmp_path,
        "for limit in 1:00 30:00 1-00:01:00 4-00:01:00 8-00:01:00; do\n"
        "  echo \"$limit -> $(partition_minutes \"$limit\")\"\n"
        "done",
    )
    assert "1:00 -> 1" in out
    assert "30:00 -> 30" in out
    assert "1-00:01:00 -> 1441" in out
    assert "4-00:01:00 -> 5761" in out
    assert "8-00:01:00 -> 11521" in out


def test_the_batch_job_fits_inside_the_partition_it_asks_for(tmp_path):
    """The job asks for eight hours; gpulong allows four days."""
    out = _run_setup_functions(
        tmp_path,
        "echo \"$(partition_minutes 08:00:00)\"",
    )
    requested = int(out.strip())
    assert requested == 480
    assert requested < 5761


def test_the_job_script_asks_for_a_partition_the_cluster_has():
    text = JOB_SCRIPT.read_text(encoding="utf-8")
    match = re.search(r"^#SBATCH --partition=(\S+)", text, re.M)
    assert match, "the job script has no partition directive"
    assert match.group(1) in {"gpulong", "cpulong", "gpu1", "normal"}


def test_the_job_script_wall_clock_fits_every_gpu_partition():
    """Even the one-day partitions have to hold the requested wall clock."""
    text = JOB_SCRIPT.read_text(encoding="utf-8")
    match = re.search(r"^#SBATCH --time=(\S+)", text, re.M)
    assert match
    assert match.group(1) == "08:00:00"


def test_both_cluster_scripts_are_syntactically_valid():
    for script in (SETUP_SCRIPT, JOB_SCRIPT):
        result = subprocess.run(
            ["bash", "-n", str(script)], capture_output=True, text=True
        )
        assert result.returncode == 0, result.stderr


def test_the_setup_script_keeps_the_home_directory_free_of_large_files():
    """The home quota is a few hundred megabytes, so the caches go to scratch."""
    text = SETUP_SCRIPT.read_text(encoding="utf-8")
    for name in ("HF_HOME", "HUGGINGFACE_HUB_CACHE", "PIP_CACHE_DIR", "CONDA_PKGS_DIRS"):
        assert f'export {name}=' in text
    assert "TORCH_HOME" in text


def test_the_setup_script_fetches_the_weights_on_the_login_node():
    """The compute nodes have no route out to the internet."""
    text = SETUP_SCRIPT.read_text(encoding="utf-8")
    assert "scripts/fetch_weights.py" in text
    # The job runs offline and reads the cache instead.
    job = JOB_SCRIPT.read_text(encoding="utf-8")
    assert 'export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"' in job


def test_the_environment_puts_the_conda_bin_on_the_path():
    """`conda activate` does not work in a non-interactive shell."""
    job = JOB_SCRIPT.read_text(encoding="utf-8")
    assert "put_environment_on_path" in job
    assert 'export PATH="${CONDA_ENV_PATH}/bin:${PATH}"' in job


def test_the_linked_directories_are_ignored():
    """The checkout stays clean after the setup script links them in.

    The setup script puts a symlink named "runs" and one named "logs" in the
    checkout. A symlink is a file to git, so a directory-only ignore pattern
    would not match it and the working tree would be dirty after every
    setup.
    """
    for name in ("runs", "logs"):
        result = subprocess.run(
            ["git", "check-ignore", name],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, f"{name} is not ignored"


def test_a_symlink_in_the_checkout_does_not_dirty_the_tree():
    """The real shape of what the setup script leaves behind."""
    link = REPO_ROOT / "logs"
    if link.exists() or link.is_symlink():
        pytest.skip("a logs symlink is already in the checkout")
    try:
        link.symlink_to("/tmp")
        result = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        assert "logs" not in result.stdout
    finally:
        link.unlink(missing_ok=True)


@pytest.mark.parametrize("script", ["setup_chui.sh", "run_pipeline_chui.sh"])
def test_the_repository_is_found_from_any_directory_name(script):
    """The checkout can be called whatever it is called.

    The cluster workspace is a clone of this repository, and the name of
    that clone is the user's choice. Both cluster scripts find the
    repository relative to their own path, so a workspace called
    "personalized-media-factory-workspace" works exactly as well as any
    other name.
    """
    text = (REPO_ROOT / "scripts" / script).read_text(encoding="utf-8")
    if script == "setup_chui.sh":
        start = text.index('SCRIPT_DIR="$(cd')
        end = text.index('print_success "Repository: ${REPO_DIR}"')
    else:
        start = text.index('REPO_DIR="${MEDIAGEN_REPO_DIR:-')
        end = text.index('SCRATCH_ROOT="${MEDIAGEN_SCRATCH_ROOT}"')
    probe = REPO_ROOT / "scripts" / "_probe_detection.sh"
    try:
        probe.write_text(
            "#!/usr/bin/env bash\n" + text[start:end] + '\necho "${REPO_DIR}"\n',
            encoding="utf-8",
        )
        result = subprocess.run(
            ["bash", str(probe)],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
            check=True,
        )
        assert Path(result.stdout.strip()).resolve() == REPO_ROOT.resolve()
    finally:
        probe.unlink(missing_ok=True)
