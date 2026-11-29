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


#: The wall clock each partition allows, as scontrol reports it.
PARTITION_LIMITS = {
    "test": "1:00",
    "debug": "30:00",
    "gpu1": "1-00:01:00",
    "normal": "1-00:01:00",
    "gpulong": "4-00:01:00",
    "cpulong": "8-00:01:00",
}


def _extract_functions(text: str, names: tuple[str, ...]) -> str:
    """Pull the named shell functions out of a script."""
    blocks = []
    for name in names:
        match = re.search(rf"^{name}\(\) \{{\n(.*?)^\}}", text, re.M | re.S)
        assert match, f"{name} not found"
        blocks.append(f"{name}() {{\n{match.group(1)}\n}}")
    return "\n\n".join(blocks)


def _fake_sinfo(directory: Path) -> Path:
    """Write a sinfo that reports the table above, and honour its arguments.

    With FAKE_SINFO_TABLE set it behaves the way this cluster's sinfo does:
    it prints a header line above its rows, naming the columns rather than
    holding values, and it ignores the requested format. That is the shape
    that broke a check which read the first line of ``sinfo -o '%G'`` and
    got the word "GRES" back.
    """
    script = directory / "sinfo"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import os, sys\n"
        f"ROWS = {PARTITION_ROWS!r}\n"
        "args = sys.argv[1:]\n"
        "fmt = '%P|%D|%l|%G'\n"
        "table = bool(os.environ.get('FAKE_SINFO_TABLE'))\n"
        "if '-o' in args and not table:\n"
        "    fmt = args[args.index('-o') + 1]\n"
        "part = None\n"
        "if '-p' in args:\n"
        "    part = args[args.index('-p') + 1]\n"
        "keys = {'%P': 0, '%D': 1, '%l': 2, '%G': 3}\n"
        "if table:\n"
        "    print('PARTITION    nodes=NODES time=TIMELIMIT    GRES')\n"
        "for row in ROWS:\n"
        "    if part and row[0].rstrip('*') != part.rstrip('*'):\n"
        "        continue\n"
        "    if table:\n"
        "        print('%-12s %-12s %-16s %s' % (row[0], row[1], row[2], row[3]))\n"
        "    else:\n"
        "        print('|'.join(row[keys[k]] for k in fmt.split('|')))\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script


def _fake_scontrol(directory: Path) -> Path:
    """Write an scontrol that answers the way Slurm does, with name=value pairs."""
    script = directory / "scontrol"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        f"LIMITS = {PARTITION_LIMITS!r}\n"
        "args = sys.argv[1:]\n"
        "if 'show' not in args or 'partition' not in args:\n"
        "    raise SystemExit(1)\n"
        "name = args[args.index('partition') + 1]\n"
        "if name not in LIMITS:\n"
        "    raise SystemExit(1)\n"
        "print('PartitionName=%s' % name)\n"
        "print('   AllowAccounts=ALL AllowGroups=ALL AllowUsers=ALL')\n"
        "print('   MaxTime=%s MinNodes=0 Default=0 MaxNodes=UNLIMITED' % LIMITS[name])\n"
        "print('   State=UP TotalCPUs=768 TotalNodes=12')\n"
        "print('   Gres=gpu:nvidia_l40s:1(S:0-1)')\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script


def _run_setup_functions(tmp_path: Path, extra: str = "", table: bool = False) -> str:
    """Run the partition helpers of the setup script against the fake cluster."""
    _fake_sinfo(tmp_path)
    _fake_scontrol(tmp_path)
    functions = _extract_functions(
        SETUP_SCRIPT.read_text(encoding="utf-8"),
        (
            "gpu_partitions",
            "partition_minutes",
            "partition_limit",
            "choose_gpu_partition",
        ),
    )
    script = (
        f"export PATH={tmp_path}:$PATH\n"
        + ("export FAKE_SINFO_TABLE=1\n" if table else "")
        + "VERIFY_PARTITION=''\n"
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


def test_the_header_line_is_not_mistaken_for_a_partition(tmp_path):
    """This cluster's sinfo prints a header above its rows.

    The header names the columns rather than holding values, so a row read
    by position can be the header. A check that read the first line of
    "sinfo -o '%G'" read the word "GRES" and reported a partition with no
    GPU in it, for a job that had two L40S cards on it.
    """
    out = _run_setup_functions(tmp_path, "gpu_partitions", table=True)
    partitions = out.strip().splitlines()
    assert "gpulong" in partitions
    assert "PARTITION" not in partitions
    assert not any("TIMELIMIT" in p for p in partitions)


def test_the_partitions_are_found_in_the_table_format_too(tmp_path):
    """The same list, when sinfo answers in its own layout rather than pipes."""
    piped = set(_run_setup_functions(tmp_path, "gpu_partitions").split())
    tabled = set(_run_setup_functions(tmp_path, "gpu_partitions", table=True).split())
    assert piped == tabled
    assert "gpulong" in tabled


def test_the_partition_limit_is_read_from_scontrol(tmp_path):
    """scontrol answers with name=value pairs, which are unambiguous."""
    out = _run_setup_functions(tmp_path, "partition_limit gpulong")
    assert out.strip() == "4-00:01:00"


def test_the_partition_limit_is_not_the_header(tmp_path):
    """The header names the column, it does not hold the wall clock."""
    out = _run_setup_functions(tmp_path, "partition_limit gpulong", table=True)
    assert out.strip() == "4-00:01:00"
    assert "TIMELIMIT" not in out


def test_the_job_reads_the_partition_resources_from_scontrol(tmp_path):
    """sinfo's header is what broke the first version of this check."""
    job = JOB_SCRIPT.read_text(encoding="utf-8")
    assert 'scontrol show partition "${SLURM_JOB_PARTITION}"' in job
    # The comment explains what went wrong and names the command that caused
    # it, so the check is on the commands rather than on the whole file.
    commands = [
        line.strip()
        for line in job.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert not any("sinfo -o '%G'" in line for line in commands)


def test_the_resources_check_never_ends_the_run(tmp_path):
    """A job with two L40S cards on it must not be killed by a bad read.

    The authoritative answer to "is there a GPU here" is nvidia-smi, which
    has already run by that point. The partition check warns and moves on.
    """
    job = JOB_SCRIPT.read_text(encoding="utf-8")
    start = job.index("PARTITION_GRES=")
    end = job.index("# The partition the setup script chose", start)
    block = job[start:end]
    assert "exit" not in block
    assert "fail " not in block
    assert "log " in block


def test_nothing_points_the_reader_at_raw_sinfo_output():
    """The header must not come back through the documentation.

    The scripts read the cluster safely, but a reader who is told to run
    "sinfo -o '%P|%l|%G'" by hand sees the same header that ended a job,
    and may take the word "GRES" for a partition. Every pointer to the
    partition data therefore names scontrol, whose output has no header.
    """
    files = [
        REPO_ROOT / "docs" / "module-1-walkthrough.md",
        REPO_ROOT / "README.md",
        SETUP_SCRIPT,
        JOB_SCRIPT,
    ]
    pattern = re.compile(r"sinfo\s+-o\s+\"%?%P")
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert not pattern.search(text), f"{path.name} points at raw sinfo output"


def _weights_block() -> str:
    """Pull the weight step out of the setup script, as the shell sees it."""
    text = SETUP_SCRIPT.read_text(encoding="utf-8")
    start = text.index('if [ "${WITH_WEIGHTS}" = "1" ]; then')
    end = text.index("Step 9: checks and banner")
    return text[start:end]


def _run_weights_block(tmp_path: Path, check_status: int, fetch_statuses: list[int]) -> str:
    """Run the weight step with a stubbed fetcher.

    ``fetch_statuses`` is consumed one entry per attempt, so a transfer that
    dies on the first attempt and succeeds on the second can be described
    exactly.
    """
    stub = tmp_path / "python"
    counter = tmp_path / "attempts"
    counter.write_text("0", encoding="utf-8")
    statuses = " ".join(str(s) for s in fetch_statuses)
    stub.write_text(
        "#!/usr/bin/env bash\n"
        f'COUNTER="{counter}"\n'
        'if [[ "$*" == *--check-only* ]]; then\n'
        f"  exit {check_status}\n"
        "fi\n"
        'n=$(cat "$COUNTER")\n'
        'echo $((n + 1)) > "$COUNTER"\n'
        f"statuses=({statuses})\n"
        'last=$((${#statuses[@]} - 1))\n'
        'idx=${statuses[$n]:-${statuses[$last]}}\n'
        'echo "stub fetch attempt $((n + 1)) returning $idx"\n'
        'exit "$idx"\n',
        encoding="utf-8",
    )
    stub.chmod(0o755)

    script = (
        "set -uo pipefail\n"
        "WITH_WEIGHTS=1\n"
        "FETCH_ATTEMPTS=3\n"
        f'REPO_DIR="{tmp_path}"\n'
        f'ENV_FILE="{tmp_path}/chui_env.sh"\n'
        f'SCRATCH_ROOT="{tmp_path}"\n'
        "print_step()   { printf 'STEP   %s\\n' \"$*\"; }\n"
        "print_info()   { printf 'INFO   %s\\n' \"$*\"; }\n"
        "print_success(){ printf 'OK     %s\\n' \"$*\"; }\n"
        "print_error()  { printf 'ERROR  %s\\n' \"$*\" >&2; }\n"
        "print_warning(){ printf 'WARN   %s\\n' \"$*\"; }\n"
        "die()          { printf 'DIE    %s\\n' \"$*\" >&2; exit 1; }\n"
        f"{_weights_block()}\n"
    )
    result = subprocess.run(
        ["bash", "-c", script],
        capture_output=True,
        text=True,
        env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"},
    )
    return result.stdout + result.stderr


def test_a_broken_transfer_is_retried(tmp_path):
    """A transfer that dies part way is continued, not abandoned.

    The transfer of sixty gigabytes was cut by the cluster at two gigabytes
    out of nineteen on the first attempt. The Hub library keeps what it has
    already fetched, so the next attempt continues from there, and the setup
    has to try again instead of giving up on the machine.
    """
    out = _run_weights_block(tmp_path, check_status=4, fetch_statuses=[1, 1, 0])
    assert "the transfer was interrupted" in out
    assert "attempt 1 of 3" in out
    assert "The weights are in place" in out


def test_the_transfer_is_given_up_on_after_the_last_attempt(tmp_path):
    """Three attempts, then it stops and says what to run by hand."""
    out = _run_weights_block(tmp_path, check_status=4, fetch_statuses=[1, 1, 1])
    assert "The model weights could not be fetched" in out
    assert "nohup python scripts/fetch_weights.py" in out


def test_a_transfer_that_works_is_not_retried(tmp_path):
    """A good transfer is one attempt, and the loop does not add noise."""
    out = _run_weights_block(tmp_path, check_status=4, fetch_statuses=[0])
    assert "the transfer was interrupted" not in out
    assert "The weights are in place" in out


def test_the_cache_check_never_ends_the_run_on_a_question_it_cannot_answer():
    """A compute node cannot reach the Hub, so the check must not ask it.

    The check used to ask the Hub first and ended the job with "offline
    mode is enabled", on a job whose weights were in the cache. Only a cache
    that genuinely does not hold the weights ends a run now; every other
    answer warns and lets the stages report a missing file by name.
    """
    job = JOB_SCRIPT.read_text(encoding="utf-8")
    start = job.index("check_model_cache()")
    end = job.index("# The environment is checked", start)
    block = job[start:end]

    assert "--check-only" in block, "the job does not use the offline cache check"

    # The branch that handles a status that is neither 0 nor 4.
    tail = block[block.index('if [ "${status}" -ne 0 ]'):]
    assert "WARNING" in tail, "an unanswerable check does not warn"
    assert "fail " not in tail, "an unanswerable check ends the run"


def test_the_setup_script_tells_a_missing_cache_from_a_dead_hub():
    """Exit 4 is the normal state of a machine that has not fetched yet.

    The setup script used to read it as "the Hub cannot be reached", which
    stopped it before the download, so the weights were never fetched on a
    fresh machine and the job then failed on a cache that was empty.
    """
    setup = SETUP_SCRIPT.read_text(encoding="utf-8")
    start = setup.index("Checking whether the weights are already in the cache")
    end = setup.index("The weights are in place", start)
    block = setup[start:end]

    assert "4)" in block, "exit 4 is not handled as its own case"
    assert "the weights are not in the cache yet" in block
    # The Hub is probed by the download itself, which reports exit 3.
    assert "Exit 3 means the Hugging Face Hub cannot be reached" in block


def test_the_setup_banner_names_the_nodes_that_cannot_run_a_job():
    """The setup script prints the command that skips a broken node.

    The batch job writes a node down when it lands on one whose driver
    cannot see its own card. Knowing the node is one thing, and being told
    the command that leaves it out is the other.
    """
    setup = SETUP_SCRIPT.read_text(encoding="utf-8")
    start = setup.index("# The nodes whose driver could not see a card")
    end = setup.index("cat <<EOF", start)
    block = setup[start:end]

    scratch = Path("/tmp/mediagen_broken_nodes_test")
    scratch.mkdir(parents=True, exist_ok=True)
    (scratch / "broken_nodes").write_text("hpc-icolo-09\n", encoding="utf-8")
    try:
        runner = (
            "set -uo pipefail\n"
            f'SCRATCH_ROOT="{scratch}"\n'
            + block
            + 'printf "%s\\n" "${BROKEN_NODES_LINE}"\n'
        )
        result = subprocess.run(
            ["bash", "-c", runner],
            capture_output=True,
            text=True,
            check=True,
        )
        out = result.stdout
        assert "hpc-icolo-09" in out
        assert "--exclude=hpc-icolo-09" in out
    finally:
        (scratch / "broken_nodes").unlink(missing_ok=True)
        scratch.rmdir()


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


def test_the_switches_can_be_set_from_the_environment(tmp_path):
    """A variable the environment sets must not be overwritten by the script.

    The setup script says that every value can be overridden from the
    environment, and the switches used to break that promise: SKIP_GPU_CHECK
    was assigned to 0 outright, so "SKIP_GPU_CHECK=1 ./scripts/setup_chui.sh"
    was ignored without a word and the script still queued for a compute
    node. A flag that quietly does nothing is worse than one that is
    missing.
    """
    config = re.search(
        r"^RECREATE_ENV=.*?^RUN_TESTS=.*?$",
        SETUP_SCRIPT.read_text(encoding="utf-8"),
        re.M | re.S,
    )
    assert config, "the configuration block was not found"

    script = (
        config.group(0)
        + "\necho \"$RECREATE_ENV $SKIP_GPU_CHECK $RUN_TESTS\"\n"
    )
    for name, position in (("RECREATE_ENV", 0), ("SKIP_GPU_CHECK", 1), ("RUN_TESTS", 2)):
        result = subprocess.run(
            ["bash", "-c", script],
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, name: "1"},
        )
        assert result.stdout.split()[position] == "1", f"{name} was overwritten"


def test_the_switches_still_default_to_the_safe_value(tmp_path):
    """Without the environment, the safe defaults stand."""
    config = re.search(
        r"^RECREATE_ENV=.*?^RUN_TESTS=.*?$",
        SETUP_SCRIPT.read_text(encoding="utf-8"),
        re.M | re.S,
    )
    assert config
    result = subprocess.run(
        ["bash", "-c", config.group(0) + "\necho \"$RECREATE_ENV $SKIP_GPU_CHECK $RUN_TESTS\"\n"],
        capture_output=True,
        text=True,
        check=True,
        env={k: v for k, v in os.environ.items() if k not in
             {"RECREATE_ENV", "SKIP_GPU_CHECK", "RUN_TESTS"}},
    )
    assert result.stdout.split() == ["0", "0", "1"]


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
        body = text[start:end]
    else:
        # The batch script looks for the repository by the files it holds
        # rather than by the name of the directory, so the probe is the two
        # helpers and the assignment that uses them.
        body = (
            _extract_functions(text, ("is_repo_dir", "find_repo_dir"))
            + "\nREPO_DIR=\"$(find_repo_dir || true)\"\n"
        )
    probe = REPO_ROOT / "scripts" / "_probe_detection.sh"
    try:
        probe.write_text(
            "#!/usr/bin/env bash\n" + body + '\necho "${REPO_DIR}"\n',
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
