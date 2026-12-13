"""Tests for the Slurm job script.

The job script runs where Slurm puts it, not where it was written. Slurm
copies the batch script into its own spool directory and runs it from there,
so the path of the script is not the path of the checkout, and a script that
looks for the checkout by its own path finds the spool directory instead.

That is what ended job 63400 on the KENET cluster. The repository came out
empty, the job could not change into it, and the pipeline was handed a
records path of "/data/origins.csv" because the repository was part of the
path. The GPU was allocated, both L40S cards were reported, and the job
failed in its first minute on a path that had nothing to do with the model.

The two ways to know the checkout are the directory the job was submitted
from, which Slurm records, and the path the setup script writes into the
environment file, which the job reads. Both are tried here, and a candidate
is only accepted when it holds the files the pipeline actually reads.
"""

from __future__ import annotations

import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SETUP_SCRIPT = REPO_ROOT / "scripts" / "setup_chui.sh"
JOB_SCRIPT = REPO_ROOT / "scripts" / "run_pipeline_chui.sh"


def _extract_functions(text: str, names: tuple[str, ...]) -> str:
    """Pull the named shell functions out of a script."""
    blocks = []
    for name in names:
        match = re.search(rf"^{name}\(\) \{{\n(.*?)^\}}", text, re.M | re.S)
        assert match, f"{name} not found"
        blocks.append(f"{name}() {{\n{match.group(1)}\n}}")
    return "\n\n".join(blocks)


def _make_repo(directory: Path) -> Path:
    """Make a directory that looks like the checkout."""
    repo = directory / "personalized-media-factory-workspace"
    (repo / "data").mkdir(parents=True)
    (repo / "scripts").mkdir(parents=True)
    (repo / "data" / "origins.csv").write_text("id,origin\n", encoding="utf-8")
    (repo / "scripts" / "run_pipeline_chui.sh").write_text("#!/bin/bash\n", encoding="utf-8")
    return repo


def _run_find_repo_dir(tmp_path: Path, env: dict[str, str], script_path: str) -> str:
    """Run the repository lookup of the job script under the given environment."""
    functions = _extract_functions(
        JOB_SCRIPT.read_text(encoding="utf-8"),
        ("is_repo_dir", "find_repo_dir"),
    )
    script = (
        "set -uo pipefail\n"
        f'SCRIPT_PATH="{script_path}"\n'
        + "".join(f'export {k}="{v}"\n' for k, v in env.items())
        + functions
        + "\nfind_repo_dir || echo \"NOT FOUND\"\n"
    )
    result = subprocess.run(
        ["bash", "-c", script],
        capture_output=True,
        text=True,
        env={**os.environ, "PATH": os.environ.get("PATH", "")},
    )
    return result.stdout.strip()


def _run_gpu_check(tmp_path: Path, nvidia_smi_output: str, **extra: str) -> tuple[int, str]:
    """Run the GPU check of the job script against a fake nvidia-smi."""
    stub = tmp_path / "nvidia-smi"
    stub.write_text(
        "#!/usr/bin/env bash\n"
        f"cat <<'EOF'\n{nvidia_smi_output}\nEOF\n",
        encoding="utf-8",
    )
    stub.chmod(0o755)

    job = JOB_SCRIPT.read_text(encoding="utf-8")
    start = job.index("# The nodes whose driver could not see a card")
    end = job.index("# The resources of the partition this job landed on.", start)
    block = job[start:end]

    runner = (
        "set -uo pipefail\n"
        f'export PATH="{tmp_path}:$PATH"\n'
        'export SLURM_JOB_NODELIST="hpc-icolo-09"\n'
        f'export SCRATCH_ROOT="{tmp_path}"\n'
        f'export REPO_DIR="{tmp_path}"\n'
        + "".join(f'export {k}="{v}"\n' for k, v in extra.items())
        + "log()  { printf '%s [pipeline] %s\\n' \"$*\"; }\n"
        "fail() { printf '%s [pipeline] ERROR: %s\\n' \"$*\" >&2; }\n"
        + block
        + '\necho "REACHED THE END"\n'
    )
    result = subprocess.run(["bash", "-c", runner], capture_output=True, text=True)
    return result.returncode, result.stdout + result.stderr


def _fake_sbatch(directory: Path) -> Path:
    """A sbatch that records how it was called instead of submitting."""
    record = directory / "sbatch_calls.txt"
    script = directory / "sbatch"
    script.write_text(
        "#!/usr/bin/env bash\n"
        f'printf "%s\\n" "$*" >> "{record}"\n'
        'echo "Submitted batch job 99999"\n',
        encoding="utf-8",
    )
    script.chmod(0o755)
    return record


def test_a_node_with_a_gpu_passes_the_check(tmp_path):
    """The ordinary case: the node has the cards, so the run goes on."""
    code, out = _run_gpu_check(
        tmp_path,
        "NVIDIA L40S, 46068 MiB\nNVIDIA L40S, 46068 MiB",
    )
    assert code == 0
    assert "REACHED THE END" in out
    assert "no usable GPU" not in out


def test_a_node_with_no_visible_device_ends_the_run_there(tmp_path):
    """A node whose driver sees no card cannot run a single stage.

    The job that found this out was a job on a node called hpc-icolo-09,
    which reported no devices to nvidia-smi and then reported a CUDA
    initialization error to PyTorch a minute and a half later, inside the
    first stage. The run has to end where the answer is, with the name of
    the node and the command that skips it.
    """
    code, out = _run_gpu_check(tmp_path, "No devices were found")
    assert code == 1
    assert "REACHED THE END" not in out
    assert "no usable GPU" in out
    assert "hpc-icolo-09" in out
    assert "--exclude=hpc-icolo-09" in out


def test_a_broken_driver_ends_the_run_there(tmp_path):
    """A driver that cannot be initialised is the same situation."""
    code, out = _run_gpu_check(
        tmp_path,
        "Failed to initialize NVML: Driver/library version mismatch",
    )
    assert code == 1
    assert "REACHED THE END" not in out
    assert "no usable GPU" in out


def test_the_failure_reports_what_the_allocation_said(tmp_path):
    """A card Slurm counted and a card the driver cannot open look alike.

    The three lines that say what the allocation was, what the environment
    said and what the node exposed are what tells them apart, and they are
    the evidence a cluster administrator needs.
    """
    code, out = _run_gpu_check(
        tmp_path,
        "No devices were found",
        CUDA_VISIBLE_DEVICES="0",
        SLURM_JOB_GRES="gpu:1",
    )
    assert code == 1
    assert "CUDA_VISIBLE_DEVICES: 0" in out
    assert "Slurm allocation: gpu:1" in out
    assert "device nodes:" in out


def test_the_job_submits_itself_again_without_the_broken_node(tmp_path):
    """A broken node stays in the pool, so the job leaves it out next time.

    Otherwise every submission has to be told about the broken node by
    hand, and the job that tells it is the one that has already died.
    """
    record = _fake_sbatch(tmp_path)
    code, out = _run_gpu_check(tmp_path, "No devices were found")
    assert code == 0, out
    assert "Submitted batch job 99999" in out
    calls = record.read_text(encoding="utf-8")
    assert "--exclude=hpc-icolo-09" in calls
    assert "RESUBMIT_ATTEMPT=2" in calls


def test_the_broken_node_is_remembered_for_the_next_submission(tmp_path):
    """The list of broken nodes is kept, so a second failure excludes both."""
    record = _fake_sbatch(tmp_path)
    broken = tmp_path / "broken_nodes"
    broken.write_text("hpc-icolo-07\n", encoding="utf-8")
    code, out = _run_gpu_check(tmp_path, "No devices were found")
    assert code == 0, out
    calls = record.read_text(encoding="utf-8")
    assert "hpc-icolo-07" in calls
    assert "hpc-icolo-09" in calls


def test_the_resubmission_is_capped(tmp_path):
    """A cluster where nothing works stops trying."""
    record = _fake_sbatch(tmp_path)
    code, out = _run_gpu_check(
        tmp_path,
        "No devices were found",
        RESUBMIT_ATTEMPT="3",
        RESUBMIT_ATTEMPTS="3",
    )
    assert code == 1, out
    assert not record.exists() or record.read_text(encoding="utf-8") == ""
    assert "--exclude=hpc-icolo-09" in out


def test_each_stage_log_carries_the_job_id(tmp_path):
    """A job that is submitted again must not overwrite the log before it.

    The run that produced the assets is the evidence of what the run cost
    and how long it took. A later job that finds the assets already on disk
    and says so is not that evidence, and it used to replace it.
    """
    job = JOB_SCRIPT.read_text(encoding="utf-8")
    assert "stage_${stage}_${SLURM_JOB_ID:-norun}.log" in job


def test_the_job_finds_the_repository_from_the_submit_directory(tmp_path):
    """Slurm records the directory the job was submitted from.

    This is the case that matters: the job is submitted from the checkout,
    so the submit directory is the checkout.
    """
    repo = _make_repo(tmp_path)
    spool = tmp_path / "spool"
    spool.mkdir()
    out = _run_find_repo_dir(
        tmp_path,
        {"SLURM_SUBMIT_DIR": str(repo)},
        str(spool / "slurm_script"),
    )
    assert out == str(repo.resolve())


def test_the_job_finds_the_repository_from_the_environment_file(tmp_path):
    """The setup script writes the path of the checkout into the env file.

    The job reads that file itself, so the path is there even when the
    shell that submitted the job never sourced it.
    """
    repo = _make_repo(tmp_path)
    spool = tmp_path / "spool"
    spool.mkdir()
    out = _run_find_repo_dir(
        tmp_path,
        {"MEDIAGEN_REPO_DIR": str(repo)},
        str(spool / "slurm_script"),
    )
    assert out == str(repo.resolve())


def test_the_job_does_not_take_the_slurm_spool_directory(tmp_path):
    """The spool directory is where the script is, not where the code is.

    Accepting it would give the job a repository with nothing in it, which
    is the failure that ended the run.
    """
    repo = _make_repo(tmp_path)
    spool = tmp_path / "spool"
    spool.mkdir()
    out = _run_find_repo_dir(
        tmp_path,
        {"SLURM_SUBMIT_DIR": str(repo)},
        str(spool / "slurm_script"),
    )
    assert out != str(spool)
    assert "data" not in out.split("/")[-1:]


def test_the_job_fails_with_a_clear_message_when_the_repository_is_missing(tmp_path):
    """No candidate is the repository, and the message says what to do."""
    job = JOB_SCRIPT.read_text(encoding="utf-8")
    assert "the repository could not be found" in job
    assert "sbatch scripts/run_pipeline_chui.sh" in job


def test_the_repository_is_found_after_the_environment_file_is_read():
    """The order matters, and getting it wrong is the bug.

    The environment file holds MEDIAGEN_REPO_DIR. If the repository is
    resolved before that file is read, the path the setup script wrote is
    never used and the job falls back to looking at itself.
    """
    job = JOB_SCRIPT.read_text(encoding="utf-8")
    sourced = job.index('. "${ENV_FILE}"')
    resolved = job.index("REPO_DIR=\"$(find_repo_dir")
    assert sourced < resolved, (
        "the repository is resolved before the environment file is read"
    )


def test_the_job_no_longer_derives_the_repository_from_its_own_path():
    """The old way of finding the checkout cannot work under Slurm."""
    job = JOB_SCRIPT.read_text(encoding="utf-8")
    assert "SCRIPT_PATH%/scripts/run_pipeline_chui.sh" not in job


def _run_queue_seconds(
    tmp_path: Path,
    submit_time: str,
    start_time: str,
    sacct_submit: str = "",
) -> str:
    """Run the queue time calculation against a fake scontrol.

    The fake sacct, when one is asked for, answers with the stamp the
    accounting database of this cluster keeps.
    """
    script = tmp_path / "scontrol"
    script.write_text(
        "#!/usr/bin/env bash\n"
        f"echo 'JobId=63400 SubmitTime={submit_time} JobState=RUNNING'\n",
        encoding="utf-8",
    )
    script.chmod(0o755)

    if sacct_submit:
        accounting = tmp_path / "sacct"
        accounting.write_text(
            "#!/usr/bin/env bash\n"
            f"echo '{sacct_submit}'\n",
            encoding="utf-8",
        )
        accounting.chmod(0o755)

    functions = _extract_functions(
        JOB_SCRIPT.read_text(encoding="utf-8"),
        ("queue_seconds", "submit_time", "submit_time_from_accounting"),
    )
    runner = (
        "set -uo pipefail\n"
        f'export PATH="{tmp_path}:$PATH"\n'
        'export SLURM_JOB_ID="63400"\n'
        f'export SLURM_JOB_START_TIME="{start_time}"\n'
        "export TZ=UTC\n"
        + functions
        + "\nqueue_seconds || echo \"NOT REPORTED\"\n"
    )
    result = subprocess.run(
        ["bash", "-c", runner],
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def test_the_queue_time_is_reported_when_it_is_a_real_number(tmp_path):
    """A wait of ninety seconds is worth reporting."""
    out = _run_queue_seconds(tmp_path, submit_time="1795935000", start_time="1795935090")
    assert out == "90"


def test_the_queue_time_is_taken_from_the_accounting_when_the_metadata_has_none(
    tmp_path,
):
    """This cluster answers a submit time of zero, and sacct keeps the real one.

    The run of 29 November 2026 waited four hours and thirty-nine minutes for
    its node, and the job could not report it because the metadata it reads
    says the job was submitted at the epoch. The accounting database has the
    submit time, so the wait is now reported instead of being lost.
    """
    submitted = "2026-11-29T11:25:10"
    started = "2026-11-29T16:04:52"
    # The stamps are read in UTC, because the shell below is given TZ=UTC
    # and the expectation has to be the one that shell arrives at. A naive
    # timestamp would be read in the timezone of the machine that runs the
    # test, and the same test passed in one country and failed in another.
    expected = int(
        (
            datetime.fromisoformat(started).replace(tzinfo=timezone.utc)
            - datetime.fromisoformat(submitted).replace(tzinfo=timezone.utc)
        ).total_seconds()
    )
    start_epoch = int(
        datetime.fromisoformat(started).replace(tzinfo=timezone.utc).timestamp()
    )
    out = _run_queue_seconds(
        tmp_path,
        submit_time="0",
        start_time=str(start_epoch),
        sacct_submit=submitted,
    )
    assert out == str(expected)
    assert out == "16782"


def test_the_queue_time_is_not_reported_when_the_cluster_answers_zero(tmp_path):
    """A submit time of zero gives the epoch as the difference.

    That is what this cluster answered, and it was reported as a wait of
    fifty-seven years, which is worse than saying nothing.
    """
    out = _run_queue_seconds(tmp_path, submit_time="0", start_time="1795935205")
    assert out == "NOT REPORTED"


def test_the_queue_time_is_not_reported_when_the_difference_is_negative(tmp_path):
    """A clock that disagrees with itself is not worth reporting."""
    out = _run_queue_seconds(tmp_path, submit_time="1795936000", start_time="1795935205")
    assert out == "NOT REPORTED"


def test_the_queue_time_is_not_reported_when_it_is_absurdly_large(tmp_path):
    """A wait of more than thirty days is a broken number, not a wait."""
    out = _run_queue_seconds(tmp_path, submit_time="1", start_time="1795935205")
    assert out == "NOT REPORTED"
