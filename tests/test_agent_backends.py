"""Tests for the backends of the agent, and for the command that runs it.

The agent needs a language model and a GPU, and neither is in this
repository. What is in here is the part that decides the answers: the
rules the tools enforce, the gate in front of the video, the cost
arithmetic and the counting of the tool calls. Those are plain code, and
they are what the six Module 2 questions are measured on.

This file holds the parts that talk to the outside world: the Slurm
commands of the cluster backend, the HTTP protocol of the endpoint, and
the request format of the GPU jobs. They are tested with fakes, so that a
test never submits a job and never starts a server that stays behind.
"""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from mediagen import cli
from mediagen.agent.cluster import (
    H100_SPOT_PRICE_PER_HOUR,
    L40S_PRICE_PER_HOUR,
    ClusterBackend,
    parse_elapsed,
)
from mediagen.agent.jobs import run_request
from mediagen.agent.runner import run_q3
from mediagen.agent.server import make_handler, write_endpoint_file

REPO_ROOT = Path(__file__).resolve().parents[1]
COURSE_REFERENCE = REPO_ROOT / "data" / "reference_runs" / "course_module2_2026-11-30.json"


class FakeShell:
    """The cluster commands, answered from a script.

    Nothing is run and nothing is submitted: the commands are recorded, so
    a test can say what the backend would have done on the cluster.
    """

    def __init__(self, answers: dict[str, str] | None = None) -> None:
        self.commands: list[str] = []
        self.answers = answers or {}

    def __call__(self, command: str, check: bool = True) -> str:
        self.commands.append(command)
        for needle, answer in self.answers.items():
            if needle in command:
                return answer
        return ""


def _backend(shell: FakeShell, **kwargs) -> ClusterBackend:
    backend = ClusterBackend(
        ssh_target=None,
        scratch_root="/scratch/lustre/users/tester/mediafactory",
        repo_dir="/repo",
        run_id="run-1",
        **kwargs,
    )
    backend._shell = shell
    return backend


# --------------------------------------------------------------------------
# The Slurm elapsed time
# --------------------------------------------------------------------------
def test_an_elapsed_time_is_read_in_the_forms_slurm_writes():
    """Slurm writes it as HH:MM:SS, as D-HH:MM:SS and as MM:SS."""
    assert parse_elapsed("00:03:30") == 210
    assert parse_elapsed("03:30") == 210
    assert parse_elapsed("1-00:00:01") == 86401
    assert parse_elapsed("00:00:00") == 0
    assert parse_elapsed("") is None
    assert parse_elapsed("Unknown") is None


# --------------------------------------------------------------------------
# The cluster backend
# --------------------------------------------------------------------------
def test_the_backend_submits_one_slurm_job_for_the_endpoint():
    """The endpoint is a Slurm job, in the mode the script knows."""
    shell = FakeShell({"sbatch": "63600;cluster"})
    backend = _backend(shell)
    job_id = backend._submit(
        "scripts/run_agent_job_chui.sh",
        {"RUN_ID": "run-1", "MEDIAGEN_AGENT_MODE": "endpoint"},
    )
    assert job_id == "63600"
    command = shell.commands[0]
    assert command.startswith("sbatch --parsable")
    assert "--export=ALL,RUN_ID=run-1,MEDIAGEN_AGENT_MODE=endpoint" in command
    assert command.endswith("/repo/scripts/run_agent_job_chui.sh")


def test_the_backend_submits_a_job_for_the_keyframe_options():
    """The options are one job, with the request in it."""
    shell = FakeShell({"sbatch": "63601;cluster"})
    backend = _backend(shell)
    job_id = backend._submit(
        "scripts/run_agent_job_chui.sh",
        {
            "RUN_ID": "run-1",
            "MEDIAGEN_AGENT_MODE": "images",
            "REQUEST": "/scratch/run-1/images-1/request.json",
        },
    )
    assert job_id == "63601"
    assert "MEDIAGEN_AGENT_MODE=images" in shell.commands[0]


def test_the_job_id_is_read_from_either_form_of_the_output():
    """Slurm prints the job id in two ways, and both are read."""
    forms = (
        ("63600;cluster", "63600"),
        ("Submitted batch job 63601", "63601"),
    )
    for output, expected in forms:
        shell = FakeShell({"sbatch": output})
        backend = _backend(shell)
        job_id = backend._submit("scripts/run_agent_job_chui.sh", {"RUN_ID": "run-1"})
        assert job_id == expected, output


def test_a_request_is_written_as_base64():
    """A request has quotes and newlines in it, and a shell would take them."""
    shell = FakeShell()
    backend = _backend(shell)
    backend._write_file("/scratch/run-1/request.json", json.dumps({"prompts": ["a"]}))
    command = shell.commands[0]
    assert "base64 -d" in command
    assert '"prompts"' not in command


def test_the_seconds_of_a_job_come_from_the_accounting_database():
    """The accounting database counts the whole run of the job."""
    shell = FakeShell({"sacct": "00:03:30"})
    backend = _backend(shell)
    assert backend._elapsed("63600", 1.0) == 210


def test_the_seconds_fall_back_to_what_the_job_measured():
    """A cluster without an accounting database still has the job's own number."""
    shell = FakeShell({"sacct": "Unknown"})
    backend = _backend(shell)
    assert backend._elapsed("63600", 123.0) == 123.0


def test_a_cluster_run_is_costed_at_the_price_of_a_comparable_gpu():
    """A cluster does not bill, so the price is the published rate of the GPU."""
    backend = _backend(FakeShell())
    assert backend.price_per_hour == L40S_PRICE_PER_HOUR
    assert L40S_PRICE_PER_HOUR < H100_SPOT_PRICE_PER_HOUR


# --------------------------------------------------------------------------
# The endpoint
# --------------------------------------------------------------------------
class StubServer:
    """The server without the GPU.

    The handler only needs three things from it: how many images it made,
    whether the model is loaded, and a way to make an image.
    """

    def __init__(self) -> None:
        self.made = 0
        self.pipe = object()

    def generate(self, prompt: str, seed=None):
        self.made += 1
        return f"/scratch/run-1/image-{self.made}.png", 1.5


def _serving(stub: StubServer):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(stub))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def test_the_endpoint_answers_a_request_for_an_image():
    """One image in, one path out."""
    stub = StubServer()
    httpd, base = _serving(stub)
    try:
        request = urllib.request.Request(
            f"{base}/image",
            data=json.dumps({"prompt": "a red bicycle"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            body = json.loads(response.read().decode("utf-8"))
        assert body["path"].endswith("image-1.png")
        assert body["seconds"] == 1.5
        assert stub.made == 1
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_the_endpoint_refuses_a_request_without_a_prompt():
    """An empty prompt is a mistake, and it does not start a generation."""
    stub = StubServer()
    httpd, base = _serving(stub)
    try:
        request = urllib.request.Request(
            f"{base}/image",
            data=json.dumps({"prompt": "  "}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request, timeout=5)
        assert error.value.code == 400
        assert stub.made == 0
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_the_endpoint_says_where_it_is():
    """The file the agent waits for says where the endpoint is."""
    out = REPO_ROOT / "data" / "course_fixtures"
    path = write_endpoint_file(out, 8123)
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        assert document["port"] == 8123
        assert document["model"] == "sana"
        assert document["host"]
    finally:
        path.unlink(missing_ok=True)


# --------------------------------------------------------------------------
# The GPU jobs
# --------------------------------------------------------------------------
def test_a_request_of_an_unknown_kind_is_refused():
    """The job knows two kinds, and it says so."""
    with pytest.raises(ValueError):
        run_request({"kind": "something else"})


def test_the_course_numbers_are_the_numbers_the_course_published():
    """The reference run is the course's, and the arithmetic is checked."""
    document = json.loads(COURSE_REFERENCE.read_text(encoding="utf-8"))
    price = document["price_per_hour"]
    endpoint = document["endpoint"]
    job = document["job"]

    assert endpoint["seconds"] / 3600 * price == pytest.approx(endpoint["usd"], abs=0.001)
    assert job["seconds"] / 3600 * price == pytest.approx(job["usd"], abs=0.001)
    assert job["usd"] / job["images"] == pytest.approx(job["usd_per_image"], abs=0.0001)
    assert job["usd_per_image"] == pytest.approx(0.03, abs=0.001)
    assert job["images"] == 4


def test_the_cost_of_an_image_is_computed_at_the_price_of_the_gpu():
    """The price is the one of the GPU that ran the job."""
    import asyncio

    answer = asyncio.run(run_q3(210.0, 4, H100_SPOT_PRICE_PER_HOUR))
    assert answer.answer == "$0.030"
    assert any("210 s" in item for item in answer.evidence)


# --------------------------------------------------------------------------
# The command
# --------------------------------------------------------------------------
def test_the_agent_command_takes_the_questions_it_is_asked_for():
    """The command line is the one the homework's questions need."""
    args = cli.build_parser().parse_args(["agent", "--questions", "4,5,6"])
    assert args.questions == "4,5,6"
    assert args.backend == "replay"
    assert args.judge_model


def test_the_agent_command_says_what_is_missing_when_there_is_no_key():
    """The key is never in the repository, so its absence has to be clear."""
    import os

    environment = dict(os.environ)
    environment.pop("MEDIAGEN_LLM_API_KEY", None)
    environment.pop("NEBIUS_API_KEY", None)
    old = os.environ.copy()
    os.environ.clear()
    os.environ.update(environment)
    try:
        with pytest.raises(SystemExit) as error:
            cli.main(["agent", "--questions", "1"])
    finally:
        os.environ.clear()
        os.environ.update(old)
    assert "MEDIAGEN_LLM_API_KEY" in str(error.value)
