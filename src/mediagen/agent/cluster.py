"""The cluster backend: a Slurm job is the GPU.

The course gives an agent two ways to get a GPU: an Endpoint that it starts
and stops, and a Job that stops by itself. A shared cluster has the same two
shapes:

- an Endpoint is a Slurm job that loads the model and waits for requests.
  It is what scripts/run_agent_endpoint_chui.sh starts, and what
  mediagen.agent.server serves.
- a Job is a Slurm job that makes its images and ends. It is what
  scripts/run_agent_batch_chui.sh runs.

The agent does not know which one it is talking to: both are behind the
same four methods.

Where the agent runs
--------------------
The agent runs on the login node of the cluster. The login node can reach
the compute node, and both can see the same scratch filesystem, so an image
made on the node is a file the agent can read without copying it.

The commands are run over SSH when MEDIAGEN_CLUSTER_SSH names a host, and
run directly otherwise. Over SSH the images are copied back to the machine
the agent runs on, and the video job is given the path of the keyframe on
the cluster, which is where the keyframe was made.

The settings, and what they mean:

    MEDIAGEN_CLUSTER_SSH        the host to run the commands on; empty
                                means the cluster is the local machine
    MEDIAGEN_CLUSTER_SCRATCH    the scratch root of the cluster
    MEDIAGEN_CLUSTER_REPO       the checkout on the cluster
    MEDIAGEN_CLUSTER_PARTITION  the partition the jobs are submitted to
    MEDIAGEN_CLUSTER_PRICE      the price of the GPU per hour, in USD

The price is the published price of a comparable GPU in AI Cloud, and it is
an estimate: a shared cluster does not bill at all, so there is no invoice
to take the number from.
"""

from __future__ import annotations

import base64
import json
import os
import shlex
import subprocess
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

#: The price of an L40S on demand in AI Cloud, the published rate of the GPU
#: this backend runs on. It is an estimate, not an invoice.
L40S_PRICE_PER_HOUR = 1.35

#: The price of an H100 spot GPU, the one the homework's cost formula names.
H100_SPOT_PRICE_PER_HOUR = 2.07


def default_scratch_root() -> str:
    """The scratch root of the cluster, the way the setup script finds it."""
    if os.environ.get("MEDIAGEN_SCRATCH_ROOT"):
        return os.environ["MEDIAGEN_SCRATCH_ROOT"]
    home = os.path.expanduser("~")
    if os.path.isdir(os.path.join(home, "scratch")):
        return os.path.join(home, "scratch", "mediafactory")
    user = os.environ.get("USER") or "user"
    return f"/scratch/lustre/users/{user}/mediafactory"


def parse_elapsed(text: str) -> float | None:
    """The seconds in a Slurm elapsed time, or None if there is no number.

    Slurm writes it as HH:MM:SS, or as D-HH:MM:SS when the job ran for more
    than a day, and as MM:SS when it ran for less than an hour.
    """
    value = text.strip().split()[0] if text.strip() else ""
    if not value or value in {"Unknown", "N/A"}:
        return None
    days = 0
    if "-" in value:
        head, _, value = value.partition("-")
        try:
            days = int(head)
        except ValueError:
            return None
    parts = value.split(":")
    if len(parts) == 3:
        hours, minutes, seconds = parts
    elif len(parts) == 2:
        hours, minutes, seconds = "0", parts[0], parts[1]
    else:
        return None
    try:
        return days * 86400 + int(hours) * 3600 + int(minutes) * 60 + int(float(seconds))
    except ValueError:
        return None


class ClusterBackend:
    """A GPU that is a Slurm job."""

    name = "cluster"

    def __init__(
        self,
        ssh_target: str | None = None,
        scratch_root: str | None = None,
        repo_dir: str | None = None,
        run_id: str | None = None,
        partition: str | None = None,
        price_per_hour: float | None = None,
        timeout_s: float = 7200.0,
    ) -> None:
        self.ssh_target = ssh_target or os.environ.get("MEDIAGEN_CLUSTER_SSH") or None
        self.scratch_root = (
            scratch_root or os.environ.get("MEDIAGEN_CLUSTER_SCRATCH") or default_scratch_root()
        )
        self.repo_dir = (
            repo_dir
            or os.environ.get("MEDIAGEN_CLUSTER_REPO")
            or str(Path(__file__).resolve().parents[3])
        )
        self.partition = partition or os.environ.get("MEDIAGEN_CLUSTER_PARTITION") or "gpulong"
        if price_per_hour is None:
            price_per_hour = float(
                os.environ.get("MEDIAGEN_CLUSTER_PRICE", str(L40S_PRICE_PER_HOUR))
            )
        self.price_per_hour = price_per_hour
        self.timeout_s = timeout_s
        self.run_id = run_id or "agent-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        #: The seconds the last GPU job was held for. This is the number the
        #: cost of a job is computed from.
        self.last_job_seconds = 0.0
        self.endpoint: dict[str, Any] | None = None
        self.jobs: list[str] = []
        self.batches = 0
        self.videos = 0
        #: Where the images that were made on the cluster are, when the agent
        #: runs somewhere else.
        self.local_paths: dict[str, str] = {}

    # -- the cluster --------------------------------------------------------
    def _shell(self, command: str, check: bool = True) -> str:
        """Run a command on the cluster and return what it printed."""
        if self.ssh_target:
            argv = ["ssh", "-o", "BatchMode=yes", self.ssh_target, command]
        else:
            argv = ["bash", "-c", command]
        result = subprocess.run(argv, capture_output=True, text=True, check=False)
        if check and result.returncode != 0:
            raise RuntimeError(
                f"the command failed on the cluster: {command}" + chr(10) + result.stderr.strip()
            )
        return result.stdout

    def _read_file(self, path: str) -> str | None:
        """The contents of a file on the cluster, or None if it is not there."""
        out = self._shell(f"cat {shlex.quote(path)} 2>/dev/null", check=False)
        return out if out.strip() else None

    def _write_file(self, path: str, text: str) -> None:
        """Write a file on the cluster.

        The content is sent as base64, because a request has quotes and
        newlines in it and a shell would take them for its own.
        """
        payload = base64.b64encode(text.encode("utf-8")).decode("ascii")
        self._shell(
            f"mkdir -p $(dirname {shlex.quote(path)}) && "
            f"echo {shlex.quote(payload)} | base64 -d > {shlex.quote(path)}"
        )

    def _submit(self, script: str, env: dict[str, str]) -> str:
        """Submit a Slurm job and return its id."""
        exports = ",".join(f"{key}={value}" for key, value in env.items())
        command = (
            f"sbatch --parsable --partition={shlex.quote(self.partition)} "
            f"--export=ALL,{exports} {shlex.quote(self.repo_dir)}/{script}"
        )
        output = self._shell(command).strip()
        # Slurm prints "Submitted batch job 63600", and with --parsable it
        # prints "63600;cluster". The first number in either is the job.
        job_id = ""
        for token in output.replace(";", " ").split():
            if token.isdigit():
                job_id = token
                break
        if not job_id:
            raise RuntimeError(f"sbatch did not return a job id: {output!r}")
        return job_id

    def _job_running(self, job_id: str) -> bool:
        """Whether the job is still in the queue."""
        out = self._shell(f"squeue -h -j {job_id} -o %j", check=False).strip()
        return bool(out)

    def _elapsed(self, job_id: str, fallback: float) -> float:
        """The seconds the job ran, from the accounting database.

        The accounting database is the honest answer, because it counts the
        whole run of the job and not only the part the job measured itself.
        """
        out = self._shell(
            f"sacct -j {job_id} --noheader --format=Elapsed", check=False
        )
        seconds = parse_elapsed(out)
        return seconds if seconds is not None else fallback

    def _wait_for_file(self, path: str, timeout_s: float | None = None) -> str:
        """Wait for a file to appear on the cluster and return it."""
        deadline = time.monotonic() + (timeout_s or self.timeout_s)
        while time.monotonic() < deadline:
            content = self._read_file(path)
            if content is not None:
                return content
            time.sleep(10)
        raise TimeoutError(f"{path} did not appear in {timeout_s or self.timeout_s} s")

    def _wait_for_job(self, job_id: str, result: str, timeout_s: float | None = None) -> str:
        """Wait for a job to write its result, and return the result."""
        deadline = time.monotonic() + (timeout_s or self.timeout_s)
        grace = 0
        while time.monotonic() < deadline:
            content = self._read_file(result)
            if content is not None:
                return content
            if not self._job_running(job_id):
                # The job is gone. The file may still be on its way, so it
                # is looked for once more before the job is called a failure.
                grace += 1
                if grace > 2:
                    raise RuntimeError(f"the job {job_id} ended without writing {result}")
                time.sleep(10)
                continue
            time.sleep(10)
        raise TimeoutError(f"the job {job_id} did not finish in {timeout_s or self.timeout_s} s")

    def _run_dir(self, name: str = "") -> str:
        """A directory of this run on the cluster."""
        base = f"{self.scratch_root}/agent/{self.run_id}"
        return f"{base}/{name}" if name else base

    # -- the GPU ------------------------------------------------------------
    def start_endpoint(self, model: str) -> str:
        """Start a Slurm job that holds the GPU open, and wait for it."""
        run_dir = self._run_dir()
        self._shell(f"mkdir -p {shlex.quote(run_dir)}")
        job_id = self._submit(
            "scripts/run_agent_job_chui.sh",
            {"RUN_ID": self.run_id, "MEDIAGEN_AGENT_MODE": "endpoint"},
        )
        self.jobs.append(job_id)
        content = self._wait_for_file(f"{run_dir}/endpoint.json")
        self.endpoint = json.loads(content)
        self.endpoint["job_id"] = job_id
        return (
            f"The {model} endpoint is ready on "
            f"{self.endpoint.get('ip') or self.endpoint.get('host')}:{self.endpoint['port']} "
            f"(job {job_id})"
        )

    def stop_endpoint(self, model: str) -> str:
        """Stop the endpoint, and let the GPU go."""
        if not self.endpoint:
            return f"The {model} endpoint was never started"
        job_id = str(self.endpoint.get("job_id") or "")
        try:
            self._post("/shutdown", {})
        except Exception as exc:  # the job may already be gone
            print(f"the endpoint did not answer the shutdown: {exc!r}")
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline and job_id and self._job_running(job_id):
            time.sleep(5)
        self.endpoint = None
        return f"The {model} endpoint is stopped"

    def generate_image(self, prompt: str) -> str:
        """Make one image on the endpoint that is running."""
        body = self._post("/image", {"prompt": prompt})
        return self._fetch(str(body["path"]))

    def generate_keyframe_options(self, prompts: list[str]) -> tuple[list[str], float]:
        """Make one image per prompt, in one GPU start."""
        self.batches += 1
        out = self._run_dir(f"images-{self.batches}")
        request = {
            "kind": "images",
            "prompts": list(prompts),
            "width": 832,
            "height": 480,
            "out": out,
        }
        request_path = f"{out}/request.json"
        self._write_file(request_path, json.dumps(request))
        job_id = self._submit(
            "scripts/run_agent_job_chui.sh",
            {
                "RUN_ID": self.run_id,
                "MEDIAGEN_AGENT_MODE": "images",
                "REQUEST": request_path,
            },
        )
        self.jobs.append(job_id)
        metrics = json.loads(self._wait_for_job(job_id, f"{out}/metrics.json"))
        paths = [self._fetch(f"{out}/{name}") for name in metrics.get("files", [])]
        self.last_job_seconds = self._elapsed(
            job_id, float(metrics.get("total_s") or 0.0)
        )
        return paths, self.last_job_seconds

    def generate_video(self, prompt: str, keyframe: str) -> tuple[str, float]:
        """Make one clip from one keyframe, in one GPU start."""
        self.videos += 1
        out = self._run_dir(f"video-{self.videos}")
        request = {
            "kind": "video",
            "prompt": prompt,
            "keyframe": self._cluster_path(keyframe),
            "out": out,
        }
        request_path = f"{out}/request.json"
        self._write_file(request_path, json.dumps(request))
        job_id = self._submit(
            "scripts/run_agent_job_chui.sh",
            {
                "RUN_ID": self.run_id,
                "MEDIAGEN_AGENT_MODE": "video",
                "REQUEST": request_path,
            },
        )
        self.jobs.append(job_id)
        metrics = json.loads(self._wait_for_job(job_id, f"{out}/metrics.json"))
        paths = [self._fetch(f"{out}/{name}") for name in metrics.get("files", [])]
        self.last_job_seconds = self._elapsed(
            job_id, float(metrics.get("total_s") or 0.0)
        )
        return (paths[0] if paths else ""), self.last_job_seconds

    # -- the files ----------------------------------------------------------
    def _cluster_path(self, path: str) -> str:
        """Where a file is on the cluster, when it was fetched to this machine."""
        return self.local_paths.get(path, path)

    def _fetch(self, path: str) -> str:
        """A path the agent can read.

        On the cluster the path is already the right one. Over SSH the file
        is copied to this machine, and the path of the copy is what the
        agent gets.
        """
        if not self.ssh_target:
            return path
        target = Path.home() / "mediafactory-agent" / Path(path).name
        target.parent.mkdir(parents=True, exist_ok=True)
        result = subprocess.run(
            ["scp", "-q", f"{self.ssh_target}:{path}", str(target)],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"the file {path} could not be copied back: {result.stderr.strip()}"
            )
        self.local_paths[str(target)] = path
        return str(target)

    # -- the HTTP calls -----------------------------------------------------
    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Ask the endpoint for something."""
        if not self.endpoint:
            raise RuntimeError("the endpoint is not running")
        host = str(self.endpoint.get("ip") or self.endpoint.get("host"))
        port = int(self.endpoint["port"])
        url = f"http://{host}:{port}{path}"
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=1800) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            raise RuntimeError(f"the endpoint answered {exc.code}: {body}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"the endpoint at {url} could not be reached: {exc.reason}. "
                "The login node has to be able to reach the compute node."
            ) from exc

    def cleanup(self) -> None:
        """Leave nothing running, whatever happened to the agent."""
        if self.endpoint:
            try:
                self._post("/shutdown", {})
            except Exception as exc:
                print(f"the endpoint did not answer the shutdown: {exc!r}")
            self.endpoint = None
        for job_id in self.jobs:
            if self._job_running(job_id):
                print(f"cancelling the job {job_id}")
                self._shell(f"scancel {job_id}", check=False)
        self.jobs = []
