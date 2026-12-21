"""The traces of a run, in a tracing server that has a dashboard.

Lesson 4.3 traces a run into MLflow, on a Devlab or on a laptop, and
reads the three numbers off the traces. The tracing server is the part
of that which is a choice: the traces are the evidence and they are
written in this project's own file, and the server is a place to put
them so that they can be looked at.

The export is one nested run per record under one run for the whole
batch, so the dashboard shows the batch, and the runs under it are the
records in the order they were made. Every run carries the cost and
the time of its record, so the question "what did this record cost and
why did it take that long" is answered by opening it.

The client library is imported inside the function, because the rest
of this project has to run on a machine with no tracing server and no
tracing library.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

#: The name of the experiment the run is traced into.
EXPERIMENT_PREFIX = "media-factory"


def tracking_uri(target: str | None = None) -> str:
    """Where the traces are sent.

    The default is a database next to the run, so a laptop keeps its
    traces in a file and a Devlab keeps them in the workspace. The
    database is the backend MLflow supports: its file backend is in
    maintenance mode and refuses new runs.
    """
    if target:
        return target
    return "sqlite:///" + str(Path("mlruns").resolve() / "mlflow.db")


def export(
    traces: list[dict[str, Any]],
    overhead: dict[str, Any],
    run_id: str,
    target: str | None = None,
    artifact_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Trace every record of the run into the tracing server.

    It returns what it did, so that the command can print it and a
    test can check it without a server.
    """
    try:
        import mlflow
    except ImportError as error:  # pragma: no cover - depends on the machine
        raise RuntimeError(
            "the tracing library is not installed: "
            "pip install 'mediagen[tracing]'"
        ) from error

    uri = tracking_uri(target)
    if uri.startswith("sqlite:///"):
        Path(uri[len("sqlite:///"):]).parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(uri)
    experiment = mlflow.set_experiment(f"{EXPERIMENT_PREFIX}-{run_id}")
    experiment_id = getattr(experiment, "experiment_id", experiment)

    artifact = Path(artifact_dir) if artifact_dir else Path("mlruns")
    artifact.mkdir(parents=True, exist_ok=True)
    trace_file = artifact / f"{run_id}-traces.jsonl"
    # The copy the server logs is the same file as the one of the run,
    # and it is written here rather than in the run folder so that a
    # trace export does not put a second copy of the traces into the
    # evidence that is committed.
    lines = [json.dumps(trace) for trace in traces] + [json.dumps(overhead)]
    trace_file.write_text(chr(10).join(lines) + chr(10), encoding="utf-8")

    with mlflow.start_run(
        run_name=run_id,
        experiment_id=experiment_id,
        tags={"run_id": run_id, "kind": "batch"},
    ) as batch:
        mlflow.log_param("records", len(traces))
        mlflow.log_param("fixed_s", overhead.get("seconds", 0.0))
        mlflow.log_metric("fixed_cost_usd", float(overhead.get("cost_usd", 0.0)))
        for trace in traces:
            with mlflow.start_run(
                run_name=trace["record_id"],
                nested=True,
                tags={
                    "record_id": trace["record_id"],
                    "status": trace["status"],
                    "shard": str(trace.get("shard", -1)),
                    "attempts": str(trace.get("attempts", 1)),
                },
            ) as record:
                mlflow.log_param("status", trace["status"])
                mlflow.log_param("verdict", trace.get("verdict") or "none")
                mlflow.log_metric("seconds", float(trace.get("seconds", 0.0)))
                mlflow.log_metric("cost_usd", float(trace.get("cost_usd", 0.0)))
                for step in trace.get("steps", []):
                    mlflow.log_metric(
                        f"seconds.{step['stage']}",
                        float(step.get("seconds", 0.0)),
                    )
                mlflow.log_artifact(str(trace_file))
        batch_id = batch.info.run_id

    return {
        "tracking_uri": uri,
        "experiment": f"{EXPERIMENT_PREFIX}-{run_id}",
        "experiment_id": experiment_id,
        "batch_run_id": batch_id,
        "records": len(traces),
        "artifact": str(trace_file),
    }
