"""The trace of every record of a run, and the three numbers of lesson 4.3.

A run leaves its evidence in two places: the progress log of the shards
and the assets they wrote. Three questions are hard to answer from them.
What happened to one picture. Where the time went. Where the money went.
A trace answers all three for one record at a time, and the three numbers
of lesson 4.3 are read off the traces:

- the success rate, the assets the judge accepted over the assets drawn,
- the p95 time per asset, the time the worker spent on each record,
- the cost per accepted asset, the whole bill over the accepted assets.

The fixed cost of the run is a trace of its own, because it belongs to no
record. The startup of a machine and the load of a model are paid once
per job, and a run of ten records pays them once. Leaving them out of the
records and adding them to the bill is what makes the cost per accepted
asset an honest number rather than a flattering one.

The traces are written in a file of their own, one JSON object per
record, so that they can be read without a tracing server, and they are
the input of the SLO check of lesson 4.4.

The definitions are written down because a number without a definition
cannot be argued with:

- **time per asset** is the time the worker spent on every stage of a
  record: the illustration, the frame that was cropped out of it, and the
  clip, for a record that was animated.
- **success rate** is a fraction, not a percentage, and its denominator
  is the assets the run drew. An asset that was never judged is not
  accepted, and it is not counted as a failure of the judge either: it is
  counted as an asset that is drawn and not accepted, which is the same
  thing and is the harder reading.
- **cost per accepted asset** is the whole bill of the run over the
  assets the judge accepted. The bill includes the fixed cost, because
  the fixed cost is paid whether the assets are accepted or not.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mediagen.factory.events import FIXED_STAGES, STAGES, EventLog
from mediagen.factory.plan import SPOT_PRICE_PER_HOUR, Plan
from mediagen.factory.quality import read_verdicts
from mediagen.factory.summary import percentile

#: The id of the trace that holds the fixed cost of the run.
OVERHEAD_ID = "__overhead__"

#: The name of the file the traces are written to.
TRACES_FILE = "traces.jsonl"

#: The name of the file the three numbers are written to.
METRICS_FILE = "trace_metrics.json"


def _shard_logs(run_dir: Path) -> list[tuple[int, EventLog]]:
    """Every event log of the run, by shard."""
    logs: list[tuple[int, EventLog]] = []
    for path in sorted(run_dir.glob("shard-*.events.jsonl")):
        index = -1
        head = path.name[len("shard-"):].split(".", 1)[0]
        if head.isdigit():
            index = int(head)
        logs.append((index, EventLog(path)))
    return logs


def _cost(seconds: float, price_per_hour: float) -> float:
    """What a number of seconds of GPU time costs at the rate of the run."""
    return seconds / 3600.0 * price_per_hour


def _step(
    stage: str,
    seconds: float,
    attempt: int,
    files: list[str],
    price_per_hour: float,
) -> dict[str, Any]:
    """One step of a trace: a stage of a record, with what it cost."""
    return {
        "stage": stage,
        "seconds": round(seconds, 3),
        "cost_usd": round(_cost(seconds, price_per_hour), 8),
        "attempt": attempt,
        "files": list(files),
    }


def build_traces(
    run_dir: str | Path,
    plan: Plan | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The trace of every record of the run, and the fixed cost of the run.

    The first list is one trace per record, the second is the trace of
    the fixed cost. The order of the records is the order of the plan,
    because that is the order a reader of the run expects.
    """
    run = Path(run_dir)
    logs = _shard_logs(run)
    price = plan.price_per_hour if plan is not None else SPOT_PRICE_PER_HOUR
    verdicts = read_verdicts(run)

    steps: dict[str, list[dict[str, Any]]] = {}
    shard_of: dict[str, int] = {}
    attempts_of: dict[str, int] = {}
    for index, log in logs:
        for event in log.events:
            if not event.ok or not event.record_id or event.stage not in STAGES:
                continue
            steps.setdefault(event.record_id, []).append(
                _step(event.stage, event.seconds, event.attempt, event.files, price)
            )
            shard_of[event.record_id] = index
            attempts_of[event.record_id] = max(
                attempts_of.get(event.record_id, 1), event.attempt
            )

    fixed_steps: list[dict[str, Any]] = []
    for index, log in logs:
        for event in log.events:
            if not event.ok or event.stage not in FIXED_STAGES:
                continue
            fixed_steps.append(
                _step(event.stage, event.seconds, event.attempt, event.files, price)
            )

    order = list(plan.record_ids) if plan is not None else []
    for record_id in steps:
        if record_id not in order:
            order.append(record_id)

    traces: list[dict[str, Any]] = []
    for record_id in order:
        record_steps = steps.get(record_id, [])
        seconds = sum(step["seconds"] for step in record_steps)
        by_stage = {step["stage"]: step["cost_usd"] for step in record_steps}
        verdict = verdicts.get(record_id, "")
        traces.append(
            {
                "record_id": record_id,
                "shard": shard_of.get(record_id, -1),
                "attempts": attempts_of.get(record_id, 1),
                "status": (
                    "accepted"
                    if verdict == "PASS"
                    else ("rejected" if verdict else "unreviewed")
                ),
                "reviewed": bool(verdict),
                "verdict": verdict,
                "seconds": round(seconds, 3),
                "gpu_s": round(seconds, 3),
                "cost_usd": round(sum(by_stage.values()), 8),
                "cost_by_step": {
                    stage: round(cost, 8)
                    for stage, cost in sorted(
                        by_stage.items(), key=lambda item: -item[1]
                    )
                },
                "steps": record_steps,
            }
        )

    overhead = {
        "record_id": OVERHEAD_ID,
        "status": "fixed",
        "seconds": round(sum(step["seconds"] for step in fixed_steps), 3),
        "gpu_s": round(sum(step["seconds"] for step in fixed_steps), 3),
        "cost_usd": round(sum(step["cost_usd"] for step in fixed_steps), 8),
        "steps": fixed_steps,
    }
    return traces, overhead


def trace_metrics(
    run_dir: str | Path,
    plan: Plan | None = None,
    traces: list[dict[str, Any]] | None = None,
    overhead: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The three numbers of lesson 4.3, and what they are made of.

    The numbers are computed from the traces, so the traces and the
    numbers cannot drift apart: a trace that is read again gives the
    same numbers.
    """
    run = Path(run_dir)
    if traces is None or overhead is None:
        traces, overhead = build_traces(run, plan)

    accepted = sum(1 for trace in traces if trace["status"] == "accepted")
    reviewed = sum(1 for trace in traces if trace["reviewed"])
    drawn = len(traces)
    timed = [trace["seconds"] for trace in traces if trace["seconds"] > 0]
    rejected_gpu_s = sum(
        trace["gpu_s"] for trace in traces if trace["status"] == "rejected"
    )
    gpu_s = sum(trace["gpu_s"] for trace in traces)
    step_cost = sum(trace["cost_usd"] for trace in traces)
    fixed_cost = overhead["cost_usd"]
    total = step_cost + fixed_cost

    top = max(traces, key=lambda trace: trace["cost_usd"]) if traces else None
    return {
        "run_id": plan.run_id if plan is not None else run.name,
        "source": "the run's own files",
        "planned_records": len(plan.record_ids) if plan is not None else drawn,
        "records": {
            "valid": drawn,
            "reviewed": reviewed,
            "accepted": accepted,
            "untimed": drawn - len(timed),
        },
        "success_rate": round(accepted / drawn, 4) if drawn else None,
        "p95_time_per_asset_s": (
            round(percentile(timed, 0.95), 3) if timed else None
        ),
        "p50_time_per_asset_s": (
            round(percentile(timed, 0.5), 3) if timed else None
        ),
        "cost_per_accepted_asset_usd": (
            round(total / accepted, 6) if accepted else None
        ),
        "fixed_cost_share": round(fixed_cost / total, 4) if total else None,
        "rejected_gpu_share": (
            round(rejected_gpu_s / gpu_s, 4) if gpu_s else None
        ),
        "totals": {
            "step_cost_usd": round(step_cost, 6),
            "fixed_cost_usd": round(fixed_cost, 6),
            "total_cost_usd": round(total, 6),
            "gpu_s": round(gpu_s, 3),
            "rejected_gpu_s": round(rejected_gpu_s, 3),
        },
        "most_expensive_record": (
            {
                "record_id": top["record_id"],
                "cost_usd": top["cost_usd"],
                "seconds": top["seconds"],
                "cost_by_step": top["cost_by_step"],
            }
            if top
            else None
        ),
    }


def write_traces(
    run_dir: str | Path,
    traces: list[dict[str, Any]],
    overhead: dict[str, Any],
) -> Path:
    """Write the traces of the run, one JSON object per line.

    A JSON Lines file is the shape the progress log uses, and for the
    same reason: it is appended to, it survives a process that is killed,
    and a reader can read it without the whole file being valid.
    """
    run = Path(run_dir)
    run.mkdir(parents=True, exist_ok=True)
    path = run / TRACES_FILE
    lines = [json.dumps(trace) for trace in traces]
    lines.append(json.dumps(overhead))
    path.write_text(chr(10).join(lines) + chr(10), encoding="utf-8")
    return path


def write_trace_metrics(run_dir: str | Path, metrics: dict[str, Any]) -> Path:
    """Write the three numbers of the run next to its traces."""
    run = Path(run_dir)
    run.mkdir(parents=True, exist_ok=True)
    path = run / METRICS_FILE
    path.write_text(json.dumps(metrics, indent=2) + chr(10), encoding="utf-8")
    return path


def read_trace_metrics(run_dir: str | Path) -> dict[str, Any] | None:
    """The three numbers of a run, if they have been computed."""
    path = Path(run_dir) / METRICS_FILE
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
