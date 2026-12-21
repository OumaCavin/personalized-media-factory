"""The summary of a run: what it made, what it cost, and what it broke.

The homework asks for a summary.json with the records, the jobs, the
completed ones, the dead-lettered ones, the total cost, the cost of one
accepted asset, what spot saved against on-demand, the p50 and the p95 time
per asset, the judge pass rate, and the proof that the resume did not
regenerate anything that was already done.

Every number here is read from the run's own files: the plan says what was
intended, the event logs say what happened, and the verdicts say what was
good enough. Nothing is typed in.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from mediagen.factory.events import PICTURE_STAGES, STAGES, EventLog
from mediagen.factory.limits import Limits
from mediagen.factory.plan import Plan, repository_path
from mediagen.factory.quality import read_verdicts


def percentile(values: list[float], quantile: float) -> float | None:
    """The quantile of a list, by the nearest-rank method.

    The value at position ceil(q * n) of the sorted list. The nearest rank
    is used because it is a measurement somebody can read off the data and
    argue with, rather than a number that depends on the interpolation.
    """
    if not values:
        return None
    ordered = sorted(values)
    if quantile <= 0:
        return ordered[0]
    if quantile >= 1:
        return ordered[-1]
    rank = max(1, math.ceil(quantile * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


def _rounded(value: float | None) -> float | None:
    """A percentile to two decimals, which is all a reader can use.

    The nearest rank of ten measurements is a number with two decimals
    that mean something. The full precision of a float is noise, and a
    form that asks for "p50, p95" wants the pair and not seventeen digits.
    """
    return round(value, 2) if value is not None else None


def _generated_at(logs: list[tuple[int, EventLog]]) -> str:
    """When the run was over, as the log says it.

    The summary is dated by the run and not by the moment it was written,
    so regenerating it on another machine produces the same file. A file
    that carries the time of the rendering changes on every rendering, and
    the diff says nothing about the run.
    """
    stamps = [
        event.at
        for _, log in logs
        for event in log.events
        if event.at
    ]
    return max(stamps) if stamps else ""


def _shard_logs(run_dir: Path) -> list[tuple[int, EventLog]]:
    """Every event log of the run, by shard."""
    logs: list[tuple[int, EventLog]] = []
    for path in sorted(run_dir.glob("shard-*.events.jsonl")):
        index = -1
        name = path.name
        if name.startswith("shard-"):
            head = name[len("shard-"):].split(".", 1)[0]
            if head.isdigit():
                index = int(head)
        logs.append((index, EventLog(path)))
    return logs


def _attempts(logs: list[tuple[int, EventLog]]) -> int:
    """How many times the run was started, across every shard."""
    attempts = 1
    for _, log in logs:
        attempts = max(attempts, log.max_attempt())
    return attempts


def _asset_seconds(logs: list[tuple[int, EventLog]]) -> dict[str, float]:
    """The seconds each record spent on its assets, over all of its stages."""
    seconds: dict[str, float] = {}
    for _, log in logs:
        for event in log.events:
            if not event.ok or event.stage not in STAGES:
                continue
            seconds[event.record_id] = seconds.get(event.record_id, 0.0) + event.seconds
    return seconds


def _stage_seconds(logs: list[tuple[int, EventLog]], stage: str) -> dict[str, float]:
    """The seconds each record took at one stage."""
    seconds: dict[str, float] = {}
    for _, log in logs:
        for event in log.events:
            if event.ok and event.stage == stage:
                seconds[event.record_id] = event.seconds
    return seconds


def _fixed_seconds(logs: list[tuple[int, EventLog]]) -> float:
    """The seconds the run spent before it made any asset at all.

    The startup of every job and the loading of every model. A run of ten
    records pays them once, and a run of one hundred records pays them ten
    times, which is the whole of the argument of lesson 3.3.
    """
    return sum(log.fixed_seconds() for _, log in logs)


def _run_span(logs: list[tuple[int, EventLog]]) -> float:
    """The wall clock of the run, as it was measured.

    It is the time from the first second any job worked to the last second
    any job worked, and it is not the same as the slowest job. A plan that
    puts five jobs in parallel predicts the wall clock of the slowest one,
    and a cluster that gives the jobs one at a time makes the run last
    five times longer than that. The homework asks what the run really
    took, so the summary has to answer with the span of the run and not
    with the best case inside it.
    """
    starts: list[datetime] = []
    ends: list[datetime] = []
    for _, log in logs:
        for event in log.events:
            if not event.ok or not event.at:
                continue
            try:
                ended = datetime.fromisoformat(event.at)
            except ValueError:
                continue
            starts.append(ended - timedelta(seconds=event.seconds))
            ends.append(ended)
    if not starts:
        return 0.0
    return (max(ends) - min(starts)).total_seconds()


def _peak_parallelism(logs: list[tuple[int, EventLog]]) -> int:
    """How many shards were working at the same time, at the busiest moment.

    It is read off the log: every event says when it finished and how long
    it took, so the work of a shard runs from the moment it finished minus
    that time. A shard is counted once, however many events it wrote, so
    the answer is the number of jobs and not the number of records.

    The busiest moment of the run is the answer to the question of how many
    jobs ran in parallel.
    """
    points: list[tuple[datetime, int]] = []
    for _, log in logs:
        started_at: list[datetime] = []
        ended_at: list[datetime] = []
        for event in log.events:
            if not event.ok or not event.at:
                continue
            try:
                ended = datetime.fromisoformat(event.at)
            except ValueError:
                continue
            started_at.append(ended - timedelta(seconds=event.seconds))
            ended_at.append(ended)
        if not started_at:
            continue
        points.append((min(started_at), 1))
        points.append((max(ended_at), -1))
    if not points:
        return 0
    # A job that ends at the same instant another one starts is not
    # running at the same time as it, so the ends are counted first.
    points.sort(key=lambda point: (point[0], point[1]))
    running = 0
    peak = 0
    for _, delta in points:
        running += delta
        peak = max(peak, running)
    return peak


def _resume_proof(
    logs: list[tuple[int, EventLog]],
    video_sample: set[str] | None = None,
) -> dict[str, Any]:
    """The proof that the resume did not make anything twice.

    A shard that ran more than once was interrupted. The records it had
    finished before it was interrupted are the ones a resumed job must not
    make again, and the records it made again after it was resumed are the
    ones the resume failed on. The second number has to be zero, and it is
    zero because the worker asks the log what is already there before it
    makes an asset.

    A record is finished when its **last** stage is done: the clip for a
    record that was animated, and the frame for one that was not. The
    plan says which records were animated. Without the plan the summary
    cannot tell a record that was interrupted from one that was never
    animated, and a record counts as finished as soon as it has any
    progress.
    """

    def finishes(record_id: str, stage: str) -> bool:
        """Is this stage the one that finishes this record?"""
        if video_sample is None:
            return True
        last = "clip" if record_id in video_sample else "first_frame"
        return stage == last
    shards: list[dict[str, Any]] = []
    done_before = 0
    regenerated = 0
    made_again: list[str] = []
    pictures_before = 0
    pictures_again = 0
    pictures_made_again: list[str] = []
    for index, log in logs:
        attempts = log.max_attempt()
        if attempts <= 1:
            continue
        earlier = {
            event.record_id
            for event in log.events
            if event.ok
            and event.record_id
            and event.attempt < attempts
            and finishes(event.record_id, event.stage)
        }
        later = {
            event.record_id
            for event in log.events
            if event.ok
            and event.record_id
            and event.attempt >= attempts
            and finishes(event.record_id, event.stage)
        }
        again = sorted(earlier & later)
        done_before += len(earlier)
        regenerated += len(again)
        made_again.extend(again)

        # The pictures are counted one stage at a time, because a record
        # that was interrupted in the middle of its clip is made again
        # without the picture under the clip being drawn again.
        earlier_pictures = {
            (event.record_id, event.stage)
            for event in log.events
            if event.ok
            and event.record_id
            and event.attempt < attempts
            and event.stage in PICTURE_STAGES
        }
        later_pictures = {
            (event.record_id, event.stage)
            for event in log.events
            if event.ok
            and event.record_id
            and event.attempt >= attempts
            and event.stage in PICTURE_STAGES
        }
        again_pictures = sorted(earlier_pictures & later_pictures)
        pictures_before += len(earlier_pictures)
        pictures_again += len(again_pictures)
        pictures_made_again.extend(
            f"{record_id}:{stage}" for record_id, stage in again_pictures
        )
        shards.append(
            {
                "shard": index,
                "attempts": attempts,
                "done_before_interruption": len(earlier),
                "regenerated_after_resume": len(again),
                "regenerated": again,
                "pictures_before_interruption": len(earlier_pictures),
                "pictures_drawn_again": len(again_pictures),
                "pictures_drawn_again_ids": [
                    f"{record_id}:{stage}" for record_id, stage in again_pictures
                ],
            }
        )
    return {
        "attempts": max((shard["attempts"] for shard in shards), default=1),
        "interrupted_shards": shards,
        "done_before_interruption": done_before,
        "regenerated_after_resume": regenerated,
        "regenerated": sorted(made_again),
        "pictures_before_interruption": pictures_before,
        "pictures_drawn_again": pictures_again,
        "pictures_drawn_again_ids": sorted(pictures_made_again),
    }


def _baseline_medians(path: str | Path) -> dict[str, Any]:
    """The medians of an earlier run, for the comparison with this one."""
    from mediagen.factory.plan import measurements_from_metrics

    measurements = measurements_from_metrics(path)
    return {
        "source": repository_path(path),
        "illustration_median_s": measurements.illustration_median_s,
        "clip_median_s": measurements.clip_median_s,
    }


def summarise(
    run_dir: str | Path,
    plan: Plan | None = None,
    limits: Limits | None = None,
    baseline_metrics: str | Path | None = None,
) -> dict[str, Any]:
    """The summary of a run, from its own files."""
    run = Path(run_dir)
    logs = _shard_logs(run)
    attempts = _attempts(logs)

    planned = len(plan.record_ids) if plan is not None else 0
    jobs = len(plan.shards) if plan is not None else len(logs)

    done: set[str] = set()
    failed: set[str] = set()
    for _, log in logs:
        done.update(log.records_done())
        for event in log.events:
            if not event.ok and event.record_id:
                failed.add(event.record_id)

    per_record = _asset_seconds(logs)
    per_image = _stage_seconds(logs, "illustration")
    generation_s = sum(per_record.values())
    fixed_s = _fixed_seconds(logs)
    total_s = generation_s + fixed_s

    price = plan.price_per_hour if plan is not None else 0.65
    on_demand = plan.on_demand_price_per_hour if plan is not None else 1.35
    cost = total_s / 3600 * price
    cost_on_demand = total_s / 3600 * on_demand

    verdicts = read_verdicts(run)
    accepted = sum(1 for verdict in verdicts.values() if verdict == "PASS")
    pass_rate = round(100.0 * accepted / len(verdicts), 2) if verdicts else None

    # Why the run stopped, as the run itself recorded it.
    stop_events = [
        event
        for _, log in logs
        for event in log.events
        if event.stage == "limit" and not event.ok
    ]
    logged_breaches = [
        {"name": "limit", "limit": None, "value": None, "message": event.error}
        for event in stop_events
    ]

    # The wall clock of the run is the span of the run, and the slowest job
    # is a different number: the span is what the run really took, and the
    # slowest job is what it would have taken with the jobs in parallel.
    shard_seconds: dict[int, float] = {}
    for index, log in logs:
        shard_seconds[index] = (
            sum(
                event.seconds
                for event in log.events
                if event.ok and event.stage in STAGES
            )
            + log.fixed_seconds()
        )
    actual_wall_s = _run_span(logs)
    slowest_job_s = max(shard_seconds.values()) if shard_seconds else 0.0

    summary: dict[str, Any] = {
        "run_id": plan.run_id if plan is not None else run.name,
        "records": planned,
        "jobs": jobs,
        "peak_parallel_jobs": _peak_parallelism(logs),
        "completed": len(done),
        "dead_lettered": len(failed),
        "failed_records": sorted(failed),
        "attempts": attempts,
        "fixed_s": round(fixed_s, 3),
        "generation_s": round(generation_s, 3),
        "gpu_seconds": round(total_s, 3),
        "actual_wall_s": round(actual_wall_s, 3),
        "actual_wall_min": round(actual_wall_s / 60, 1),
        "slowest_job_s": round(slowest_job_s, 3),
        "slowest_job_min": round(slowest_job_s / 60, 1),
        "total_cost_usd": round(cost, 4),
        "cost_at_on_demand_usd": round(cost_on_demand, 4),
        "saved_vs_on_demand_usd": round(cost_on_demand - cost, 4),
        "price_per_hour": price,
        "on_demand_price_per_hour": on_demand,
        "pricing_basis": (
            "The published rates of the comparable GPU, the NVIDIA L40S in "
            "eu-north1, read 2026-11-23: "
            f"${price:.2f} preemptible and ${on_demand:.2f} on demand per hour. "
            "A cluster does not bill, so this is what the same billable time "
            "would cost on the serverless platform."
        ),
        "judged": len(verdicts),
        "accepted": accepted,
        "judge_pass_rate": pass_rate,
        "cost_per_accepted_asset_usd": (
            round(cost / accepted, 6) if accepted else None
        ),
        "p50_s": _rounded(percentile(list(per_record.values()), 0.5)),
        "p95_s": _rounded(percentile(list(per_record.values()), 0.95)),
        "image_p50_s": _rounded(percentile(list(per_image.values()), 0.5)),
        "image_p95_s": _rounded(percentile(list(per_image.values()), 0.95)),
        "resume": _resume_proof(
            logs,
            video_sample=set(plan.video_sample) if plan is not None else None,
        ),
        "stop_reason": (
            stop_events[0].error
            if stop_events
            else (limits.stop_reason() if limits is not None else "")
        ),
        "breaches": logged_breaches
        or [breach.to_dict() for breach in (limits.breaches if limits else [])],
        "generated_at": _generated_at(logs),
    }

    if plan is not None:
        from mediagen.factory.plan import compare_configs, predict

        prediction = predict(plan)
        summary["prediction"] = prediction
        summary["prediction"]["actual_wall_min"] = summary["actual_wall_min"]
        summary["prediction"]["wall_error_min"] = round(
            summary["actual_wall_min"] - prediction["predicted_wall_min"], 1
        )
        summary["configurations"] = compare_configs(plan)

    if baseline_metrics is not None:
        baseline = _baseline_medians(baseline_metrics)
        now = percentile(list(per_image.values()), 0.5)
        baseline["illustration_now_s"] = now
        baseline["illustration_delta_s"] = (
            round(now - baseline["illustration_median_s"], 3) if now is not None else None
        )
        summary["baseline"] = baseline

    return summary


def save_summary(summary: dict[str, Any], run_dir: str | Path) -> Path:
    """Write the summary of a run.

    The date in it is the date of the run, taken out of the event log, and
    not the moment the file was written. Regenerating the summary on
    another machine therefore produces the same file, and a diff of the
    file means the run changed.
    """
    summary = dict(summary)
    if not summary.get("generated_at"):
        from datetime import datetime, timezone

        summary["generated_at"] = datetime.now(timezone.utc).isoformat()
    target = Path(run_dir) / "summary.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, indent=2) + chr(10), encoding="utf-8")
    return target


def render_form_answers(summary: dict[str, Any]) -> str:
    """The four answers of the submission form, written from the summary.

    The form of the course asks four questions, and they are four of the
    ten of the homework in the wording of the form. The answers are the
    same numbers, read out of the same run, and a question the run does
    not have yet says so rather than carrying a number from somewhere
    else.
    """
    resume = summary.get("resume") or {}
    interrupted = bool(resume.get("interrupted_shards"))

    def money(value: Any) -> str:
        return f"${value:.4f}" if isinstance(value, (int, float)) else "not measured"

    recovery = (
        "The recovery Job is part of that figure."
        if interrupted
        else (
            "No Job of this run was killed and none of it was made again, "
            "so no recovery is added to it."
        )
    )
    reviews = (
        "The judge looked at the assets of this run."
        if summary.get("judged")
        else (
            "No review was paid for, because the judge has not looked at "
            "the assets of this run."
        )
    )

    wall_min = summary.get("actual_wall_min", "not measured")
    peak = summary.get("peak_parallel_jobs", 0)
    jobs = summary.get("jobs", 0)
    gpu_seconds = summary.get("gpu_seconds", 0)
    price = summary.get("price_per_hour", 0)
    made_again = resume.get("pictures_drawn_again", 0)
    done_before = resume.get("pictures_before_interruption", 0)

    answers = [
        (
            "1. How many minutes elapsed from the first Job submission to "
            "the end of your run?",
            f"{wall_min} min, from the first job that started to the last "
            "that finished.",
        ),
        (
            "2. What was the highest number of Spot Jobs running at the "
            "same time?",
            f"{peak} at peak, out of {jobs} jobs in the run.",
        ),
        (
            "3. What was the estimated cost of the illustration run, "
            "including recovery and reviews, in USD?",
            f"{money(summary.get('total_cost_usd'))} ({gpu_seconds} s of "
            f"billable time at ${price:.2f} per hour). {recovery} {reviews}",
        ),
        (
            "4. How many previously saved pictures did the replacement Job "
            "draw again?",
            (
                f"{made_again} pictures were drawn again, out of {done_before} "
                "that were saved before the kill. The worker asks the disk "
                "before it draws, so a picture that is already there is not "
                "drawn again; the clip of a record that was interrupted is "
                "made again, and a clip is not a picture."
                if interrupted
                else (
                    "not measured: no Job of this run was killed, so there is "
                    "no replacement Job to count. The number has to be zero, "
                    "and the run that says so is the one that was interrupted."
                )
            ),
        ),
    ]

    lines = [
        "## Homework 3: the four answers of the submission form",
        "",
        f"Run: `{summary.get('run_id', 'unknown')}`",
        "",
        "These are the four questions the submission form asks, in the "
        "wording of the form and in its order. They are written from the "
        "summary of the run, by `mediagen factory summary --form-answers`, "
        "and every number is read out of the run's own files.",
        "",
    ]
    for question, answer in answers:
        lines.append(f"**{question}**")
        lines.append("")
        lines.append(answer)
        lines.append("")
    return chr(10).join(lines)

def render_answers(summary: dict[str, Any]) -> str:
    """The ten answers of Homework 3, written from the summary.

    Every number comes out of the summary of the run, so the answers and
    the run cannot drift apart. A question whose number the run does not
    have yet says so, rather than carrying a number from somewhere else.
    """
    prediction = summary.get("prediction") or {}
    resume = summary.get("resume") or {}
    baseline = summary.get("baseline") or {}
    configurations = summary.get("configurations") or []

    def money(value: Any) -> str:
        return f"${value:.4f}" if isinstance(value, (int, float)) else "not measured"

    def number(value: Any) -> str:
        return f"{value}" if isinstance(value, (int, float)) else "not measured"

    cheapest = None
    if configurations:
        cheapest = min(
            configurations,
            key=lambda row: (
                row["cost_per_accepted_asset_usd"]
                if row["cost_per_accepted_asset_usd"] is not None
                else float("inf")
            ),
        )

    answers = [
        (
            "1. What wall time did you predict for the run, and what did you get?",
            f"{prediction.get('predicted_wall_min', 'not measured')} min predicted, "
            f"{summary.get('actual_wall_min', 'not measured')} min actual "
            f"(the slowest job alone was {summary.get('slowest_job_min', 'n/a')} min, "
            f"and the error is {prediction.get('wall_error_min', 'n/a')} min).",
        ),
        (
            "2. How many Jobs ran in parallel at peak?",
            f"{summary.get('peak_parallel_jobs', 0)} at peak, out of "
            f"{summary.get('jobs', 0)} jobs in the run.",
        ),
        (
            "3. What was the total cost of the run, in USD?",
            f"{money(summary.get('total_cost_usd'))} "
            f"({summary.get('gpu_seconds', 0)} s of billable time).",
        ),
        (
            "4. What was your cost per accepted asset, in USD?",
            (
                f"{money(summary.get('cost_per_accepted_asset_usd'))} "
                f"({summary.get('accepted', 0)} of {summary.get('judged', 0)} judged "
                f"assets passed)."
                if summary.get("judged")
                else "not measured: no asset of the run was judged"
            ),
        ),
        (
            "5. How much did spot save compared with on-demand for the same billable time?",
            f"{money(summary.get('saved_vs_on_demand_usd'))} "
            f"(spot ${summary.get('price_per_hour', 0):.2f}/h against "
            f"on demand ${summary.get('on_demand_price_per_hour', 0):.2f}/h).",
        ),
        (
            "6. How many items that were done before the kill were regenerated after the resume?",
            f"{resume.get('regenerated_after_resume', 0)} items were regenerated, "
            f"out of {resume.get('done_before_interruption', 0)} that were done "
            f"before the interruption.",
        ),
        (
            "7. Which 3.3 setting gave you the lowest cost per accepted asset?",
            (
                f"{cheapest['jobs']} job(s) carrying "
                f"{cheapest['records_per_job']:g} records each, at "
                f"{money(cheapest['cost_per_accepted_asset_usd'])} per accepted asset."
                if cheapest
                else "not measured"
            ),
        ),
        (
            "8. What were your p50 and p95 generation times per image, in seconds?",
            f"{number(summary.get('image_p50_s'))}, {number(summary.get('image_p95_s'))}.",
        ),
        (
            "9. What was the judge pass rate on your run, in percent?",
            (
                f"{summary['judge_pass_rate']:.2f}%"
                if summary.get("judge_pass_rate") is not None
                else "not judged"
            ),
        ),
        (
            "10. If you used the same models in Homework 1: what was your median "
            "generation time then, and what is it now, in seconds?",
            (
                f"{baseline.get('illustration_median_s', 'n/a')} s in Homework 1, "
                f"{number(summary.get('image_p50_s'))} s now "
                f"(the illustration stage)."
                if baseline
                else "n/a"
            ),
        ),
    ]

    lines = [
        "## Homework 3: Factory Scale Challenge",
        "",
        f"Run: `{summary.get('run_id', 'unknown')}`",
        "",
        "These answers are written from the summary of the run, by "
        "`mediagen factory summary`. Every number is read out of the run's "
        "own files.",
        "",
    ]
    for question, answer in answers:
        lines.append(f"**{question}**")
        lines.append("")
        lines.append(f"{answer}")
        lines.append("")
    return chr(10).join(lines)
