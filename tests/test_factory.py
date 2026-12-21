"""Tests for the Module 3 factory.

The factory is the part of this project that has to be right about three
things: what a run costs, what it stops when, and what a resumed run does
not make again. These tests build runs out of event logs and check those
three things against the numbers the summary reports.

The run in the tests is written by hand, one event at a time, because that
is the only way to write a run that was killed half way through.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mediagen.factory.events import Event, EventLog
from mediagen.factory.limits import Limits
from mediagen.factory.plan import (
    Measurements,
    Plan,
    build_plan,
    compare_configs,
    measurements_from_metrics,
    predict,
    split_records,
    video_sample,
    write_shard_csvs,
)
from mediagen.factory.summary import (
    percentile,
    render_answers,
    save_summary,
    summarise,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RECORDS = REPO_ROOT / "data" / "origins.csv"
OWN_RUN = REPO_ROOT / "data" / "own_runs" / "chui_l40s_2026-12-02.json"

#: The measurements of this project's own run, as the metrics file holds them.
OWN_STARTUP_S = 423.0
OWN_ILLUSTRATION_LOAD_S = 58.237
OWN_CLIP_LOAD_S = 171.537
OWN_ILLUSTRATION_MEDIAN_S = 1.355
OWN_CLIP_MEDIAN_S = 186.781


def event(record_id: str, stage: str, seconds: float, attempt: int = 1, **kwargs) -> Event:
    """One event of a run."""
    return Event(
        record_id=record_id,
        stage=stage,
        seconds=seconds,
        attempt=attempt,
        **kwargs,
    )


def write_log(path: Path, events: list[Event]) -> Path:
    """Write a progress log of a run."""
    log = EventLog(path)
    for item in events:
        log.append(item)
    return path


# --------------------------------------------------------------------------
# The plan
# --------------------------------------------------------------------------
def test_split_records_covers_every_record_exactly_once():
    records = [f"o{number:02d}" for number in range(1, 11)]
    buckets = split_records(records, 4)
    flat = [record for bucket in buckets for record in bucket]
    assert sorted(flat) == sorted(records)
    assert len(flat) == len(set(flat))


def test_split_records_spreads_the_work_evenly():
    records = [f"o{number:02d}" for number in range(1, 11)]
    buckets = split_records(records, 4)
    assert [len(bucket) for bucket in buckets] == [3, 3, 2, 2]


def test_split_records_needs_at_least_one_shard():
    with pytest.raises(ValueError):
        split_records(["o01"], 0)


def test_the_video_sample_is_the_same_every_time():
    """A sample that moved between runs could not be compared between runs."""
    records = [f"o{number:02d}" for number in range(1, 21)]
    assert video_sample(records, 10) == video_sample(records, 10)


def test_the_video_sample_is_picked_with_the_fixed_seed():
    import random

    records = [f"o{number:02d}" for number in range(1, 21)]
    expected = sorted(
        random.Random(42).sample(records, 10), key=records.index
    )
    assert video_sample(records, 10) == expected


def test_the_video_sample_of_no_records_is_empty():
    assert video_sample([], 10) == []


def test_build_plan_writes_a_shard_of_records_for_every_job(tmp_path):
    plan = build_plan(RECORDS, [f"o{number:02d}" for number in range(1, 11)], "t", shards=5)
    written = write_shard_csvs(plan, RECORDS, tmp_path)
    assert len(written) == 5
    assert [shard.index for shard in plan.shards] == [0, 1, 2, 3, 4]
    every = [record for shard in plan.shards for record in shard.records]
    assert sorted(every) == sorted(plan.record_ids)
    assert len(every) == len(set(every))
    for path in written:
        lines = path.read_text(encoding="utf-8").splitlines()
        assert lines[0].startswith("id,origin,county")


def test_the_plan_is_written_and_read_back(tmp_path):
    plan = build_plan(RECORDS, ["o01", "o02"], "t", shards=2, video_count=1)
    plan.save(tmp_path / "plan.json")
    again = Plan.load(tmp_path / "plan.json")
    assert again.run_id == plan.run_id
    assert again.record_ids == plan.record_ids
    assert [shard.records for shard in again.shards] == [
        shard.records for shard in plan.shards
    ]


def test_the_measurements_are_read_out_of_the_own_run():
    """The prediction is made with the numbers of a run that was made."""
    measurements = measurements_from_metrics(OWN_RUN)
    assert measurements.startup_s == OWN_STARTUP_S
    assert measurements.illustration_load_s == OWN_ILLUSTRATION_LOAD_S
    assert measurements.clip_load_s == OWN_CLIP_LOAD_S
    assert measurements.illustration_median_s == OWN_ILLUSTRATION_MEDIAN_S
    assert measurements.clip_median_s == OWN_CLIP_MEDIAN_S


def test_a_prediction_pays_the_fixed_cost_once_per_job():
    """The startup and the model loads are paid once per job, not per record."""
    plan = build_plan(
        RECORDS,
        [f"o{number:02d}" for number in range(1, 11)],
        "t",
        shards=2,
        video_count=0,
        measurements=Measurements(
            startup_s=100.0,
            illustration_load_s=50.0,
            clip_load_s=70.0,
            illustration_median_s=1.0,
            first_frame_median_s=0.0,
            clip_median_s=10.0,
        ),
    )
    prediction = predict(plan)
    # Two jobs, each with a startup of 100 s and an illustration load of 50 s.
    fixed = 2 * 150.0
    # Ten records at 1 s each, and no clip in the sample.
    generated = 10 * 1.0
    assert prediction["predicted_total_s"] == fixed + generated


def test_the_wall_clock_of_a_run_is_its_slowest_job():
    plan = build_plan(
        RECORDS,
        [f"o{number:02d}" for number in range(1, 11)],
        "t",
        shards=2,
        video_count=0,
        measurements=Measurements(
            startup_s=100.0,
            illustration_load_s=50.0,
            clip_load_s=0.0,
            illustration_median_s=1.0,
            first_frame_median_s=0.0,
            clip_median_s=0.0,
        ),
    )
    prediction = predict(plan)
    assert prediction["predicted_wall_s"] == max(
        job["seconds"] for job in prediction["per_job"]
    )
    assert prediction["predicted_total_s"] > prediction["predicted_wall_s"]


def test_the_cheapest_shape_of_a_run_is_the_one_with_the_fewest_jobs():
    """The fixed part of a job is paid once per job, so fewer jobs is cheaper.

    The price is not the whole answer: the job that carries every record
    also has to finish every record, so the wall clock is the longest one.
    That is the trade of lesson 3.3, and both halves of it are in the row.
    """
    plan = build_plan(
        RECORDS,
        [f"o{number:02d}" for number in range(1, 11)],
        "t",
        shards=5,
        video_count=2,
        measurements=Measurements(
            startup_s=423.0,
            illustration_load_s=58.237,
            clip_load_s=171.537,
            illustration_median_s=1.355,
            first_frame_median_s=0.177,
            clip_median_s=186.781,
        ),
    )
    rows = compare_configs(plan)
    costs = [row["cost_per_accepted_asset_usd"] for row in rows]
    assert costs == sorted(costs)
    assert rows[0]["jobs"] == 1
    walls = [row["predicted_wall_min"] for row in rows]
    assert walls == sorted(walls, reverse=True)


# --------------------------------------------------------------------------
# The progress log
# --------------------------------------------------------------------------
def test_the_log_survives_a_line_that_was_half_written(tmp_path):
    """A job that was killed while it was writing a line leaves half a line."""
    path = tmp_path / "shard-0.events.jsonl"
    write_log(path, [event("o01", "illustration", 1.5)])
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"record_id": "o02", "stage": "illu')
    log = EventLog(path)
    assert len(log.events) == 1
    assert log.events[0].record_id == "o01"


def test_the_log_keeps_the_records_that_are_done(tmp_path):
    path = tmp_path / "shard-0.events.jsonl"
    write_log(
        path,
        [
            event("o01", "illustration", 1.5),
            event("o02", "illustration", 1.4, attempt=2),
            event("o03", "illustration", 1.3, status="failed"),
        ],
    )
    log = EventLog(path)
    assert log.records_done() == ["o01", "o02"]
    assert log.failed("o03", "illustration") is not None
    assert log.done("o03", "illustration") is None


def test_the_fixed_seconds_are_the_ones_of_the_job(tmp_path):
    path = tmp_path / "shard-0.events.jsonl"
    write_log(
        path,
        [
            event("", "startup", 423.0),
            event("", "load_illustration", 58.237),
            event("", "load_clip", 171.537),
            event("o01", "illustration", 1.355),
        ],
    )
    log = EventLog(path)
    assert log.fixed_seconds() == pytest.approx(423.0 + 58.237 + 171.537)


def test_the_attempt_of_a_log_is_the_highest_one_in_it(tmp_path):
    path = tmp_path / "shard-0.events.jsonl"
    write_log(path, [event("o01", "illustration", 1.5, attempt=2)])
    assert EventLog(path).max_attempt() == 2


def test_a_log_that_is_empty_is_the_first_attempt(tmp_path):
    """A job that has not run yet is attempt 1 and not attempt 2."""
    path = tmp_path / "shard-0.events.jsonl"
    assert EventLog(path).next_attempt() == 1


def test_a_log_that_holds_the_first_attempt_is_the_second_one(tmp_path):
    path = tmp_path / "shard-0.events.jsonl"
    write_log(path, [event("o01", "illustration", 1.5, attempt=1)])
    assert EventLog(path).next_attempt() == 2


# --------------------------------------------------------------------------
# The limits
# --------------------------------------------------------------------------
def test_a_run_that_spends_too_much_stops():
    limits = Limits(budget_usd=0.10)
    breach = limits.check(cost_usd=0.20, elapsed_s=10.0, accepted=0, produced=0)
    assert breach is not None
    assert breach.name == "budget_usd"
    assert "over the" in breach.message


def test_a_run_that_takes_too_long_stops():
    limits = Limits(timeout_s=60.0)
    breach = limits.check(cost_usd=0.01, elapsed_s=120.0, accepted=0, produced=0)
    assert breach is not None
    assert breach.name == "timeout_s"


def test_a_run_whose_acceptance_rate_is_too_low_stops():
    limits = Limits(min_acceptance_rate=80.0)
    breach = limits.check(cost_usd=0.01, elapsed_s=10.0, accepted=3, produced=5)
    assert breach is not None
    assert breach.name == "min_acceptance_rate"
    assert "60.0%" in breach.message


def test_a_run_inside_its_limits_does_not_stop():
    limits = Limits(budget_usd=1.0, timeout_s=600.0, min_acceptance_rate=50.0)
    assert limits.check(cost_usd=0.20, elapsed_s=10.0, accepted=4, produced=5) is None


def test_the_spending_limit_is_checked_before_the_others():
    """A run that has spent too much is the most expensive mistake to let go on."""
    limits = Limits(budget_usd=0.10, timeout_s=1.0)
    breach = limits.check(cost_usd=0.20, elapsed_s=120.0, accepted=0, produced=0)
    assert breach.name == "budget_usd"


def test_the_reason_of_a_stop_is_the_reason_of_the_first_breach():
    limits = Limits(budget_usd=0.10)
    limits.check(cost_usd=0.20, elapsed_s=10.0, accepted=0, produced=0)
    assert "over the" in limits.stop_reason()


# --------------------------------------------------------------------------
# The summary
# --------------------------------------------------------------------------
def build_run(tmp_path: Path, **kwargs) -> Path:
    """A run directory with the progress logs of two shards."""
    run = tmp_path / "run"
    run.mkdir(parents=True, exist_ok=True)
    write_log(
        run / "shard-0.events.jsonl",
        [
            event("", "startup", 423.0),
            event("", "load_illustration", 58.237),
            event("o01", "illustration", 1.355),
            event("o02", "illustration", 1.360),
        ],
    )
    write_log(
        run / "shard-1.events.jsonl",
        [
            event("", "startup", 423.0),
            event("", "load_illustration", 58.237),
            event("o03", "illustration", 1.350),
        ],
    )
    return run


def test_the_summary_costs_the_fixed_part_of_every_job(tmp_path):
    """A run of three records still pays two startups and two model loads."""
    run = build_run(tmp_path)
    summary = summarise(run)
    assert summary["fixed_s"] == pytest.approx(2 * (423.0 + 58.237), abs=0.001)
    assert summary["generation_s"] == pytest.approx(1.355 + 1.360 + 1.350, abs=0.001)
    assert summary["gpu_seconds"] == pytest.approx(
        summary["fixed_s"] + summary["generation_s"]
    )


def test_the_summary_counts_the_records_that_are_done(tmp_path):
    run = build_run(tmp_path)
    summary = summarise(run)
    assert summary["completed"] == 3
    assert summary["dead_lettered"] == 0


def test_the_summary_counts_a_record_that_failed_as_dead_lettered(tmp_path):
    run = build_run(tmp_path)
    write_log(
        run / "shard-1.events.jsonl",
        [event("o04", "illustration", 0.0, status="failed", error="out of memory")],
    )
    summary = summarise(run)
    assert summary["dead_lettered"] == 1
    assert summary["failed_records"] == ["o04"]


def test_the_cost_of_the_run_is_the_billable_time_at_the_price(tmp_path):
    run = build_run(tmp_path)
    summary = summarise(run)
    expected = summary["gpu_seconds"] / 3600 * summary["price_per_hour"]
    assert summary["total_cost_usd"] == pytest.approx(round(expected, 4), abs=1e-4)


def test_the_preemptible_price_saves_against_the_on_demand_price(tmp_path):
    run = build_run(tmp_path)
    summary = summarise(run)
    assert summary["saved_vs_on_demand_usd"] == pytest.approx(
        summary["cost_at_on_demand_usd"] - summary["total_cost_usd"], abs=1e-4
    )
    assert summary["saved_vs_on_demand_usd"] > 0


def test_the_cost_of_an_accepted_asset_is_the_cost_over_the_accepted_ones(tmp_path):
    run = build_run(tmp_path)
    (run / "verdicts.jsonl").write_text(
        json.dumps({"record_id": "o01", "verdict": "PASS"})
        + chr(10)
        + json.dumps({"record_id": "o02", "verdict": "RETRY"})
        + chr(10),
        encoding="utf-8",
    )
    summary = summarise(run)
    assert summary["judged"] == 2
    assert summary["accepted"] == 1
    assert summary["judge_pass_rate"] == 50.0
    assert summary["cost_per_accepted_asset_usd"] == pytest.approx(
        summary["total_cost_usd"], abs=1e-4
    )


def test_the_peak_number_of_parallel_jobs_is_read_off_the_log(tmp_path):
    """The busiest moment of the run is the answer to the parallel question."""
    run = tmp_path / "run"
    run.mkdir(parents=True, exist_ok=True)
    for shard in range(2):
        write_log(
            run / f"shard-{shard}.events.jsonl",
            [event(f"o0{shard + 1}", "illustration", 100.0)],
        )
    summary = summarise(run)
    assert summary["peak_parallel_jobs"] == 2


def test_the_wall_clock_of_a_run_is_the_span_of_the_run(tmp_path):
    """The span of the run and the slowest job are two different numbers.

    A plan that puts five jobs in parallel predicts the wall clock of the
    slowest one. A cluster that gives the jobs one at a time makes the run
    last five times longer, and the homework asks what the run really
    took.
    """
    from datetime import datetime, timedelta, timezone

    run = tmp_path / "run"
    run.mkdir(parents=True, exist_ok=True)
    start = datetime(2026, 12, 15, 18, 41, 37, tzinfo=timezone.utc)
    for shard, offset in enumerate((0, 600)):
        log = EventLog(run / f"shard-{shard}.events.jsonl")
        log.append(
            Event(
                record_id=f"o0{shard + 1}",
                stage="illustration",
                seconds=100.0,
                at=(start + timedelta(seconds=offset + 100)).isoformat(),
            )
        )
    summary = summarise(run)
    assert summary["actual_wall_s"] == pytest.approx(700.0)
    assert summary["slowest_job_s"] == pytest.approx(100.0)
    assert summary["actual_wall_s"] > summary["slowest_job_s"]


def test_the_resume_does_not_regenerate_what_was_already_done(tmp_path):
    """The proof of the resume: nothing done before the kill is made again."""
    run = tmp_path / "run"
    run.mkdir(parents=True, exist_ok=True)
    write_log(
        run / "shard-0.events.jsonl",
        [
            event("o01", "illustration", 1.2, attempt=1),
            event("o02", "illustration", 1.3, attempt=1),
            event("o03", "illustration", 1.1, attempt=2),
            event("o04", "illustration", 1.4, attempt=2),
        ],
    )
    summary = summarise(run)
    resume = summary["resume"]
    assert resume["done_before_interruption"] == 2
    assert resume["regenerated_after_resume"] == 0
    assert resume["attempts"] == 2


def test_a_record_that_is_made_again_after_the_resume_is_counted(tmp_path):
    """The proof has to be able to fail, or it proves nothing."""
    run = tmp_path / "run"
    run.mkdir(parents=True, exist_ok=True)
    write_log(
        run / "shard-0.events.jsonl",
        [
            event("o01", "illustration", 1.2, attempt=1),
            event("o01", "illustration", 1.3, attempt=2),
            event("o02", "illustration", 1.4, attempt=2),
        ],
    )
    summary = summarise(run)
    assert summary["resume"]["regenerated_after_resume"] == 1
    assert summary["resume"]["regenerated"] == ["o01"]


def test_the_pictures_saved_before_the_kill_are_not_drawn_again(tmp_path):
    """The proof the submission form asks for, in pictures and not records.

    A record that was interrupted in the middle of its clip is made again
    after the resume, and the picture under that clip is not: the worker
    asks the disk before it draws. The two counts are therefore
    different, and the form asks for the second one.
    """
    run = tmp_path / "run"
    run.mkdir(parents=True, exist_ok=True)
    write_log(
        run / "shard-0.events.jsonl",
        [
            event("o01", "illustration", 1.2, attempt=1),
            event("o01", "first_frame", 0.2, attempt=1),
            event("o01", "clip", 186.0, attempt=1),
            event("o02", "illustration", 1.3, attempt=1),
            event("o02", "clip", 186.0, attempt=2),
        ],
    )
    summary = summarise(run)
    resume = summary["resume"]
    # the record that was finished before the kill, and the pictures
    # that were saved before it: three of them, the picture of the
    # interrupted record among them
    assert resume["done_before_interruption"] == 1
    assert resume["pictures_before_interruption"] == 3
    # and none of them was drawn again
    assert resume["pictures_drawn_again"] == 0
    assert resume["regenerated_after_resume"] == 0


def test_a_picture_that_is_drawn_again_after_the_resume_is_counted(tmp_path):
    """The picture count has to be able to fail, or it proves nothing."""
    run = tmp_path / "run"
    run.mkdir(parents=True, exist_ok=True)
    write_log(
        run / "shard-0.events.jsonl",
        [
            event("o01", "illustration", 1.2, attempt=1),
            event("o01", "illustration", 1.3, attempt=2),
        ],
    )
    summary = summarise(run)
    assert summary["resume"]["pictures_drawn_again"] == 1
    assert summary["resume"]["pictures_drawn_again_ids"] == ["o01:illustration"]

def test_the_pictures_saved_before_the_kill_are_not_drawn_again(tmp_path):
    """The proof the submission form asks for, in pictures and not records.

    A record that was interrupted in the middle of its clip is made again
    after the resume, and the pictures under that clip are not: the worker
    asks the disk before it draws. The record was therefore never done
    before the kill, and it is not one of the items that were done.
    """
    run = tmp_path / "run"
    run.mkdir(parents=True, exist_ok=True)
    write_log(
        run / "shard-0.events.jsonl",
        [
            event("o01", "illustration", 1.2, attempt=1),
            event("o01", "first_frame", 0.2, attempt=1),
            event("o01", "clip", 186.0, attempt=1),
            event("o02", "illustration", 1.3, attempt=1),
            event("o02", "first_frame", 0.2, attempt=1),
            event("o02", "clip", 186.0, attempt=2),
        ],
    )
    plan = build_plan(RECORDS, ["o01", "o02"], "test", shards=1, video_count=2)
    summary = summarise(run, plan=plan)
    resume = summary["resume"]
    # one record was finished before the kill: its clip was done
    assert resume["done_before_interruption"] == 1
    assert resume["regenerated_after_resume"] == 0
    # four pictures were saved before the kill, and none of them was
    # drawn again: the clip of the interrupted record is not a picture
    assert resume["pictures_before_interruption"] == 4
    assert resume["pictures_drawn_again"] == 0


def test_a_record_that_was_interrupted_is_not_one_of_the_items_that_were_done(
    tmp_path,
):
    """The item count is the count of the records that were finished.

    A record that was interrupted in the middle of its clip was not done
    before the kill, so it is not in the count of the items that were,
    and the resume making it again is not a failure of the resume.
    """
    run = tmp_path / "run"
    run.mkdir(parents=True, exist_ok=True)
    write_log(
        run / "shard-0.events.jsonl",
        [
            event("o01", "illustration", 1.2, attempt=1),
            event("o01", "first_frame", 0.2, attempt=1),
            event("o01", "clip", 186.0, attempt=1),
            event("o02", "illustration", 1.3, attempt=1),
            event("o02", "first_frame", 0.2, attempt=1),
            event("o02", "clip", 186.0, attempt=2),
        ],
    )
    plan = build_plan(RECORDS, ["o01", "o02"], "test", shards=1, video_count=2)
    summary = summarise(run, plan=plan)
    assert summary["resume"]["done_before_interruption"] == 1
    assert summary["resume"]["regenerated_after_resume"] == 0


def test_a_picture_that_is_drawn_again_after_the_resume_is_counted(tmp_path):
    """The picture count has to be able to fail, or it proves nothing."""
    run = tmp_path / "run"
    run.mkdir(parents=True, exist_ok=True)
    write_log(
        run / "shard-0.events.jsonl",
        [
            event("o01", "illustration", 1.2, attempt=1),
            event("o01", "illustration", 1.3, attempt=2),
        ],
    )
    plan = build_plan(RECORDS, ["o01"], "test", shards=1, video_count=1)
    summary = summarise(run, plan=plan)
    assert summary["resume"]["pictures_drawn_again"] == 1
    assert summary["resume"]["pictures_drawn_again_ids"] == ["o01:illustration"]

def test_a_shard_that_was_not_interrupted_is_not_part_of_the_proof(tmp_path):
    run = tmp_path / "run"
    run.mkdir(parents=True, exist_ok=True)
    write_log(run / "shard-0.events.jsonl", [event("o01", "illustration", 1.2)])
    write_log(
        run / "shard-1.events.jsonl",
        [
            event("o02", "illustration", 1.3, attempt=1),
            event("o03", "illustration", 1.4, attempt=2),
        ],
    )
    summary = summarise(run)
    assert summary["resume"]["done_before_interruption"] == 1
    assert summary["resume"]["interrupted_shards"][0]["shard"] == 1


def test_the_summary_says_why_the_run_stopped(tmp_path):
    run = build_run(tmp_path)
    write_log(
        run / "shard-0.events.jsonl",
        [event("", "limit", 0.0, status="failed", error="the run spent $0.2")],
    )
    summary = summarise(run)
    assert "spent" in summary["stop_reason"]
    assert summary["breaches"][0]["message"] == summary["stop_reason"]


def test_the_summary_is_written_to_the_run_directory(tmp_path):
    run = build_run(tmp_path)
    summary = summarise(run)
    path = save_summary(summary, run)
    written = json.loads(path.read_text(encoding="utf-8"))
    assert written["completed"] == summary["completed"]
    assert written["generated_at"]


def test_a_percentile_is_the_value_at_its_rank(tmp_path):
    """The nearest rank, so that the number can be read off the data."""
    values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    assert percentile(values, 0.5) == 5.0
    assert percentile(values, 0.95) == 10.0
    assert percentile([], 0.5) is None


# --------------------------------------------------------------------------
# The answers of the homework
# --------------------------------------------------------------------------
def test_the_answers_are_written_from_the_summary(tmp_path):
    run = build_run(tmp_path)
    summary = summarise(run)
    text = render_answers(summary)
    assert "Factory Scale Challenge" in text
    assert "not measured" in text or "$" in text
    assert len(text.split("**")) > 10, "the ten questions have to be there"


def test_the_answers_say_what_was_not_measured():
    """A question whose number the run does not have says so."""
    summary = {"run_id": "t"}
    text = render_answers(summary)
    assert "not measured" in text


# --------------------------------------------------------------------------
# The worker
# --------------------------------------------------------------------------
def test_the_worker_skips_a_record_the_log_says_is_done(tmp_path):
    """A resumed job asks the log before it makes anything."""
    from mediagen import worker

    target = tmp_path / "cards" / "o01" / "illustration.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"png")

    events = EventLog(tmp_path / "events.jsonl")
    events.append(event("o01", "illustration", 1.5))

    class Record:
        id = "o01"

    assert worker._already_done(events, Record(), "illustration", target) == 1.5


def test_the_worker_makes_a_record_again_when_the_file_is_not_there(tmp_path):
    """The log can survive a file that was removed."""
    from mediagen import worker

    target = tmp_path / "cards" / "o01" / "illustration.png"
    events = EventLog(tmp_path / "events.jsonl")
    events.append(event("o01", "illustration", 1.5))

    class Record:
        id = "o01"

    assert worker._already_done(events, Record(), "illustration", target) is None


def test_an_asset_is_written_in_a_way_that_a_kill_cannot_leave_half_of(tmp_path):
    """A half written file would be taken for a finished one by the resume."""
    from mediagen import worker

    target = tmp_path / "illustration.png"
    worker._atomic_save(target, lambda temporary: temporary.write_bytes(b"complete"))
    assert target.read_bytes() == b"complete"
    assert list(tmp_path.glob("*.part*")) == []


def test_the_temporary_name_keeps_the_extension(tmp_path):
    """The writers of images and of video read the format out of it.

    A name that ends in ".part" is a name that PIL cannot read a format
    from, and the write fails before the first byte is written. Every
    shard of the first batch run died there.
    """
    from mediagen import worker

    assert (
        worker._temporary_path(tmp_path / "illustration.png").name
        == "illustration.part.png"
    )
    assert worker._temporary_path(tmp_path / "clip.mp4").name == "clip.part.mp4"


def test_an_image_is_written_through_the_atomic_save(tmp_path):
    """The whole path, with the writer that failed on the cluster."""
    image_module = pytest.importorskip("PIL.Image")
    from mediagen import worker

    target = tmp_path / "illustration.png"
    image = image_module.new("RGB", (8, 8), "red")
    worker._atomic_save(target, image.save)
    with image_module.open(target) as saved:
        assert saved.size == (8, 8)
        assert saved.format == "PNG"


def test_a_profile_that_does_not_fit_the_card_is_refused():
    """The clip model decides the card, and the card has to hold it.

    The H100 path needs 80 GB and the cards of this cluster have 48, so a
    run that asks for the wrong profile fails inside the model load with a
    CUDA error that names neither the model nor the card.
    """
    from mediagen import worker
    from mediagen.specs import PROFILES

    assert worker.card_fits(PROFILES["l40s"], 46.0) is True
    assert worker.card_fits(PROFILES["h100"], 46.0) is False
    assert worker.card_fits(PROFILES["h100"], 80.0) is True


def test_the_factory_script_asks_for_the_profile_of_the_card():
    """The cards of this cluster are L40S cards, and the profile has to say so."""
    script = (REPO_ROOT / "scripts" / "run_factory_chui.sh").read_text(encoding="utf-8")
    assert 'PROFILE="${PROFILE:-l40s}"' in script
    assert '--profile "${PROFILE}"' in script


def test_the_limit_of_a_run_is_checked_between_records(tmp_path):
    """The check reads the log of the run, not a number somebody typed in."""
    from mediagen import worker

    events = EventLog(tmp_path / "events.jsonl")
    events.append(event("o01", "illustration", 3600.0))
    guard = {
        "started": 0.0,
        "budget_usd": 0.10,
        "timeout_s": 0.0,
        "price_per_hour": 0.65,
    }
    # The elapsed time is measured against the clock, and the clock of the
    # test is the clock of the process, so the timeout is not set here.
    assert worker._limit_breach(events, guard) is not None
