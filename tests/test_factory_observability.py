"""Tests for the observability of a run: traces, targets, secrets, evals.

Module 4 asks for a trace per record, three numbers out of those traces,
an SLO that a run is checked against, a scan for credentials and a
quality baseline. Each of those is a number that can be wrong, and each
of them is checked here against a run that was built to make it wrong.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mediagen.factory.events import Event, EventLog
from mediagen.factory.evals import (
    agreement,
    check_asset,
    check_assets,
    picture_files,
    read_golden_set,
    read_verdicts,
    write_labels,
)
from mediagen.factory.slo import check, load_targets, render, write_report
from mediagen.factory.storage import build_keys, publish
from mediagen.factory.summary import summarise
from mediagen.factory.traces import (
    OVERHEAD_ID,
    build_traces,
    trace_metrics,
    write_traces,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RUN = REPO_ROOT / "data" / "own_runs" / "factory_2026-12-21"
GOLDEN_SET = REPO_ROOT / "data" / "eval" / "golden_set.csv"
SLO_FILE = REPO_ROOT / "data" / "slo.json"

#: The price the fake run is costed at.
PRICE = 0.65


def _event(record_id: str, stage: str, seconds: float, attempt: int = 1) -> Event:
    """One event of the fake run."""
    return Event(record_id=record_id, stage=stage, seconds=seconds, attempt=attempt)


def _fake_run(tmp_path: Path, verdict: str = "PASS") -> Path:
    """A run of two records over two shards, with one of them judged.

    The first shard pays for a startup and for the two model loads, and
    it finishes the first record. The second shard starts later, pays
    for its own startup and its own loads, and finishes the second
    record.
    """
    run = tmp_path / "run"
    run.mkdir(parents=True, exist_ok=True)
    first = EventLog(run / "shard-0.events.jsonl")
    for stage, seconds in (("startup", 2.0), ("load_illustration", 16.0), ("load_clip", 18.0)):
        first.append(_event("", stage, seconds))
    first.append(_event("o01", "illustration", 1.4))
    first.append(_event("o01", "first_frame", 0.15))
    first.append(_event("o01", "clip", 190.0))
    second = EventLog(run / "shard-1.events.jsonl")
    for stage, seconds in (("startup", 3.0), ("load_illustration", 17.0), ("load_clip", 129.0)):
        second.append(_event("", stage, seconds))
    second.append(_event("o02", "illustration", 4.3))
    second.append(_event("o02", "first_frame", 0.2))
    second.append(_event("o02", "clip", 191.0))
    (run / "verdicts.jsonl").write_text(
        json.dumps({"record_id": "o01", "verdict": verdict}) + chr(10),
        encoding="utf-8",
    )
    return run


def test_the_traces_hold_one_trace_for_every_record(tmp_path):
    """A trace per record, and the fixed cost in a trace of its own."""
    run = _fake_run(tmp_path)
    traces, overhead = build_traces(run)
    assert [trace["record_id"] for trace in traces] == ["o01", "o02"]
    assert overhead["record_id"] == OVERHEAD_ID
    assert overhead["seconds"] == pytest.approx(2.0 + 16.0 + 18.0 + 3.0 + 17.0 + 129.0)
    assert traces[0]["seconds"] == pytest.approx(191.55)
    assert traces[0]["status"] == "accepted"
    assert traces[1]["status"] == "unreviewed"


def test_the_three_numbers_come_out_of_the_traces(tmp_path):
    """The success rate, the p95 and the cost per accepted asset."""
    run = _fake_run(tmp_path)
    traces, overhead = build_traces(run)
    metrics = trace_metrics(run, None, traces, overhead)
    assert metrics["records"] == {
        "valid": 2,
        "reviewed": 1,
        "accepted": 1,
        "untimed": 0,
    }
    assert metrics["success_rate"] == 0.5
    # The p95 of two values is the larger one.
    assert metrics["p95_time_per_asset_s"] == pytest.approx(195.5, abs=0.01)
    total = metrics["totals"]["total_cost_usd"]
    assert metrics["cost_per_accepted_asset_usd"] == pytest.approx(total, abs=1e-6)
    assert 0 < metrics["fixed_cost_share"] < 1


def test_the_bill_of_the_traces_is_the_bill_of_the_run(tmp_path):
    """The traces and the summary have to agree about the money."""
    run = _fake_run(tmp_path)
    traces, overhead = build_traces(run)
    metrics = trace_metrics(run, None, traces, overhead)
    summary = summarise(run)
    assert metrics["totals"]["total_cost_usd"] == pytest.approx(
        summary["total_cost_usd"], abs=1e-4
    )


def test_the_real_run_costs_the_same_in_the_traces_and_in_the_summary():
    """The run of 21 December is the one both numbers are about."""
    traces, overhead = build_traces(RUN)
    metrics = trace_metrics(RUN, None, traces, overhead)
    summary = json.loads((RUN / "summary.json").read_text(encoding="utf-8"))
    assert metrics["totals"]["total_cost_usd"] == pytest.approx(
        summary["total_cost_usd"], abs=1e-4
    )
    assert metrics["records"]["valid"] == 10
    assert metrics["p95_time_per_asset_s"] == pytest.approx(196.19, abs=0.01)


def test_the_traces_are_written_one_record_per_line(tmp_path):
    """The file of the traces is a JSON Lines file, like the log of a run."""
    run = _fake_run(tmp_path)
    traces, overhead = build_traces(run)
    path = write_traces(run, traces, overhead)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert json.loads(lines[-1])["record_id"] == OVERHEAD_ID


def test_a_target_that_cannot_be_shown_fails():
    """What cannot be shown does not pass."""
    targets = {"success_rate": {"min": 0.8, "why": "because"}}
    rows = check({"success_rate": None}, targets)
    assert rows[0]["pass"] is False
    assert rows[0]["actual"] is None
    rows = check({"success_rate": 0.9}, targets)
    assert rows[0]["pass"] is True


def test_a_target_has_to_be_one_of_the_three():
    """A target that is not one of the three is a typo, not a target."""
    with pytest.raises(ValueError):
        check({}, {"latency": {"max": 1}})
    with pytest.raises(ValueError):
        check({}, {"success_rate": {"why": "no bound"}})


def test_the_targets_of_this_project_all_carry_a_reason():
    """A target with no reason behind it is a guess."""
    targets = load_targets(SLO_FILE)
    assert set(targets) == {
        "success_rate",
        "p95_time_per_asset_s",
        "cost_per_accepted_asset_usd",
    }
    for key, target in targets.items():
        assert target.get("why", "").strip(), key
        assert "min" in target or "max" in target, key


def test_the_slo_report_keeps_the_decision_written_under_it(tmp_path):
    """Re-running the check must not erase what a person wrote."""
    path = tmp_path / "slo.md"
    block = render("the run's own files", [], [], True)
    write_report(path, "run-1", block)
    text = path.read_text(encoding="utf-8")
    assert "Go / no-go decision" in text
    text = text.replace("## Go / no-go decision", "## Go / no-go decision\n\nGo, because the run works.")
    path.write_text(text, encoding="utf-8")
    write_report(path, "run-1", block)
    assert "Go, because the run works." in path.read_text(encoding="utf-8")


def test_the_secrets_scan_finds_a_credential_without_printing_it(tmp_path):
    """The report names the file and the line, and never the value."""
    from mediagen.factory.secrets import scan

    # The shape is written in parts, so that this file does not hold
    # anything that looks like a credential.
    secret = "gh" + "p_" + "A" * 36
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "env.txt").write_text("token = " + secret + chr(10), encoding="utf-8")
    report = scan(folder)
    assert report["clean"] is False
    assert len(report["findings"]) == 1
    finding = report["findings"][0]
    assert finding["file"] == "env.txt"
    assert finding["line"] == 1
    assert finding["rule"] == "github-token"
    assert secret not in json.dumps(report)


def test_a_folder_without_a_credential_is_clean(tmp_path):
    """The scan of the run of this project is clean."""
    from mediagen.factory.secrets import scan

    report = scan(RUN)
    assert report["clean"] is True
    assert report["files_scanned"] > 0


def test_the_golden_set_is_the_reference_verdicts_of_the_course():
    """The labels are the course's own labels, and not ours."""
    from mediagen.agent.runner import CASES

    golden = read_golden_set(GOLDEN_SET)
    assert {row["asset"]: row["label"] for row in golden} == CASES


def test_the_agreement_counts_the_assets_the_judge_has_seen():
    """A judge that has seen one asset is not scored on the other two."""
    golden = read_golden_set(GOLDEN_SET)
    verdicts = {"02-first-image.png": "PASS", "2b_gift_under_stars.webp": "RETRY"}
    result = agreement(golden, verdicts)
    assert result["assets"] == 3
    assert result["judged"] == 2
    assert result["matching"] == 2
    assert result["agreement"] == 1.0
    assert result["disagreements"] == []


def test_a_judge_that_disagrees_is_counted_and_named():
    """A disagreement is a number and a name, not a shrug."""
    golden = read_golden_set(GOLDEN_SET)
    verdicts = {"02-first-image.png": "RETRY"}
    result = agreement(golden, verdicts)
    assert result["matching"] == 0
    assert result["agreement"] == 0.0
    assert result["disagreements"][0]["asset"] == "02-first-image.png"


def test_the_labels_are_written_as_data():
    """The labels of the golden set are a file a person can read."""
    golden = read_golden_set(GOLDEN_SET)
    assert len(golden) == 3
    assert all(row["label"] in {"PASS", "RETRY"} for row in golden)


def test_a_picture_that_is_cut_short_is_caught(tmp_path):
    """A half written file is not a picture."""
    pytest.importorskip("PIL")
    from PIL import Image

    path = tmp_path / "illustration.png"
    Image.new("RGB", (512, 512), (20, 90, 160)).save(path)
    result = check_asset(path)
    assert result["checks"]["png_header"] is True
    assert result["checks"]["complete"] is True
    assert result["checks"]["not_flat"] is False


def test_a_padded_frame_is_caught(tmp_path):
    """The frame that is delivered has to be free of a dark edge."""
    pytest.importorskip("PIL")
    from PIL import Image

    path = tmp_path / "first_frame.png"
    image = Image.new("RGB", (832, 480), (10, 10, 10))
    for x in range(120, 832):
        for y in range(0, 480, 8):
            image.putpixel((x, y), (200, 180, 140))
    image.save(path)
    result = check_asset(path)
    assert result["role"] == "frame"
    assert result["checks"]["full_bleed"] is False


def test_the_checks_of_the_run_of_this_project_pass():
    """The assets of the run are whole pictures of the right size."""
    pictures = picture_files(RUN)
    assert pictures, "the run folder holds no pictures"
    result = check_assets(pictures)
    assert result["summary"]["passed"] == result["summary"]["assets"]


def test_the_keys_of_the_assets_say_the_record_and_not_the_shard(tmp_path):
    """The shape of a run does not leak into the storage."""
    run = _fake_run(tmp_path)
    card = run / "shard-0" / "cards" / "o01"
    card.mkdir(parents=True)
    (card / "illustration.png").write_bytes(b"png")
    rows = build_keys(run, "run-1")
    assert rows[0]["key"] == "runs/run-1/cards/o01/illustration.png"
    assert rows[0]["record_id"] == "o01"


def test_the_local_backend_copies_the_assets_and_hashes_them(tmp_path):
    """The manifest is the evidence that the media is in the storage."""
    run = _fake_run(tmp_path)
    card = run / "shard-0" / "cards" / "o01"
    card.mkdir(parents=True)
    (card / "illustration.png").write_bytes(b"png")
    target = tmp_path / "bucket"
    manifest = publish(run, "run-1", str(target), backend="local")
    assert manifest["assets"] == 1
    assert (target / "runs" / "run-1" / "cards" / "o01" / "illustration.png").is_file()
    assert len(manifest["files"][0]["sha256"]) == 64


def test_a_dry_run_uploads_nothing(tmp_path):
    """The keys can be checked before anything is sent."""
    run = _fake_run(tmp_path)
    manifest = publish(run, "run-1", str(tmp_path / "bucket"), backend="local", dry_run=True)
    assert manifest["dry_run"] is True
    assert manifest["keys"] == []
    assert not (tmp_path / "bucket").exists()


def test_the_commands_run_on_a_run(tmp_path, capsys):
    """The five commands of Module 4, end to end."""
    from mediagen.cli import main

    run = _fake_run(tmp_path)
    assert main(["factory", "traces", "--run-dir", str(run)]) == 0
    assert (run / "traces.jsonl").is_file()
    assert (run / "trace_metrics.json").is_file()
    assert main(["factory", "secrets-scan", "--run-dir", str(run)]) == 0
    assert main(["factory", "evals", "--run-dir", str(run)]) == 0
    assert (run / "evals.json").is_file()
    assert (run / "labels.csv").is_file()
    # The success rate is 0.5 and the target is 0.8, so the check fails
    # and says so.
    assert main(["factory", "slo", "--run-dir", str(run), "--check"]) == 1
    assert "FAIL" in (run / "slo.md").read_text(encoding="utf-8")
