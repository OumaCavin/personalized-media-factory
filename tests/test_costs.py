"""Tests for the cost model.

The most important tests here are the cross checks: they feed the published
course run files through this project's own cost engine and check that it
reproduces the breakevens the course published. If the engine and the course
agree on three different GPUs, the numbers this project prints can be trusted
on a GPU the course never ran.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pytest

from mediagen import cli, costs, metrics as metrics_mod

REPO_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_RUNS = REPO_ROOT / "data" / "reference_runs"
PRICES = REPO_ROOT / "data" / "prices"

# The machine startup the course measured on one H100 Job on 2026-11-14, and
# used for every GPU in its own cost tables.
STARTUP_S = 157.7

# fal.ai, Wan v2.2 A14B image to video, 480p. Same model as the self hosted
# run, so the comparison is a model comparison and not a quality comparison.
API_PRICE_PER_CLIP = 0.2025


def _reference(name: str) -> dict:
    document, _ = metrics_mod.load_metrics(REFERENCE_RUNS / name)
    return document


def _price(platform: str) -> float:
    data = json.loads((PRICES / "nebius_2026-11-23.json").read_text(encoding="utf-8"))
    for entry in data["gpu_prices"]:
        if entry["platform"] == platform:
            return entry["on_demand_per_hour"]
    raise KeyError(platform)


def test_rate_per_second():
    assert costs.rate_per_second(4.5) == pytest.approx(0.00125)
    assert costs.rate_per_second(3600.0) == pytest.approx(1.0)


def test_marginal_and_fixed_costs_are_additive():
    marginal = costs.marginal_cost_usd(4.5, 76.675)
    fixed = costs.fixed_cost_usd(4.5, STARTUP_S, 1045.976)
    assert marginal == pytest.approx(0.09584375)
    assert fixed == pytest.approx(1.504595)
    # One asset in a run of one costs the fixed part plus the marginal part.
    assert costs.cost_per_asset_usd(fixed, marginal, 1) == pytest.approx(fixed + marginal)


def test_cost_per_asset_falls_with_batch_size():
    marginal = costs.marginal_cost_usd(4.5, 76.675)
    fixed = costs.fixed_cost_usd(4.5, STARTUP_S, 1045.976)
    costs_by_n = {
        n: costs.cost_per_asset_usd(fixed, marginal, n) for n in (1, 10, 100, 1000)
    }
    assert costs_by_n[1] > costs_by_n[10] > costs_by_n[100] > costs_by_n[1000]
    # At N = 1000 the fixed part is 1/1000 of what it was for a single asset.
    assert costs_by_n[1000] == pytest.approx(costs_by_n[1] / 1000 + marginal * 0.999)


def test_breakeven_is_zero_when_the_api_is_cheaper_per_asset():
    marginal = costs.marginal_cost_usd(4.5, 76.675)
    fixed = costs.fixed_cost_usd(4.5, STARTUP_S, 1045.976)
    # The API is cheaper per asset than generating one: self hosting never wins.
    assert costs.breakeven_assets(fixed, marginal, marginal) == 0
    assert costs.breakeven_assets(fixed, marginal, marginal * 0.5) == 0


def test_breakeven_is_at_least_one_asset():
    assert costs.breakeven_assets(0.0, 0.01, 0.5) == 1


@pytest.mark.parametrize(
    ("run_file", "platform", "expected"),
    [
        ("course_h100_20kids_2026-11-14.json", "gpu-h100-sxm", 15),
        ("course_h200_20kids_2026-11-14.json", "gpu-h200-sxm", 12),
        (
            "course_rtxpro6000_20kids_2026-11-14.json",
            "gpu-rtx6000-a",
            3,
        ),
    ],
)
def test_engine_reproduces_the_published_breakevens(run_file, platform, expected):
    """Cross check against the breakevens the course published.

    The course published 15 clips per run on an H100, 12 on an H200 and 3 on an
    RTX PRO 6000, all at regular prices against the same fal.ai price.
    """
    document = _reference(run_file)
    analysis = costs.analyze_step(
        document,
        step="clip",
        price_per_hour=_price(platform),
        api_price_per_asset=API_PRICE_PER_CLIP,
        startup_s=STARTUP_S,
    )
    assert analysis.breakeven_assets == expected


def test_engine_reproduces_the_published_spot_price_breakeven():
    """The course published 5 clips per run at its 2026-11-14 spot snapshot."""
    document = _reference("course_h100_20kids_2026-11-14.json")
    analysis = costs.analyze_step(
        document,
        step="clip",
        price_per_hour=2.07,
        api_price_per_asset=API_PRICE_PER_CLIP,
        startup_s=STARTUP_S,
    )
    assert analysis.breakeven_assets == 5


def test_engine_reproduces_the_published_cost_at_n_200():
    """The course published about $0.10 per clip at N = 200 on an H100."""
    document = _reference("course_h100_20kids_2026-11-14.json")
    analysis = costs.analyze_step(
        document,
        step="clip",
        price_per_hour=4.50,
        api_price_per_asset=API_PRICE_PER_CLIP,
        startup_s=STARTUP_S,
        n_values=(200,),
    )
    assert analysis.cost_by_n[200] == pytest.approx(0.10, abs=0.005)


def test_cheaper_gpu_can_beat_a_faster_one():
    """Cost per asset is price times time, not time alone.

    The RTX PRO 6000 is slower per clip than the H100 but much cheaper per
    hour, so at a small batch size it produces a cheaper clip.
    """
    h100 = costs.analyze_step(
        _reference("course_h100_20kids_2026-11-14.json"),
        step="clip",
        price_per_hour=4.50,
        startup_s=STARTUP_S,
        n_values=(20,),
    )
    rtx = costs.analyze_step(
        _reference("course_rtxpro6000_20kids_2026-11-14.json"),
        step="clip",
        price_per_hour=1.80,
        startup_s=STARTUP_S,
        n_values=(20,),
    )
    assert rtx.median_s > h100.median_s
    assert rtx.cost_by_n[20] < h100.cost_by_n[20]


def test_api_price_is_computed_from_frames_and_fps():
    api_prices = json.loads(
        (PRICES / "per_call_api_2026-11-29.json").read_text(encoding="utf-8")
    )
    service = next(
        entry
        for entry in api_prices["services"]
        if entry["endpoint_id"] == "fal-ai/wan/v2.2-a14b/image-to-video"
    )
    price = costs.api_price_for_clip(service, num_frames=81, fps=16)
    # 81 frames at 16 frames per video second is 5.0625 seconds.
    assert price == pytest.approx(5.0625 * 0.04)
    assert price == pytest.approx(API_PRICE_PER_CLIP)


def test_a_flat_per_video_price_does_not_scale_with_the_length():
    """The smaller Wan model is priced per clip, not per second."""
    api_prices = json.loads(
        (PRICES / "per_call_api_2026-11-29.json").read_text(encoding="utf-8")
    )
    service = next(
        entry
        for entry in api_prices["services"]
        if entry["endpoint_id"] == "fal-ai/wan/v2.2-5b/image-to-video"
    )
    assert service["price_per_video"] == 0.15
    assert costs.api_price_for_clip(service, num_frames=121, fps=24) == pytest.approx(0.15)
    assert costs.api_price_for_clip(service, num_frames=81, fps=24) == pytest.approx(0.15)


def test_the_api_endpoint_is_chosen_by_the_clip_model_the_run_used():
    """A comparison is only fair when both sides run the same model."""
    api_prices = json.loads(
        (PRICES / "per_call_api_2026-11-29.json").read_text(encoding="utf-8")
    )
    args = argparse.Namespace(
        api_endpoint="fal-ai/wan/v2.2-a14b/image-to-video", resolution="480p"
    )
    on_48_gb = {
        "config": {
            "clip_model": (
                "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
                "@b8fff7315c768468a5333511427288870b2e9635"
            ),
            "video": {"num_frames": 121, "fps": 24},
        }
    }
    service, frames, fps = cli._select_api_service(on_48_gb, api_prices, args)
    assert service["endpoint_id"] == "fal-ai/wan/v2.2-5b/image-to-video"
    assert (frames, fps) == (121, 24)

    on_80_gb = {
        "config": {
            "clip_model": (
                "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
                "@596658fd9ca6b7b71d5057529bbf319ecbc61d74"
            ),
            "video": {"num_frames": 81, "fps": 16},
        }
    }
    service, frames, fps = cli._select_api_service(on_80_gb, api_prices, args)
    assert service["endpoint_id"] == "fal-ai/wan/v2.2-a14b/image-to-video"
    assert (frames, fps) == (81, 16)


def test_a_run_without_a_clip_model_falls_back_to_the_named_endpoint():
    """The published course run files carry no model, so the default is used."""
    api_prices = json.loads(
        (PRICES / "per_call_api_2026-11-29.json").read_text(encoding="utf-8")
    )
    args = argparse.Namespace(
        api_endpoint="fal-ai/wan/v2.2-a14b/image-to-video", resolution="480p"
    )
    service, frames, fps = cli._select_api_service({}, api_prices, args)
    assert service["endpoint_id"] == "fal-ai/wan/v2.2-a14b/image-to-video"
    assert (frames, fps) == (81, 16)


def test_the_48_gb_breakeven_against_the_flat_api_price():
    """The 48 GB path: the course's L40S median against fal.ai's flat price.

    The clip model load time is not published for this model, so the breakeven
    is checked at a plausible load rather than quoted as one number.
    """
    median = 157.49
    for price, expected in ((1.35, 2), (1.5484, 2)):
        marginal = costs.marginal_cost_usd(price, median)
        fixed = costs.fixed_cost_usd(price, 5.0, 300.0)
        assert costs.breakeven_assets(fixed, marginal, 0.15) == expected
        # The clip takes twice as long on the smaller card and still costs less
        # per asset, because the card is more than three times cheaper per
        # hour. The fixed part is far smaller too, which is the whole point
        # of the cluster path.
        assert marginal < costs.marginal_cost_usd(4.50, 76.675)
        assert fixed < costs.fixed_cost_usd(4.50, 157.7, 1045.976)


def test_step_median_prefers_the_recorded_median():
    step = {"median_s": 76.675, "latency_s": {"a": 1.0, "b": 2.0}}
    assert costs.step_median_seconds(step) == pytest.approx(76.675)


def test_step_median_falls_back_to_the_latency_values():
    step = {"latency_s": {"a": 1.0, "b": 3.0, "c": 5.0}}
    assert costs.step_median_seconds(step) == pytest.approx(3.0)


def test_step_median_raises_when_there_is_nothing_to_read():
    with pytest.raises(ValueError):
        costs.step_median_seconds({"latency_s": {}})


def test_unknown_step_is_reported_with_the_available_ones():
    with pytest.raises(KeyError) as error:
        costs.analyze_step(
            _reference("course_h100_20kids_2026-11-14.json"),
            step="nope",
            price_per_hour=4.50,
        )
    assert "clip" in str(error.value)


def test_reference_runs_all_carry_provenance():
    for path in sorted(REFERENCE_RUNS.glob("*.json")):
        if path.name.endswith(".provenance.json"):
            continue
        _, provenance = metrics_mod.load_metrics(path)
        assert provenance.source == metrics_mod.COURSE_REFERENCE_RUN
        assert provenance.measured_by
        assert provenance.url


def test_own_run_provenance_does_not_warn(capsys):
    metrics_mod.warn_if_not_own_run(metrics_mod.new_provenance())
    assert capsys.readouterr().out == ""


# ---------------------------------------------------------------------------
# Several runs of the same step
# ---------------------------------------------------------------------------


def _own_run(name: str) -> dict:
    document, _ = metrics_mod.load_metrics(REPO_ROOT / "data" / "own_runs" / name)
    return document


def test_one_run_summarises_to_the_same_numbers_as_the_single_run_analysis():
    """The summary of one run is the analysis of that run.

    Otherwise the multi run path would be a second cost model, and the two
    would drift apart without anybody noticing.
    """
    document = _own_run("chui_l40s_2026-11-29.json")
    single = costs.analyze_step(
        document,
        step="clip",
        price_per_hour=1.35,
        api_price_per_asset=0.15,
        startup_s=document["startup_s"],
    )
    summary = costs.summarize_runs(
        [document],
        step="clip",
        price_per_hour=1.35,
        api_price_per_asset=0.15,
        startup_s=document["startup_s"],
    )
    assert summary.runs == 1
    assert summary.median_s == pytest.approx(single.median_s)
    assert summary.load_s == pytest.approx(single.load_s)
    assert summary.startup_s == pytest.approx(105.0)
    assert summary.marginal_usd == pytest.approx(single.marginal_usd)
    assert summary.fixed_usd == pytest.approx(single.fixed_usd)
    assert summary.breakeven_assets == single.breakeven_assets
    assert summary.cost_by_n[1000] == pytest.approx(single.cost_by_n[1000])


def test_two_runs_are_summarised_by_the_median_and_keep_the_range():
    """The figures are the median of the runs, and the range stays visible.

    The two runs of this project are the interesting case: they agree on the
    marginal cost and disagree on the startup by a factor of four, so a
    summary that kept only the median would hide the finding.
    """
    runs = [
        _own_run("chui_l40s_2026-11-29.json"),
        _own_run("chui_l40s_2026-12-02.json"),
    ]
    summary = costs.summarize_runs(
        runs,
        step="clip",
        price_per_hour=1.35,
        api_price_per_asset=0.15,
    )
    assert summary.runs == 2
    # The startup and the load are the medians of the runs.
    assert summary.startup_s == pytest.approx(264.0)
    assert summary.load_s == pytest.approx(159.5515)
    # The median per asset time is the median of every measurement of every
    # run, which is the statistic the course uses on a single run.
    assert summary.median_s == pytest.approx(186.676, abs=0.001)
    # The range says what the cluster did to the numbers.
    assert summary.ranges["startup_s"] == (105.0, 423.0)
    assert summary.ranges["load_s"] == (147.566, 171.537)
    assert summary.ranges["median_s"] == (186.305, 186.781)
    # And the money follows the median.
    assert summary.marginal_usd == pytest.approx(186.676 * 1.35 / 3600)
    assert summary.fixed_usd == pytest.approx((264.0 + 159.5515) * 1.35 / 3600)
    assert summary.breakeven_assets == 2


def test_each_run_keeps_its_own_startup():
    """One run's startup must not be written over another's.

    The runs on this cluster are four days apart and their startups are 105 s
    and 423 s. A summary that took the startup of the first run for both
    would price the cold run as if it were warm.
    """
    runs = [
        _own_run("chui_l40s_2026-11-29.json"),
        _own_run("chui_l40s_2026-12-02.json"),
    ]
    warm = costs.summarize_runs([runs[0]], step="clip", price_per_hour=1.35)
    cold = costs.summarize_runs([runs[1]], step="clip", price_per_hour=1.35)
    assert warm.startup_s == pytest.approx(105.0)
    assert cold.startup_s == pytest.approx(423.0)
    assert warm.fixed_usd < cold.fixed_usd


def test_an_explicit_startup_overrides_every_run():
    """A startup measured from outside the runs wins over the runs' own."""
    runs = [
        _own_run("chui_l40s_2026-11-29.json"),
        _own_run("chui_l40s_2026-12-02.json"),
    ]
    summary = costs.summarize_runs(
        runs,
        step="clip",
        price_per_hour=1.35,
        startup_s=157.7,
    )
    assert summary.startup_s == pytest.approx(157.7)


def test_a_startup_per_run_is_accepted():
    """One startup per run is how the two runs keep their own."""
    runs = [
        _own_run("chui_l40s_2026-11-29.json"),
        _own_run("chui_l40s_2026-12-02.json"),
    ]
    summary = costs.summarize_runs(
        runs,
        step="clip",
        price_per_hour=1.35,
        startup_s=[105.0, 423.0],
    )
    assert summary.startup_s == pytest.approx(264.0)


def test_a_startup_for_the_wrong_number_of_runs_is_refused():
    """A silent mismatch would price the runs against the wrong startup."""
    runs = [
        _own_run("chui_l40s_2026-11-29.json"),
        _own_run("chui_l40s_2026-12-02.json"),
    ]
    with pytest.raises(ValueError):
        costs.summarize_runs(
            runs,
            step="clip",
            price_per_hour=1.35,
            startup_s=[105.0],
        )


def test_summarising_a_step_a_run_does_not_have_is_reported():
    """The error names the step that is missing and the ones that are there."""
    runs = [_own_run("chui_l40s_2026-11-29.json")]
    with pytest.raises(KeyError) as error:
        costs.summarize_runs(runs, step="nope", price_per_hour=1.35)
    assert "clip" in str(error.value)


def test_summarising_nothing_is_refused():
    with pytest.raises(ValueError):
        costs.summarize_runs([], step="clip", price_per_hour=1.35)


def test_the_same_run_given_twice_is_counted_once():
    """A run that is already in the set must not be counted twice.

    It is easy to ask for a run that is already there, and a run counted
    twice pulls the median towards it, which would quietly change every
    figure in the answers.
    """
    import os
    import subprocess
    import sys

    path = REPO_ROOT / "data" / "own_runs" / "chui_l40s_2026-11-29.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "mediagen",
            "analyze",
            "--metrics",
            str(path),
            "--metrics",
            str(path),
        ],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
    )
    assert result.returncode == 0, result.stderr
    assert "runs    : 1" in result.stdout


def _analyze(*paths: Path) -> str:
    """Run the analysis over the given metrics files and return its output."""
    import os
    import subprocess
    import sys

    command = [sys.executable, "-m", "mediagen", "analyze"]
    for path in paths:
        command += ["--metrics", str(path)]
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_a_copy_of_a_run_is_the_same_run():
    """The file the job wrote and the analysis input are one run.

    They are two files under one run id, and the file the job wrote is
    what a reader has on the cluster. Counting it twice would pull the
    median towards that run and quietly change every figure.
    """
    analysis_input = REPO_ROOT / "data" / "own_runs" / "chui_l40s_2026-12-02.json"
    the_file_the_job_wrote = REPO_ROOT / "data" / "own_runs" / "raw" / "chui-20261202.metrics.json"
    output = _analyze(analysis_input, the_file_the_job_wrote)
    assert "runs    : 1" in output


def test_the_analysis_script_names_the_runs_it_analyses(tmp_path):
    """The line the script prints is the set of runs, not the default set.

    It was wrong once: it named the runs in the repository while the
    command line was the one analysed, which is how a reader came to think
    that a --metrics replaced the set rather than adding to it.
    """
    import os
    import subprocess

    result = subprocess.run(
        [
            "bash",
            str(REPO_ROOT / "scripts" / "analyze.sh"),
            "--metrics",
            str(REPO_ROOT / "data" / "own_runs" / "raw" / "chui-20261202.metrics.json"),
        ],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env={**os.environ, "OUTPUT": str(tmp_path / "answers.md")},
    )
    assert result.returncode == 0, result.stderr
    line = next(
        line for line in result.stdout.splitlines() if line.startswith("==> analysing")
    )
    assert "chui_l40s_2026-11-29.json" in line
    assert "chui-20261202.metrics.json" in line
