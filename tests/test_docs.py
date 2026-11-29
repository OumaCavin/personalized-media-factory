"""Tests that the documentation still matches the code.

The homework answers are the artefact a grader reads, and they are full of
numbers. These tests recompute those numbers and look for them in the prose,
which catches the case where a price or a measurement changes and the
document does not.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mediagen import costs, metrics as metrics_mod

REPO_ROOT = Path(__file__).resolve().parents[1]
README = REPO_ROOT / "README.md"
HOMEWORK = REPO_ROOT / "docs" / "module-1-homework.md"
COST_MODEL = REPO_ROOT / "docs" / "cost-model.md"
WALKTHROUGH = REPO_ROOT / "docs" / "module-1-walkthrough.md"

PRICE_PER_HOUR = 4.50
STARTUP_S = 157.7
API_PRICE = 0.2025


@pytest.fixture(scope="module")
def clip():
    document, _ = metrics_mod.load_metrics(
        REPO_ROOT
        / "data"
        / "reference_runs"
        / "course_h100_20kids_2026-11-14.json"
    )
    return costs.analyze_step(
        document,
        step="clip",
        price_per_hour=PRICE_PER_HOUR,
        api_price_per_asset=API_PRICE,
        startup_s=STARTUP_S,
        n_values=(1, 10, 100, 1000),
    )


def test_homework_quotes_the_computed_median(clip):
    assert f"{clip.median_s:.1f} s" in HOMEWORK.read_text(encoding="utf-8")


def test_homework_quotes_the_computed_marginal_cost(clip):
    assert f"${clip.marginal_usd:.4f}" in HOMEWORK.read_text(encoding="utf-8")


def test_homework_quotes_the_computed_cost_at_n_1000(clip):
    assert f"${clip.cost_by_n[1000]:.4f}" in HOMEWORK.read_text(encoding="utf-8")


def test_homework_quotes_the_computed_fixed_cost(clip):
    assert f"${clip.fixed_usd:.4f}" in HOMEWORK.read_text(encoding="utf-8")


def test_homework_quotes_the_computed_breakeven(clip):
    text = HOMEWORK.read_text(encoding="utf-8")
    assert f"{clip.breakeven_assets} assets per run" in text


def test_homework_quotes_the_api_price():
    assert "$0.2025" in HOMEWORK.read_text(encoding="utf-8")


def test_homework_answers_the_modality_question():
    assert "Which modality" in HOMEWORK.read_text(encoding="utf-8")


def test_homework_maps_both_question_sets():
    text = HOMEWORK.read_text(encoding="utf-8")
    assert "Course instructions" in text
    assert "Submission form" in text


def test_cost_model_quotes_the_same_headline_numbers(clip):
    text = COST_MODEL.read_text(encoding="utf-8")
    assert f"${clip.marginal_usd:.4f}" in text
    assert f"${clip.fixed_usd:.4f}" in text
    assert f"{clip.breakeven_assets}" in text


def test_walkthrough_covers_every_instruction_of_the_homework():
    text = WALKTHROUGH.read_text(encoding="utf-8")
    for phrase in (
        "prompts",
        "one startup",
        "preemptible",
        "N = 1000",
        "Learning in Public",
        "Billing -> Usage",
    ):
        assert phrase.lower() in text.lower(), phrase


def test_documented_prices_match_the_price_snapshot():
    prices = json.loads(
        (REPO_ROOT / "data" / "prices" / "nebius_2026-11-23.json").read_text(
            encoding="utf-8"
        )
    )
    h100 = next(
        entry for entry in prices["gpu_prices"] if entry["platform"] == "gpu-h100-sxm"
    )
    assert h100["on_demand_per_hour"] == PRICE_PER_HOUR
    assert f"${PRICE_PER_HOUR:.2f}" in COST_MODEL.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def l40s_clip():
    """The 48 GB path, at the L40S on demand price.

    The clip median is the course's published L40S measurement for the
    smaller Wan model. The load time is not published for that model, so a
    plausible one is used here and the breakeven is checked against it.
    """
    return costs.analyze_step(
        {"steps": {"clip": {"load_s": 300.0, "median_s": 157.49, "latency_s": {}}}},
        step="clip",
        price_per_hour=1.35,
        api_price_per_asset=0.15,
        startup_s=5.0,
    )


def test_cost_model_quotes_the_48_gb_marginal_cost(l40s_clip):
    text = COST_MODEL.read_text(encoding="utf-8")
    assert f"${l40s_clip.marginal_usd:.6f}" in text


def test_cost_model_quotes_the_48_gb_fixed_cost(l40s_clip):
    text = COST_MODEL.read_text(encoding="utf-8")
    assert f"${l40s_clip.fixed_usd:.4f}" in text


def test_cost_model_quotes_the_48_gb_breakeven(l40s_clip):
    text = COST_MODEL.read_text(encoding="utf-8")
    assert str(l40s_clip.breakeven_assets) in text


def test_the_walkthrough_covers_the_cluster_path():
    text = WALKTHROUGH.read_text(encoding="utf-8")
    for phrase in (
        "KENET",
        "Wan2.2-TI2V-5B",
        "$0.15",
        "setup_chui.sh",
        "run_pipeline_chui.sh",
        "scratch",
    ):
        assert phrase in text, phrase


def test_the_homework_answers_cover_the_cluster_path():
    text = HOMEWORK.read_text(encoding="utf-8")
    assert "Wan2.2-TI2V-5B" in text
    assert "KENET" in text


def test_the_cluster_sequence_is_the_same_in_both_documents():
    """The README and the walkthrough have to give the same commands.

    A cluster run is done by copying commands out of one of them, so the two
    must not disagree about the clone, the workspace name or the order.
    """
    readme = README.read_text(encoding="utf-8")
    walkthrough = WALKTHROUGH.read_text(encoding="utf-8")
    for text in (readme, walkthrough):
        assert (
            "git clone https://github.com/OumaCavin/personalized-media-factory.git"
            in text
        )
        assert "personalized-media-factory-workspace" in text
        assert "./scripts/setup_chui.sh" in text
        assert "sbatch scripts/run_pipeline_chui.sh" in text
        assert "~/scratch/mediafactory/runs/" in text


def test_the_later_run_sequence_is_the_same_in_both_documents():
    """A run is repeated, so the second sequence has to agree as well.

    The first run is the one copied out of a document most often, but the
    later runs are the ones that happen on the day, and the two documents
    must not disagree about them.
    """
    readme = README.read_text(encoding="utf-8")
    walkthrough = WALKTHROUGH.read_text(encoding="utf-8")
    for text in (readme, walkthrough):
        assert "git pull origin main" in text
        assert "./scripts/setup_chui.sh --no-gpu-check" in text
        assert "sbatch scripts/run_pipeline_chui.sh" in text
        assert "squeue -u $USER" in text
        assert "logs/pipeline_<jobid>.out" in text
        assert "./scripts/analyze.sh --metrics" in text


def test_the_weight_commands_are_the_same_in_both_documents():
    """Fetching and checking the weights is the recovery path, so it is shared.

    The commands are the ones a reader reaches for when the job says the
    weights are missing, so both documents have to name the same ones and in
    the same order: fetch, then check, then submit.
    """
    readme = README.read_text(encoding="utf-8")
    walkthrough = WALKTHROUGH.read_text(encoding="utf-8")
    for text in (readme, walkthrough):
        assert "source ~/scratch/mediafactory/chui_env.sh" in text
        assert "nohup python scripts/fetch_weights.py" in text
        assert "logs/fetch_weights.log" in text
        assert "python scripts/fetch_weights.py --check-only" in text


def test_the_weights_are_fetched_before_the_job_is_submitted():
    """The job checks the cache in its preflight, so the order is fixed.

    A reader who fetches the weights after submitting has already lost the
    run, because the job ends in its first minute with the cache empty. The
    documents therefore have to state the constraint, not merely happen to
    list the commands in an order.
    """
    for path in (README, WALKTHROUGH):
        text = path.read_text(encoding="utf-8")
        assert "before the job is submitted" in text, (
            f"{path.name} does not say that the weights come first"
        )


def test_the_setup_script_installs_what_its_own_test_step_needs():
    """The last step runs the test suite, so pytest has to be installed.

    Without the dev extra the step reports "No module named pytest" on every
    run, which is a warning that says nothing about the installation.
    """
    setup = (REPO_ROOT / "scripts" / "setup_chui.sh").read_text(encoding="utf-8")
    assert "[gpu,dev]" in setup, "the setup does not install the dev extra"


def test_the_troubleshooting_cover_the_failures_the_cluster_actually_produced():
    """Each failure on the cluster has to be findable in the table.

    Four separate runs on this cluster ended for four separate reasons,
    and a reader who hits one of them should find it by its message rather
    than by knowing which of the bugs caused it.
    """
    text = WALKTHROUGH.read_text(encoding="utf-8")
    for phrase in (
        "the repository could not be found",
        "/data/origins.csv",
        "offline mode is enabled",
        "Your connection to the remote server has been terminated",
        "reports no usable GPU",
    ):
        assert phrase in text, phrase


def test_the_cluster_sequence_never_puts_a_token_in_the_clone():
    """The repository is public, so no credential belongs in the URL.

    A token in a clone URL is written to .git/config in plain text, in the
    home directory of a shared cluster.
    """
    for path in (README, WALKTHROUGH, HOMEWORK):
        text = path.read_text(encoding="utf-8")
        assert "git clone https://github.com/OumaCavin" in text or "ghp_" not in text
        assert "ghp_" not in text
