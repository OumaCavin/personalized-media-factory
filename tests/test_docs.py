"""Tests that the documentation still matches the code.

The homework answers are the artefact a grader reads, and they are full of
numbers. These tests recompute those numbers and look for them in the prose,
which catches the case where a price or a measurement changes and the
document does not.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import pytest

from mediagen import costs, metrics as metrics_mod

REPO_ROOT = Path(__file__).resolve().parents[1]
README = REPO_ROOT / "README.md"
HOMEWORK = REPO_ROOT / "docs" / "module-1-homework.md"
COST_MODEL = REPO_ROOT / "docs" / "cost-model.md"
WALKTHROUGH = REPO_ROOT / "docs" / "module-1-walkthrough.md"
MODULE3_HOMEWORK = REPO_ROOT / "docs" / "module-3-homework.md"
MODULE3_ANSWERS = REPO_ROOT / "docs" / "homework-3-answers.generated.md"
MODULE3_FORM_ANSWERS = REPO_ROOT / "docs" / "homework-3-form-answers.generated.md"
LLM_KEY = REPO_ROOT / "docs" / "llm-key.md"

#: The run of the Module 3 factory, with its own files.
FACTORY_RUN = REPO_ROOT / "data" / "own_runs" / "factory_2026-12-21"

PRICE_PER_HOUR = 4.50
STARTUP_S = 157.7
API_PRICE = 0.2025

#: The run this repository made, on the KENET CHUI cluster. The homework
#: answers are these numbers, because they are the run that was actually
#: made.
OWN_RUN = (
    REPO_ROOT / "data" / "own_runs" / "chui_l40s_2026-11-29.json"
)
L40S_PRICE_PER_HOUR = 1.35
L40S_STARTUP_S = 105.0
L40S_API_PRICE = 0.15

#: The wall clock each run held the node for, from the Slurm logs of job
#: 63500 and job 63600.
RUN_WALL_CLOCK_S = (2216.0, 2556.0)

#: The runs this project made on the cluster, in the order they were made.
OWN_RUNS = (
    REPO_ROOT / "data" / "own_runs" / "chui_l40s_2026-11-29.json",
    REPO_ROOT / "data" / "own_runs" / "chui_l40s_2026-12-02.json",
)


@pytest.fixture(scope="module")
def own_run():
    """The first run, the one whose assets are in the repository."""
    document, provenance = metrics_mod.load_metrics(OWN_RUN)
    assert provenance.is_own_run, "the own run is not marked as one"
    return document


@pytest.fixture(scope="module")
def own_runs():
    """Every run this project made on the cluster."""
    documents = []
    for path in OWN_RUNS:
        document, provenance = metrics_mod.load_metrics(path)
        assert provenance.is_own_run, "an own run is not marked as one"
        documents.append(document)
    return documents


@pytest.fixture(scope="module")
def clip(own_runs):
    """The own runs, priced the way they were priced.

    The figures are the median of the runs, because one run is one sample of
    a quantity the cluster decides: the startup of the first run was 105 s
    and of the second 423 s, on a cold filesystem cache. The price is the
    L40S on demand rate from the price snapshot.
    """
    return costs.summarize_runs(
        own_runs,
        step="clip",
        price_per_hour=L40S_PRICE_PER_HOUR,
        api_price_per_asset=L40S_API_PRICE,
        startup_s=[float(document["startup_s"]) for document in own_runs],
        n_values=(1, 10, 100, 1000),
    )


@pytest.fixture(scope="module")
def reference_clip():
    """The course's published H100 run, for the comparison table."""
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


def test_the_generated_answers_and_the_handwritten_homework_agree(clip):
    """The two answers files have to say the same thing.

    One is written by hand and one is generated from the metrics file, and
    a reader may read either. The generated file carries the exact figures
    and the hand written one the rounded ones, and both have to agree with
    the engine, or a reader has two different answers to the same question.
    """
    generated = (REPO_ROOT / "docs" / "homework-answers.generated.md").read_text(
        encoding="utf-8"
    )
    handwritten = HOMEWORK.read_text(encoding="utf-8")
    for text in (generated, handwritten):
        assert "own-run" in text, "the answers are not marked as an own run"

    assert f"${clip.marginal_usd:.6f}" in generated
    assert f"${clip.marginal_usd:.4f}" in handwritten
    assert f"${clip.cost_by_n[1000]:.4f}" in generated
    assert f"${clip.cost_by_n[1000]:.4f}" in handwritten
    assert f"{clip.median_s:.1f} s" in generated
    assert f"{clip.median_s:.1f} s" in handwritten
    assert f"{clip.breakeven_assets} assets per run" in handwritten


def test_the_own_run_is_the_one_the_answers_are_generated_from():
    """The generator must point at the own run, not at the course's."""
    script = (REPO_ROOT / "scripts" / "analyze.sh").read_text(encoding="utf-8")
    assert "data/own_runs/chui_l40s_2026-11-29.json" in script


def test_the_own_run_carries_the_provenance_of_an_own_run():
    """A file under own_runs that is not an own run is a mistake."""
    document, provenance = metrics_mod.load_metrics(OWN_RUN)
    assert provenance.is_own_run
    assert document["steps"]["clip"]["load_s"] is not None
    assert document["startup_s"] is not None


def test_the_own_run_is_the_file_the_job_wrote():
    """The analysis input may not drift away from the run it came from.

    The file in ``data/own_runs/`` is the file the job wrote, with two
    deliberate changes: the startup of the job that did the work instead of
    the startup of the later job that skipped every stage, and a provenance
    note that says so. Anything else that changes is a transcription error
    waiting to happen, so it has to fail here.
    """
    raw_path = REPO_ROOT / "data" / "own_runs" / "raw" / "chui-20261129.metrics.json"
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    document = json.loads(OWN_RUN.read_text(encoding="utf-8"))

    allowed = {"startup_s", "provenance"}
    changed = {
        key for key in set(raw) | set(document) if raw.get(key) != document.get(key)
    }
    assert changed <= allowed, f"the own run drifted from the artefact: {changed}"

    # The artefact was written again by the job that only found the work done.
    assert raw["startup_s"] == 93.0
    # The startup in the analysis input is the one of the job that did the work.
    assert document["startup_s"] == L40S_STARTUP_S


def test_the_raw_artefact_is_hashed_in_the_readme():
    """The README names the hash of the file, so it has to be the right one."""
    import hashlib

    raw_path = REPO_ROOT / "data" / "own_runs" / "raw" / "chui-20261129.metrics.json"
    digest = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    readme = (REPO_ROOT / "data" / "own_runs" / "README.md").read_text(encoding="utf-8")
    assert digest in readme


def test_the_fixed_share_of_the_cluster_run_is_quoted_correctly(own_runs):
    """The share of the run that is fixed is a number, not an impression.

    It is the startup plus the two model loads, as the median of the runs,
    against the wall clock the job held the node for.
    """
    fixed_s = statistics.median(
        float(document["startup_s"])
        + float(document["steps"]["illustration"]["load_s"])
        + float(document["steps"]["clip"]["load_s"])
        for document in own_runs
    )
    wall_clock = statistics.median(RUN_WALL_CLOCK_S)
    share = round(100 * fixed_s / wall_clock)
    assert share == 20
    assert f"{share}% of the cluster run" in HOMEWORK.read_text(encoding="utf-8")


def test_the_two_runs_produced_the_same_clips(own_runs):
    """The pipeline is deterministic, and that is worth knowing.

    The seeds are fixed and the model is the same, so the ten clips of the
    second run are byte for byte the clips of the first. It means the two
    runs differ only in how long the machine took to start and to load the
    weights, and the cost of an asset is the one quantity that does not move.
    """
    first, second = own_runs
    assert first["assets"] == second["assets"]
    assert len(first["assets"]) == 10


def test_the_committed_clip_is_the_one_the_run_recorded(own_run):
    """The clip in the repository has to be the file the metrics file describes.

    The repository carries the assets so that a reader can look at what was
    made. An asset that is not the one the run recorded would make the
    measurements a claim about something else.
    """
    import hashlib

    clip = REPO_ROOT / "data" / "own_runs" / "assets" / "o01" / "clip.mp4"
    recorded = next(asset for asset in own_run["assets"] if asset["id"] == "o01")
    data = clip.read_bytes()
    assert len(data) == recorded["bytes"]
    assert hashlib.sha256(data).hexdigest() == recorded["sha256"]


def test_the_committed_frames_have_the_shape_the_run_recorded(own_run):
    """The illustration and the frame are the shapes the metrics file names."""
    from PIL import Image

    assets = REPO_ROOT / "data" / "own_runs" / "assets" / "o01"
    image = own_run["config"]["image"]
    video = own_run["config"]["video"]
    with Image.open(assets / "illustration.png") as illustration:
        assert illustration.size == (image["width"], image["height"])
    with Image.open(assets / "first_frame.png") as frame:
        assert frame.size == (video["width"], video["height"])


def test_the_contact_sheet_holds_the_ten_origins():
    """One frame per origin, and the sheet is there for a reader to look at."""
    from PIL import Image

    sheet = REPO_ROOT / "data" / "own_runs" / "assets" / "contact-sheet.png"
    with Image.open(sheet) as image:
        assert image.width > 1000 and image.height > 300
    for document in (HOMEWORK, WALKTHROUGH, README):
        assert "contact-sheet.png" in document.read_text(encoding="utf-8")


def test_the_documents_quote_both_runs():
    """Two runs are two numbers, and the documents have to show both.

    The answers are the median of the two runs, so a reader has to be able
    to see what the median is a median of. A document that quotes only the
    warm run would make the cold one invisible, and the cold one is the
    interesting one.
    """
    for path in (
        HOMEWORK,
        COST_MODEL,
        README,
        WALKTHROUGH,
        REPO_ROOT / "data" / "own_runs" / "README.md",
    ):
        text = path.read_text(encoding="utf-8")
        assert "423" in text, f"{path.name} does not quote the cold startup"
        assert "186.781" in text, f"{path.name} does not quote the second run"
        assert "159.552" in text, f"{path.name} does not quote the median load"


def test_the_queue_wait_of_both_runs_is_quoted():
    """The wait is in the schedule even though it is not in the cost.

    The second run waited six times as long as the first, so a document
    that quotes only the warm run's wait understates the schedule by two
    days.
    """
    for path in (HOMEWORK, COST_MODEL, WALKTHROUGH):
        # The prose wraps, so the phrase is looked for with the line breaks
        # collapsed. Otherwise a rewrap would break the test for no reason.
        text = " ".join(path.read_text(encoding="utf-8").split())
        assert "44 hours and 45 minutes" in text, path.name
        assert "4 hours and 39 minutes" in text, path.name


def test_the_wait_of_the_second_run_is_derived_from_the_accounting_file():
    """The 44 hours and 45 minutes is arithmetic on the raw record.

    The record the cluster kept is in the repository, so the wait is
    computed from it rather than typed into the prose.
    """
    import re
    from datetime import datetime

    sacct = (
        REPO_ROOT / "data" / "own_runs" / "raw" / "sacct_63600.txt"
    ).read_text(encoding="utf-8")
    row = next(line for line in sacct.splitlines() if line.startswith("63600 "))
    stamps = re.findall(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", row)
    submit, start, end = (datetime.fromisoformat(stamp) for stamp in stamps)
    wait = int((start - submit).total_seconds())
    elapsed = int((end - start).total_seconds())
    assert wait == 161101
    assert elapsed == 2556

    own = (REPO_ROOT / "data" / "own_runs" / "README.md").read_text(encoding="utf-8")
    assert str(wait) in own, "the own run README does not quote the wait"
    assert str(elapsed) in own, "the own run README does not quote the elapsed time"


def test_the_documents_say_what_the_analysis_command_does():
    """The command in the README and the walkthrough has two behaviours.

    On its own it analyses the runs of this project, and with a --metrics
    it analyses those runs plus the new one. A reader who does not know
    that would expect the --metrics to replace them, and would get a
    median of three runs instead of one.
    """
    for path in (README, WALKTHROUGH):
        text = " ".join(path.read_text(encoding="utf-8").split())
        assert "adds a run to the set" in text, path.name
        assert "METRICS=" in text, path.name

    script = (REPO_ROOT / "scripts" / "analyze.sh").read_text(encoding="utf-8")
    assert "adds a run to the set" in script
    assert "METRICS=" in script


def test_the_faq_guidance_names_the_proposal_form():
    """A new FAQ entry is an issue, not a hand written file.

    The FAQ repository asks for a proposal through a template, and the
    homework form takes a PR or an issue URL, so the guidance has to say
    which one to open. Linking the closed issue of another course, which
    is what was in the form, is not a contribution to this course.
    """
    for path in (HOMEWORK, WALKTHROUGH):
        text = path.read_text(encoding="utf-8")
        assert "faq-proposal.yml" in text, path.name
        assert "faq-contribution.md" in text, path.name


def test_the_prepared_faq_contribution_carries_the_measurements():
    """The proposal is written from this project's own runs.

    A FAQ answer that is not measured is an opinion, and the numbers in it
    are the ones the cost engine computes.
    """
    contribution = (REPO_ROOT / "docs" / "faq-contribution.md").read_text(
        encoding="utf-8"
    )
    # The prose wraps, so the phrases are looked for with the line breaks
    # collapsed.
    text = " ".join(contribution.split())
    assert "production-ai-agents-generative-media" in contribution
    assert "186.7 s" in text
    assert "$0.0700" in text
    assert "2 assets per run" in text
    assert "147.6 s and 171.5 s" in text


def test_the_faq_contribution_is_opened_and_named():
    """The FAQ field has to point at this project's own issue.

    The link that was in the form, issue 281 of the FAQ repository, is a
    question of another course and it is closed. The contribution of this
    project is a new issue, opened on 21 December 2026, and every
    document that carries the field has to carry that URL.
    """
    faq_url = "https://github.com/DataTalksClub/faq/issues/630"
    for name in (
        "faq-contribution.md",
        "module-1-homework.md",
        "module-2-homework.md",
        "module-3-homework.md",
        "module-1-walkthrough.md",
    ):
        text = (REPO_ROOT / "docs" / name).read_text(encoding="utf-8")
        assert faq_url in text, name
    assert "issue 630" in README.read_text(encoding="utf-8")


def test_the_committed_answers_are_what_the_engine_generates():
    """The generated file has to be exactly what the engine produces.

    It used to carry the date of the moment it was generated, so regenerating
    it on another machine changed one line and produced a diff that said
    nothing about the answers. The date of the run is what it carries now, and
    the file has to be what the engine writes.
    """
    import os
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "mediagen",
            "report",
            *[
                argument
                for path in OWN_RUNS
                for argument in ("--metrics", str(path))
            ],
        ],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
    )
    assert result.returncode == 0, result.stderr
    committed = (REPO_ROOT / "docs" / "homework-answers.generated.md").read_text(
        encoding="utf-8"
    )
    header = "<!-- Generated by scripts/analyze.sh. Do not edit by hand. -->\n\n"
    assert committed == header + result.stdout


def test_no_credential_is_committed():
    """A token in a public repository is a credential in the open.

    The environment lock of the run recorded the editable install of this
    project, and that install carried the remote URL of the clone, which held
    a GitHub token. The copy in the repository has it redacted, and this test
    keeps it that way.
    """
    import re
    import subprocess

    patterns = (
        r"gh[pousr]_[A-Za-z0-9]{20,}",
        r"github_pat_[A-Za-z0-9_]{20,}",
        r"hf_[A-Za-z0-9]{20,}",
        # a URL with a password in it. The redaction placeholder starts with a
        # bracket, so it is not one.
        r"://[^/\s:<]+:[^/\s@<]{8,}@",
    )
    tracked = subprocess.run(
        ["git", "ls-files"],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        check=True,
    ).stdout.split()
    for relative in tracked:
        path = REPO_ROOT / relative
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for pattern in patterns:
            match = re.search(pattern, text)
            assert match is None, (
                f"{relative} holds something that looks like a credential"
            )


def test_the_environment_lock_is_the_one_the_run_used():
    """The lock names the versions the run actually ran on."""
    lock = (REPO_ROOT / "data" / "own_runs" / "pip-freeze-2026-11-29.txt").read_text(
        encoding="utf-8"
    )
    for package in (
        "torch==2.7.1+cu126",
        "diffusers==0.39.0",
        "transformers==5.13.1",
        "accelerate==1.14.0",
        "huggingface_hub==1.33.0",
    ):
        assert package in lock, package
    assert "<redacted>" in lock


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
def l40s_clip(own_runs):
    """The 48 GB path, at the L40S on demand price.

    The load time used to be unknown, because the course publishes no load
    time for this model on this card, and the breakeven was a range rather
    than a number. The own runs measured it, so the same fixture that checks
    the marginal cost now checks the real one, and it checks the median of
    the two runs rather than one of them.
    """
    return costs.summarize_runs(
        own_runs,
        step="clip",
        price_per_hour=L40S_PRICE_PER_HOUR,
        api_price_per_asset=L40S_API_PRICE,
        startup_s=[float(document["startup_s"]) for document in own_runs],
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


def test_the_fixed_share_quoted_in_the_documents_is_the_one_the_engine_computes():
    """The shape of the curve is quoted in prose, and prose drifts.

    The README once said the fixed part was 84% of the bill at N = 10 and 3%
    at N = 1,000. The engine has always said 61.1% and 1.5%, and the cost
    model table rounded one of the four columns the wrong way.
    """
    document, _ = metrics_mod.load_metrics(
        REPO_ROOT / "data" / "reference_runs" / "course_h100_20kids_2026-11-14.json"
    )
    analysis = costs.analyze_step(
        document,
        step="clip",
        price_per_hour=PRICE_PER_HOUR,
        api_price_per_asset=API_PRICE,
        startup_s=STARTUP_S,
        n_values=(1, 10, 100, 1000),
    )
    for n in (1, 10, 100, 1000):
        share = 100 * (analysis.fixed_usd / n) / analysis.cost_by_n[n]
        quoted = f"{share:.1f}%"
        assert quoted in COST_MODEL.read_text(encoding="utf-8"), quoted
    for n in (10, 1000):
        share = 100 * (analysis.fixed_usd / n) / analysis.cost_by_n[n]
        assert f"{share:.1f}%" in README.read_text(encoding="utf-8")


def _factory_plan():
    """The plan of the default shape of the Module 3 run."""
    from mediagen.factory.plan import (
        build_plan,
        measurements_from_metrics,
    )

    return build_plan(
        REPO_ROOT / "data" / "origins.csv",
        [f"o{number:02d}" for number in range(1, 11)],
        "factory",
        shards=5,
        video_count=10,
        measurements=measurements_from_metrics(OWN_RUNS[-1]),
    )


def test_the_module3_homework_quotes_the_prediction_of_the_plan():
    """The prediction in the homework document is the one the plan computes.

    The first half of the first question of the homework is that
    prediction, so a number that drifts out of the document is a number
    that would be wrong in the form.
    """
    from mediagen.factory.plan import predict

    prediction = predict(_factory_plan())
    text = MODULE3_HOMEWORK.read_text(encoding="utf-8")
    assert f"{prediction['predicted_wall_min']} min" in text
    assert f"${prediction['predicted_cost_usd']:.4f}" in text
    assert f"${prediction['predicted_cost_at_on_demand_usd']:.4f}" in text
    assert f"${prediction['predicted_saved_vs_on_demand_usd']:.4f}" in text


def test_the_module3_homework_quotes_every_shape_of_the_run():
    """The seventh question is answered with the cost of every shape.

    The answer is a number and not an opinion, so the document has to
    carry the whole table and not only the row that was picked.
    """
    from mediagen.factory.plan import compare_configs

    text = MODULE3_HOMEWORK.read_text(encoding="utf-8")
    for row in compare_configs(_factory_plan()):
        assert f"${row['cost_per_accepted_asset_usd']:.6f}" in text
        assert f"{row['predicted_wall_min']} min" in text


def test_the_module3_homework_names_the_measurement_it_predicts_with():
    """A prediction is made of measurements, and the document says which."""
    from mediagen.factory.plan import measurements_from_metrics

    measurements = measurements_from_metrics(OWN_RUNS[-1])
    text = MODULE3_HOMEWORK.read_text(encoding="utf-8")
    assert f"{measurements.startup_s:.0f}" in text
    assert f"{measurements.clip_load_s}" in text
    assert f"{measurements.clip_median_s}" in text


def test_the_key_document_holds_the_steps_of_the_key():
    """The key is a secret, and the steps have to be written down.

    A key typed inline on a shared cluster is a key in the shell history,
    so the document says where the key lives instead, and it says how to
    check that the key works without printing it.
    """
    text = LLM_KEY.read_text(encoding="utf-8")
    assert "tokenfactory.nebius.com" in text
    assert "token_factory_key" in text
    assert "chmod 600" in text
    assert 'export MEDIAGEN_LLM_API_KEY="$(cat' in text
    assert "v1/models" in text
    assert "MEDIAGEN_LLM_BASE_URL" in text


def test_the_walkthroughs_point_at_the_key_document():
    """The agent and the judge need the key, so both say where it is."""
    for path in (
        REPO_ROOT / "docs" / "module-2-walkthrough.md",
        REPO_ROOT / "docs" / "module-3-walkthrough.md",
        README,
    ):
        assert "llm-key.md" in path.read_text(encoding="utf-8"), path.name


def test_the_test_count_in_the_documents_is_the_real_one():
    """The documents say how many tests there are, and it has to be true.

    The count is written in two documents, and it drifts the moment a
    test is added. The suite is collected again here, so the number in
    the prose is held to the tests that actually run.
    """
    import os
    import re
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "tests"],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    collected = len(re.findall(r"^tests/\S+::", result.stdout, re.MULTILINE))
    assert collected > 0, result.stdout
    for path in (README, COST_MODEL):
        assert f"{collected} tests" in path.read_text(encoding="utf-8"), path.name

def test_the_module_4_document_quotes_the_numbers_of_the_run():
    """The Module 4 document has to carry the numbers of the run.

    A number in prose drifts. The three numbers of lesson 4.3 and the
    bill of the run are the ones a reader checks against the run
    folder, so they are checked here.
    """
    text = (REPO_ROOT / "docs" / "module-4-observability.md").read_text(
        encoding="utf-8"
    )
    metrics = json.loads(
        (REPO_ROOT / "data" / "own_runs" / "factory_2026-12-21" /
         "trace_metrics.json").read_text(encoding="utf-8")
    )
    assert f"{metrics['p95_time_per_asset_s']:.2f}" in text
    assert f"{metrics['fixed_cost_share']:.3f}" in text
    assert "$0.416752" in text
    assert "mediagen factory traces" in text
    assert "mediagen factory slo" in text
    assert "mediagen factory secrets-scan" in text
    assert "mediagen factory evals" in text
    assert "mediagen factory publish" in text


def test_the_readiness_review_has_five_rows_and_a_decision():
    """The review has the five rows of the lesson and a written decision."""
    text = (REPO_ROOT / "docs" / "readiness.md").read_text(encoding="utf-8")
    for row in (
        "Interruption recovery",
        "Safety",
        "Permissions",
        "Model licences",
        "AI-content marking",
    ):
        assert row in text, row
    assert "**Decision**" in text
    assert "no-go" in text
    # Every red row has an owner and a date.
    assert text.count("Cavin Otieno") >= 3


def test_the_capstone_brief_carries_the_slo_and_the_decision():
    """The one page the reviewers read has to hold the numbers."""
    text = (REPO_ROOT / "docs" / "capstone-brief.md").read_text(encoding="utf-8")
    metrics = json.loads(
        (REPO_ROOT / "data" / "own_runs" / "factory_2026-12-21" /
         "trace_metrics.json").read_text(encoding="utf-8")
    )
    assert f"{metrics['p95_time_per_asset_s']:.2f}" in text
    assert "factory-20261221-071720" in text
    assert "No-go" in text
    assert "Judge agreement with human labels" in text

def test_the_research_document_quotes_the_numbers_of_the_two_runs():
    """The research document has to carry the measurements of the runs.

    The whole of the research claim is the comparison of two runs, and a
    number in prose drifts. The cost engine computes the figures from the
    metrics files, so the figures in the document are held to it.
    """
    from mediagen import costs

    text = (REPO_ROOT / "docs" / "research-project.md").read_text(encoding="utf-8")
    runs = (
        (REPO_ROOT / "data" / "own_runs" / "chui_l40s_2026-11-29.json", 105.0, 147.566),
        (REPO_ROOT / "data" / "own_runs" / "chui_l40s_2026-12-02.json", 423.0, 171.537),
    )
    for path, startup, load in runs:
        document = json.loads(path.read_text(encoding="utf-8"))
        steps = document["steps"]
        marginal = costs.marginal_cost_usd(
            1.35, steps["clip"]["median_s"]
        )
        fixed = costs.fixed_cost_usd(1.35, startup, load)
        assert f"${marginal:.6f}" in text, path.name
        assert f"${fixed:.6f}" in text, path.name
    # The breakeven moves with the fixed part, and that is the finding.
    assert "breakeven" in text
    assert "0.26%" in text


def test_the_research_document_states_the_question_and_the_hypothesis():
    """A research project without a question is not a research project."""
    text = (REPO_ROOT / "docs" / "research-project.md").read_text(encoding="utf-8")
    for heading in (
        "The question and the hypothesis",
        "The baseline and the comparison",
        "The experiment, and the sample",
        "The measurements",
        "The conclusions, and what they do not say",
    ):
        assert heading in text, heading
    assert "Track:** Research" in text

def test_the_learning_in_public_posts_are_blocks_and_the_modules_are_parallel():
    """The post drafts have to render as blocks, and the three modules alike.

    The Module 2 and Module 3 drafts once used a marker of their own
    instead of a code fence, so the post text ran into the prose around
    it, and the three modules did not have the same shape. A document
    that is going to be pasted into a social network is read as much as
    it is written, so it has to render.
    """
    text = (REPO_ROOT / "docs" / "learning-in-public.md").read_text(encoding="utf-8")
    assert "@@" not in text
    lines = text.splitlines()
    fences = [line for line in lines if line.startswith("```")]
    assert len(fences) % 2 == 0
    # Every block opens with a language and closes with nothing.
    for index, fence in enumerate(fences):
        if index % 2 == 0:
            assert fence.startswith("```text"), fence
        else:
            assert fence == "```", fence
    # The three modules have the same subsections, in the same order.
    for module in (
        "Module 1: the card",
        "Module 2: the agent",
        "Module 3: the factory",
    ):
        assert f"## {module}" in text, module
    for section in (
        "### LinkedIn",
        "### X",
        "### Short form, for a comment or a Slack message",
    ):
        assert text.count(section) == 3, section

def test_the_capstone_submission_carries_the_fields_and_the_criteria():
    """The form is filled from this document, so it has to hold the values.

    The eleven criteria are what the capstone is scored on, and the
    fields are what the form asks for. A criterion that is missing from
    the document is a criterion nobody has answered.
    """
    text = (REPO_ROOT / "docs" / "capstone-submission.md").read_text(encoding="utf-8")
    for field in (
        "GitHub link to the project",
        "Commit ID",
        "Learning in public links",
        "Time spent on project (hours)",
        "Project description",
        "FAQ contribution PR or issue URL",
        "Certificate name",
    ):
        assert field in text, field
    for criterion in (
        "Problem description",
        "System",
        "Agent",
        "Image generation",
        "Audio generation",
        "Video generation",
        "Cost",
        "Reliability",
        "Observability",
        "Reproducibility",
        "Sharing your project",
    ):
        assert criterion in text, criterion
    assert "https://github.com/DataTalksClub/faq/issues/630" in text
    # The issue that is in the form is a question of another course.
    assert "issues/281" not in text
    assert "Cavin Otieno Ouma" in text

def test_the_key_document_holds_the_steps_of_an_empty_balance():
    """A balance that ran out has to be fixable from the document.

    The endpoint answers 402 when the money behind a good key is gone,
    and the answer names neither of the two balances nor the way out of
    it. The document has to, because that is where a reader is sent.
    """
    text = LLM_KEY.read_text(encoding="utf-8")
    for phrase in (
        "credit_balance_exhausted",
        "tokenfactory.nebius.com",
        "console.nebius.com",
        "MEDIAGEN_LLM_BASE_URL",
        "MEDIAGEN_LLM_API_KEY",
        "With promo code",
        "chat/completions",
    ):
        assert phrase in text, phrase


def test_the_walkthroughs_hold_the_troubleshooting_of_an_empty_balance():
    """The two walkthroughs say what to do when the judge fails.

    A reader who hits the 402 is in the middle of a run, and the table
    of the walkthrough is where they look. The two failures have
    different causes and different fixes, so both are named.
    """
    for path in (
        REPO_ROOT / "docs" / "module-2-walkthrough.md",
        REPO_ROOT / "docs" / "module-3-walkthrough.md",
    ):
        text = path.read_text(encoding="utf-8")
        assert "credit_balance_exhausted" in text, path.name
        assert "token is not present" in text, path.name
        assert "llm-key.md" in text, path.name


def test_the_documentation_has_no_command_split_over_two_lines():
    """A command in the documentation has to survive a paste.

    A command split over two lines with a backslash at the end of the
    first one breaks the moment a blank line follows the backslash, and
    then the first line runs on its own, without the flags that matter.
    Two commands were broken that way on this project, so the rule is
    checked and not only kept in mind.
    """
    documents = [README, LLM_KEY] + sorted((REPO_ROOT / "docs").glob("*.md"))
    for path in documents:
        inside = False
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if line.startswith("```"):
                inside = not inside
                continue
            if inside:
                assert not line.rstrip().endswith("\\"), (
                    f"{path.name} line {number} splits a command over two lines"
                )

def test_the_module3_walkthrough_holds_the_steps_that_are_left():
    """The judge of a finished run, and the copy back into the repository."""
    text = (REPO_ROOT / "docs" / "module-3-walkthrough.md").read_text(encoding="utf-8")
    assert "mediagen factory judge --run-dir" in text
    assert "mediagen factory summary --run-dir" in text
    assert "verdicts.jsonl" in text
    assert "data/own_runs/factory_2026-12-21" in text


def test_the_committed_module3_answers_are_what_the_engine_generates(tmp_path):
    """The answers file is the run's own, and not a prose.

    The same rule as the Module 1 answers: the committed file has to be
    exactly what the engine writes, so regenerating it on another machine
    produces no diff and a number cannot be edited by hand.
    """
    import os
    import subprocess
    import sys

    out = tmp_path / "answers.md"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "mediagen",
            "factory",
            "summary",
            "--run-dir",
            str(FACTORY_RUN),
            "--answers",
            str(out),
        ],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
    )
    assert result.returncode == 0, result.stderr
    committed = MODULE3_ANSWERS.read_text(encoding="utf-8")
    assert out.read_text(encoding="utf-8") == committed


def test_the_committed_form_answers_are_what_the_engine_generates(tmp_path):
    """The file of the four answers is generated, like the other one.

    The submission form asks four questions and the homework asks ten,
    and both files are written by the same command from the same run. A
    number cannot be edited by hand in either of them.
    """
    import os
    import subprocess
    import sys

    out = tmp_path / "form-answers.md"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "mediagen",
            "factory",
            "summary",
            "--run-dir",
            str(FACTORY_RUN),
            "--answers",
            str(tmp_path / "answers.md"),
            "--form-answers",
            str(out),
        ],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
    )
    assert result.returncode == 0, result.stderr
    committed = MODULE3_FORM_ANSWERS.read_text(encoding="utf-8")
    assert out.read_text(encoding="utf-8") == committed


def test_the_form_answers_are_the_four_questions_of_the_form():
    """The form asks four questions, in its order, and they are these."""
    text = MODULE3_FORM_ANSWERS.read_text(encoding="utf-8")
    for number, phrase in enumerate(
        (
            "How many minutes elapsed from the first Job submission",
            "What was the highest number of Spot Jobs running at the same time",
            "What was the estimated cost of the illustration run",
            "How many previously saved pictures did the replacement Job draw again",
        ),
        start=1,
    ):
        assert f"**{number}. {phrase}" in text, number


def test_the_form_answers_carry_the_numbers_of_the_run():
    """The four answers are the numbers of the run, not a second copy.

    They are read out of the summary, so the wall clock, the peak and
    the cost of the form answers are the ones of the ten answers.
    """
    from mediagen.factory.plan import Plan
    from mediagen.factory.summary import summarise

    plan = Plan.load(FACTORY_RUN / "plan.json")
    summary = summarise(FACTORY_RUN, plan=plan)
    form = MODULE3_FORM_ANSWERS.read_text(encoding="utf-8")
    assert f"{summary['actual_wall_min']} min" in form
    assert f"{summary['peak_parallel_jobs']} at peak" in form
    assert f"${summary['total_cost_usd']:.4f}" in form
    assert f"{summary['gpu_seconds']} s" in form

def test_the_module3_homework_holds_the_four_answers_of_the_form():
    """The form asks four questions, and the document says which they are.

    The form of the course is not the same as the homework file of the
    course: the file has ten questions and the form has four. The
    document holds both, so that a reader knows which file to fill.
    """
    text = MODULE3_HOMEWORK.read_text(encoding="utf-8")
    assert "homework-3-form-answers.generated.md" in text
    for phrase in (
        "How many minutes elapsed from the first Job submission",
        "What was the highest number of Spot Jobs running at the same time",
        "What was the estimated cost of the illustration run",
        "How many previously saved pictures did the replacement Job draw again",
    ):
        assert phrase in text, phrase


def test_the_walkthrough_writes_the_answers_of_the_form_as_well():
    """One command writes the ten answers and the four answers."""
    text = (REPO_ROOT / "docs" / "module-3-walkthrough.md").read_text(encoding="utf-8")
    assert "--form-answers" in text
    assert "homework-3-form-answers.generated.md" in text

def test_the_plan_of_the_run_names_the_records_the_way_the_repository_does():
    """A path that names a machine is a path that is wrong on another one.

    The plan of the run was written on the cluster, and it named the
    records file by the path it had there. The repository names its own
    files by their path inside it, so the plan does the same and the
    judge finds the records wherever the repository is checked out.
    """
    plan = json.loads((FACTORY_RUN / "plan.json").read_text(encoding="utf-8"))
    records_path = plan["records_path"]
    assert not records_path.startswith("/"), records_path
    assert (REPO_ROOT / records_path).is_file(), records_path
    source = plan["measurements"]["source"]
    assert not source.startswith("/"), source
    assert (REPO_ROOT / source).is_file(), source


def test_the_committed_summary_is_byte_for_byte_what_the_engine_writes(tmp_path):
    """The summary of the run of this project lives in the repository.

    The command writes it into the run directory, and the run of this
    project is inside the repository. A reader who runs the command has
    to get no diff at all, because a diff there says nothing about the
    run and stops a pull on a cluster.
    """
    import os
    import shutil
    import subprocess
    import sys

    run = tmp_path / "run"
    shutil.copytree(FACTORY_RUN, run)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "mediagen",
            "factory",
            "summary",
            "--run-dir",
            str(run),
            "--answers",
            str(tmp_path / "answers.md"),
            "--form-answers",
            str(tmp_path / "form-answers.md"),
        ],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
    )
    assert result.returncode == 0, result.stderr
    assert (run / "summary.json").read_text(encoding="utf-8") == (
        FACTORY_RUN / "summary.json"
    ).read_text(encoding="utf-8")


def test_the_judge_finds_the_records_of_a_plan_that_names_them_relatively():
    """The plan names a path of the repository, and the command runs

    from anywhere in it, so the path is resolved against the checkout
    and not against the directory of the moment.
    """
    from mediagen.cli import _records_of_the_plan

    assert Path(_records_of_the_plan("data/origins.csv")).is_file()

def test_the_committed_summary_is_the_summary_of_the_committed_run():
    """The summary in the repository is the one the run's files produce."""
    from mediagen.factory.plan import Plan
    from mediagen.factory.summary import summarise

    plan = Plan.load(FACTORY_RUN / "plan.json")
    fresh = summarise(FACTORY_RUN, plan=plan)
    committed = json.loads((FACTORY_RUN / "summary.json").read_text(encoding="utf-8"))
    for key in (
        "records",
        "jobs",
        "completed",
        "dead_lettered",
        "peak_parallel_jobs",
        "gpu_seconds",
        "total_cost_usd",
        "saved_vs_on_demand_usd",
        "actual_wall_min",
    ):
        assert committed[key] == fresh[key], key


def test_the_summary_is_dated_by_the_run_and_not_by_the_moment_it_was_written(
    tmp_path,
):
    """Regenerating the summary has to produce the same file.

    The Module 1 answers taught this the hard way: a file that carried the
    moment it was rendered changed on every rendering, and the diff said
    nothing about the run.
    """
    import os
    import shutil
    import subprocess
    import sys

    run = tmp_path / "run"
    shutil.copytree(FACTORY_RUN, run)
    written: list[str] = []
    for _ in range(2):
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "mediagen",
                "factory",
                "summary",
                "--run-dir",
                str(run),
            ],
            capture_output=True,
            text=True,
            cwd=REPO_ROOT,
            env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
        )
        assert result.returncode == 0, result.stderr
        written.append((run / "summary.json").read_text(encoding="utf-8"))
    assert written[0] == written[1]
    assert json.loads(written[0])["generated_at"].startswith("2026-12-21")


def test_the_committed_factory_asset_is_the_one_the_run_recorded():
    """The assets in the repository are the files the run made.

    The metrics file of a shard carries the byte count and the sha256 of
    every asset that shard wrote, and the committed clip matches them.

    The replacement of the killed shard skipped the illustration and the
    frame of that shard, and the metrics file it wrote lists only what it
    made itself. The progress log of the shard names the pictures, and
    their bytes are the ones the earlier run recorded: the seeds are fixed
    and the models are pinned, so the same origin is the same file.
    """
    import hashlib

    metrics = json.loads(
        (FACTORY_RUN / "shards" / "shard-0" / "metrics.json").read_text(encoding="utf-8")
    )
    recorded = next(
        asset
        for asset in metrics["assets"]
        if asset["id"] == "o01" and asset["file"].endswith("clip.mp4")
    )
    data = (FACTORY_RUN / "assets" / "o01" / "clip.mp4").read_bytes()
    assert len(data) == recorded["bytes"]
    assert hashlib.sha256(data).hexdigest() == recorded["sha256"]

    log = [
        json.loads(line)
        for line in (FACTORY_RUN / "shard-0.events.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    named = {name for event in log for name in event["files"]}
    assert "cards/o01/illustration.png" in named
    assert "cards/o01/first_frame.png" in named

    earlier = json.loads(
        (
            REPO_ROOT
            / "data"
            / "own_runs"
            / "factory_2026-12-15"
            / "shards"
            / "shard-0"
            / "metrics.json"
        ).read_text(encoding="utf-8")
    )
    illustration = next(
        asset
        for asset in earlier["assets"]
        if asset["id"] == "o01" and asset["file"].endswith("illustration.png")
    )
    picture = (FACTORY_RUN / "assets" / "o01" / "illustration.png").read_bytes()
    assert len(picture) == illustration["bytes"]
    assert hashlib.sha256(picture).hexdigest() == illustration["sha256"]


def test_the_factory_contact_sheet_holds_the_ten_origins():
    """One frame per origin, and the sheet is there for a reader to look at."""
    from PIL import Image

    sheet = FACTORY_RUN / "assets" / "contact-sheet.png"
    with Image.open(sheet) as image:
        assert image.width > 1000 and image.height > 300
    for document in (MODULE3_HOMEWORK, README):
        assert "contact-sheet.png" in document.read_text(encoding="utf-8")
