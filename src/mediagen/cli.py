"""Command line entry point.

The commands, one per job:

``plan``             show the ten records and the prompts they turn into
``analyze``          turn a metrics file into a cost table and a breakeven
``report``           print the homework answers, generated from the data
``agent``            run the Module 2 questions and write the answers
``factory``          plan, judge and summarise a batch run (Module 3)
``annotate-startup`` fill in the machine startup a Job cannot see for itself
``verify``           check the repository against its own house rules
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mediagen import costs, metrics as metrics_mod, records, spotprice
from mediagen.agent.models import MODEL_NAME
from mediagen.factory.plan import ON_DEMAND_PRICE_PER_HOUR, SPOT_PRICE_PER_HOUR
from mediagen.specs import (
    ASSET_MODALITY,
    DEFAULT_PROFILE,
    H100,
    IMAGE_SETTINGS,
    INTERMEDIATE_MODALITY,
    PROFILES,
    SANA,
    VIDEO_SETTINGS,
    WAN_I2V,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RECORDS = REPO_ROOT / "data" / "origins.csv"
DEFAULT_METRICS = (
    REPO_ROOT
    / "data"
    / "reference_runs"
    / "course_h100_20kids_2026-11-14.json"
)
DEFAULT_PRICES = REPO_ROOT / "data" / "prices" / "nebius_2026-11-23.json"
DEFAULT_API_PRICES = REPO_ROOT / "data" / "prices" / "per_call_api_2026-11-29.json"
DEFAULT_STARTUP = (
    REPO_ROOT
    / "data"
    / "reference_runs"
    / "course_startup_h100_2026-11-14.json"
)

#: The run this project made on the cluster that the predictions and the
#: comparisons of the factory are measured against.
DEFAULT_BASELINE = (
    REPO_ROOT / "data" / "own_runs" / "chui_l40s_2026-12-02.json"
)

#: The house rules this repository is checked against.
RULES_FILE = REPO_ROOT / "data" / "house-rules.json"

#: Ranges of characters that would mean the repository is not English only.
CJK_RANGES = (
    (0x3000, 0x303F),
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0xF900, 0xFAFF),
    (0xFF00, 0xFFEF),
    (0x20000, 0x2A6DF),
)

COMMIT_PATTERN = re.compile(
    r"^(feat|fix|docs|style|refactor|perf|test|build|ci|chore|revert)(\([a-z0-9._/-]+\))?: .+"
)


def _load_rules() -> dict[str, Any]:
    """The house rules, from a data file rather than from this module.

    A checker that hardcodes the strings it forbids contains them itself, so
    the rules live in ``data/house-rules.json`` and are read from there.
    """
    if not RULES_FILE.is_file():
        raise SystemExit(f"house rules file is missing: {RULES_FILE}")
    return _load_json(RULES_FILE)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _find_gpu_price(prices: dict[str, Any], platform: str) -> dict[str, Any]:
    for entry in prices.get("gpu_prices", []):
        if entry.get("platform") == platform:
            return entry
    raise KeyError(f"no price for platform {platform!r} in the price snapshot")


def _find_api_service(api_prices: dict[str, Any], endpoint_id: str) -> dict[str, Any]:
    for entry in api_prices.get("services", []):
        if entry.get("endpoint_id") == endpoint_id:
            return entry
    raise KeyError(f"no price for endpoint {endpoint_id!r} in the API snapshot")


def _select_api_service(
    document: dict[str, Any], api_prices: dict[str, Any], args: argparse.Namespace
) -> tuple[dict[str, Any], int, int]:
    """Pick the per call API to compare a run against.

    The comparison is only a model comparison when both sides run the same
    model, so the endpoint is chosen by the clip model the run actually used.
    A run that says nothing about its clip model falls back to the endpoint
    named on the command line and to the default video settings.

    The clip length comes from the run as well, because the two models have
    different frame counts and different frame rates.
    """
    config = document.get("config") or {}
    clip_model = str(config.get("clip_model") or "")
    repo_id = clip_model.split("@", 1)[0]
    video = config.get("video") or {}
    for entry in api_prices.get("services", []):
        if entry.get("matches_model") and entry["matches_model"] == repo_id:
            return (
                entry,
                int(video.get("num_frames", VIDEO_SETTINGS.num_frames)),
                int(video.get("fps", VIDEO_SETTINGS.fps)),
            )
    return (
        _find_api_service(api_prices, args.api_endpoint),
        VIDEO_SETTINGS.num_frames,
        VIDEO_SETTINGS.fps,
    )


def _fmt_usd(value: float, places: int = 6) -> str:
    return f"${value:.{places}f}"


# --------------------------------------------------------------------------
# plan
# --------------------------------------------------------------------------
def cmd_plan(args: argparse.Namespace) -> int:
    rows = records.load_records(args.records)
    if args.limit:
        rows = rows[: args.limit]
    print(f"{len(rows)} records from {args.records}\n")
    for row in rows:
        print(f"--- {row.id}  {row.title}")
        print(f"    subtitle : {row.subtitle}")
        print(f"    seed     : {row.seed}")
        print(f"    image    : {row.image_prompt}")
        print(f"    motion   : {row.motion_prompt}")
        print()
    print(
        f"illustration: {SANA.pinned_id} at {IMAGE_SETTINGS.width}x{IMAGE_SETTINGS.height}, "
        f"{IMAGE_SETTINGS.num_inference_steps} steps"
    )
    profile = PROFILES[DEFAULT_PROFILE]
    video = profile.video
    print(
        f"clip        : {profile.clip_model.pinned_id} at {video.width}x{video.height}, "
        f"{video.num_frames} frames at {video.fps} fps "
        f"({video.video_seconds:.4f} s), {video.num_inference_steps} steps"
    )
    print(
        f"asset       : {ASSET_MODALITY}, the intermediate frame is {INTERMEDIATE_MODALITY}"
    )
    print()
    print("run profiles:")
    for key in sorted(PROFILES):
        other = PROFILES[key]
        print(
            f"  {key:5s} {other.gpu:24s} {other.clip_model.repo_id} "
            f"({other.clip_model.key})"
        )
    return 0


# --------------------------------------------------------------------------
# analyze
# --------------------------------------------------------------------------
def _startup_override(args: argparse.Namespace) -> float | None:
    """A startup measured from outside the runs, if there is one.

    A Job cannot see its own startup: the worker is inside the container and
    the Job is outside it. The startup is measured from the Job metadata and
    supplied from outside, either inside the metrics file or in a separate
    startup file. An explicit ``--startup-s`` wins over both.

    This is the override only. A run that has no override uses the startup it
    measured itself, which matters when several runs are analysed together:
    one run's startup must not be written over another's.
    """
    if args.startup_s is not None:
        return float(args.startup_s)
    return None


def _resolve_startup(document: dict[str, Any], args: argparse.Namespace) -> float:
    """Find the machine startup for this run.

    The override wins, then the startup the run measured, then nothing.
    """
    override = _startup_override(args)
    if override is not None:
        return override
    if document.get("startup_s") is not None:
        return float(document["startup_s"])
    startup_file = Path(args.startup_file)
    if startup_file.is_file():
        return float(_load_json(startup_file)["startup_s"])
    return 0.0


def _metrics_paths(args: argparse.Namespace) -> list[str]:
    """The metrics files of the runs to analyse.

    One file is one run. Several files are several runs of the same pipeline,
    and the analysis takes the median of them, because one run is one sample
    of a quantity that the cluster decides.

    The same file twice is one run. It is easy to ask for a run that is
    already in the set, and a run that is counted twice pulls the median
    towards it, so the paths are compared by the file they point at and not
    by the way they were written.
    """
    paths = list(args.metrics) if args.metrics else [str(DEFAULT_METRICS)]
    unique: list[str] = []
    seen: set[str] = set()
    for path in paths:
        key = os.path.realpath(path)
        if key in seen:
            continue
        seen.add(key)
        unique.append(path)
    return unique


def _run_identity(document: dict[str, Any], path: str) -> str:
    """What makes two files the same run.

    A run gives itself a name, and two copies of one run carry the same
    one: the file the job wrote on the cluster and the analysis input in
    the repository are one run under two paths, and a reader who analyses
    both would count the run twice. A file without a name is identified by
    its path.
    """
    config = document.get("config") or {}
    run_id = config.get("run_id")
    if run_id:
        return f"run:{run_id}"
    return f"path:{os.path.realpath(path)}"


def _analysis_inputs(
    args: argparse.Namespace,
) -> tuple[
    list[str],
    list[dict[str, Any]],
    float,
    float,
    list[metrics_mod.Provenance],
    float,
    dict[str, Any],
]:
    paths = _metrics_paths(args)
    documents: list[dict[str, Any]] = []
    provenances: list[metrics_mod.Provenance] = []
    used: list[str] = []
    seen: set[str] = set()
    for path in paths:
        document, provenance = metrics_mod.load_metrics(path)
        identity = _run_identity(document, path)
        if identity in seen:
            # The same run under another path. It is counted once, because a
            # run counted twice pulls the median towards it.
            continue
        seen.add(identity)
        documents.append(document)
        provenances.append(provenance)
        used.append(path)
    document = documents[0]
    prices = _load_json(Path(args.prices))
    api_prices = _load_json(Path(args.api_prices))
    platform = args.platform or document.get("platform") or H100.platform
    gpu = _find_gpu_price(prices, platform)
    price = float(args.price_per_hour if args.price_per_hour is not None else gpu["on_demand_per_hour"])
    service, num_frames, fps = _select_api_service(document, api_prices, args)
    api_price = costs.api_price_for_clip(
        service,
        num_frames=num_frames,
        fps=fps,
        resolution=args.resolution,
    )
    startup = [_resolve_startup(document, args) for document in documents]
    return used, documents, price, api_price, provenances, startup, service


def cmd_analyze(args: argparse.Namespace) -> int:
    paths, documents, price, api_price, provenances, startup, service = _analysis_inputs(args)
    for provenance in provenances:
        metrics_mod.warn_if_not_own_run(provenance)
    document = documents[0]

    print(f"metrics : {', '.join(paths)}")
    if len(documents) > 1:
        print(f"runs    : {len(documents)} (the figures are the median of them)")
    else:
        print("runs    : 1")
    print(f"gpu     : {document.get('gpu')} ({document.get('platform')}, {document.get('region')})")
    print(f"price   : {_fmt_usd(price, 2)} per GPU hour")
    print(f"api     : {_fmt_usd(api_price)} per asset ({service['endpoint_id']})\n")

    for step in args.step:
        analysis = costs.summarize_runs(
            documents,
            step=step,
            price_per_hour=price,
            api_price_per_asset=api_price,
            startup_s=startup,
        )
        print(f"step: {step}")
        if len(documents) > 1:
            for name, bounds in sorted(analysis.ranges.items()):
                print(f"  {name:18s} : {bounds[0]:.3f} to {bounds[1]:.3f} s across the runs")
        print(f"  load time          : {analysis.load_s:.3f} s")
        print(f"  median per asset   : {analysis.median_s:.3f} s")
        print(f"  marginal cost c    : {_fmt_usd(analysis.marginal_usd)} per asset")
        print(f"  fixed cost F       : {_fmt_usd(analysis.fixed_usd)} per run")
        if analysis.breakeven_assets is not None:
            if analysis.breakeven_assets == 0:
                print("  breakeven N        : never (0)")
            else:
                print(f"  breakeven N        : {analysis.breakeven_assets} assets per run")
        print("  projected cost per asset:")
        for n, value in sorted(analysis.cost_by_n.items()):
            print(f"    N = {n:<5} {_fmt_usd(value)}")
        print()
    return 0


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------
def _run_name(document: dict[str, Any]) -> str:
    """The name of a run, as the run itself recorded it."""
    config = document.get("config") or {}
    return str(config.get("run_id") or "a run")


def cmd_report(args: argparse.Namespace) -> int:
    _paths, documents, price, api_price, provenances, startup, service = _analysis_inputs(args)
    for provenance in provenances:
        metrics_mod.warn_if_not_own_run(provenance)
    document = documents[0]
    clip_model = str((document.get("config") or {}).get("clip_model") or WAN_I2V.pinned_id)
    profile_key = str((document.get("config") or {}).get("profile") or "")
    if profile_key == "l40s" or document.get("platform") == "gpu-l40s-a":
        if len(documents) > 1:
            count = len(documents)
            word = {2: "Two", 3: "Three"}.get(count, str(count))
            run_shape = (
                f"Batch job. {word} Slurm jobs on a shared HPC cluster, one "
                "node and one L40S each, one model load per model, ten "
                "generations per job. The weights are already on the shared "
                "filesystem, so there is no image to pull"
            )
        else:
            run_shape = (
                "Batch job. One Slurm job on a shared HPC cluster: one node, "
                "one L40S, one model load per model, ten generations. The "
                "weights are already on the shared filesystem, so there is "
                "no image to pull"
            )
    else:
        run_shape = (
            "Job. One Nebius Serverless AI Job: one startup, one model load "
            "per model, ten generations"
        )
    clip = costs.summarize_runs(
        documents,
        step=args.step[0],
        price_per_hour=price,
        api_price_per_asset=api_price,
        startup_s=startup,
    )
    # The CPU stage is called "first_frame" in this pipeline and "card" in the
    # published course runs. Pick whichever the run actually has.
    pipeline_steps = ["illustration", "first_frame", "clip"]
    available = document.get("steps") or {}
    if "first_frame" not in available and "card" in available:
        pipeline_steps = ["illustration", "card", "clip"]
    pipeline_marginal = 0.0
    pipeline_fixed = 0.0
    pipeline_seconds = 0.0
    for name in pipeline_steps:
        if name not in (document.get("steps") or {}):
            continue
        # The startup belongs to the first stage of the run and to no other.
        first = name == pipeline_steps[0]
        step_analysis = costs.summarize_runs(
            documents,
            step=name,
            price_per_hour=price,
            api_price_per_asset=None,
            startup_s=startup if first else [0.0] * len(documents),
        )
        pipeline_marginal += step_analysis.marginal_usd
        pipeline_fixed += step_analysis.fixed_usd
        pipeline_seconds += step_analysis.median_s

    print("## Module 1 answers\n")
    # The date is the date of the measurements, not the date of the rendering.
    # A generated file that carries the time of day it was generated changes
    # every time it is regenerated, so two machines that run the same report on
    # the same metrics file get two different files and a diff that says
    # nothing about the answers.
    # With several runs, the dates of all of them are named, so a reader
    # can see which measurements the median is a median of.
    dates = sorted({item.measured_at for item in provenances})
    when = " and ".join(dates)
    sources = sorted({item.source for item in provenances})
    source = sources[0] if len(sources) == 1 else " and ".join(sources)
    people = sorted({item.measured_by for item in provenances})
    who = people[0] if len(people) == 1 else " and ".join(people)
    print(
        f"Generated by `mediagen report` from the "
        f"run{'s' if len(dates) > 1 else ''} measured on {when}. "
        f"Provenance of the measurements: `{source}` "
        f"({who}, {when}).\n"
    )
    print(
        "The course homework instructions and the submission form ask for "
        "different questions, so the table is keyed by the question text and "
        "answers both. The creative idea, question 1 in both, is written out "
        "in docs/module-1-homework.md.\n"
    )
    print("| Question | Answer |")
    print("| --- | --- |")
    clip_repo, _, clip_revision = clip_model.partition("@")
    print(f"| Which model | {clip_repo} (image to video), revision "
          f"`{clip_revision}`, fed by a Sana illustration "
          f"(`{SANA.repo_id}`, revision `{SANA.revision}`). Both Apache-2.0 |")
    print(f"| Which modality | {ASSET_MODALITY}. The intermediate frame is "
          f"{INTERMEDIATE_MODALITY} |")
    print(f"| How did you run it | {run_shape} |")
    print(f"| Which GPU | {document.get('gpu')} ({document.get('platform')}, "
          f"{document.get('region')}) |")
    print(f"| Median generation time per asset | {clip.median_s:.1f} s for the "
          f"clip. {pipeline_seconds:.1f} s for the whole card |")
    print(f"| Projected cost per asset at N = 1000 | "
          f"${clip.cost_by_n.get(1000, 0):.4f} for the clip, "
          f"${pipeline_fixed / 1000 + pipeline_marginal:.4f} for the whole card |")
    print(f"| Marginal compute cost per asset, c | ${clip.marginal_usd:.6f} |")
    print(
        f"| Per call API compared | {service['service']}, "
        f"{service['endpoint_id']}, ${api_price:.6f} per asset |"
    )
    breakeven = clip.breakeven_assets
    print(
        f"| Self host breakeven N | "
        f"{breakeven if breakeven else 'never (0)'} assets per run |"
    )
    print()
    if len(documents) > 1:
        print("### The runs behind the figures\n")
        print(
            f"The figures are the median of {len(documents)} runs of the same "
            "pipeline on the cluster. The range says how much the cluster moves "
            "them, and the ten clips of the two runs are byte for byte the same, "
            "because the seeds are fixed: the difference is entirely in how long "
            "the machine took to start and to load the weights.\n"
        )
        print("| Quantity | " + " | ".join(_run_name(d) for d in documents) + " | Median | Range |")
        print("| --- | " + " | ".join("---:" for _ in documents) + " | ---: | --- |")
        for label, values, median in (
            ("Startup", [s for s in startup], clip.startup_s),
            (
                "Load of the clip model",
                [
                    float(((d.get("steps") or {})[args.step[0]] or {}).get("load_s") or 0.0)
                    for d in documents
                ],
                clip.load_s,
            ),
            (
                "Median clip",
                [
                    costs.step_median_seconds((d.get("steps") or {})[args.step[0]])
                    for d in documents
                ],
                clip.median_s,
            ),
        ):
            low, high = min(values), max(values)
            print(
                f"| {label} | "
                + " | ".join(f"{value:.3f} s" for value in values)
                + f" | {median:.3f} s | {low:.3f} to {high:.3f} s |"
            )
        print()
    print("### Cost of one asset\n")
    print("| N assets per run | Cost per asset |")
    print("| ---: | ---: |")
    for n, value in sorted(clip.cost_by_n.items()):
        print(f"| {n} | ${value:.6f} |")
    print()
    print(
        f"Full pipeline marginal cost per origin card: "
        f"{_fmt_usd(pipeline_marginal)} "
        f"({pipeline_seconds:.1f} s of generation across the illustration, first frame "
        f"and clip stages). "
        f"Fixed cost per run across the whole pipeline: {_fmt_usd(pipeline_fixed)}."
    )
    return 0


# --------------------------------------------------------------------------
# compare
# --------------------------------------------------------------------------
def cmd_compare(args: argparse.Namespace) -> int:
    """Compare the same step across several GPUs."""
    prices = _load_json(Path(args.prices))
    rows = []
    for item in args.runs:
        if "=" not in item:
            raise SystemExit(f"--runs entries look like platform=path, got {item!r}")
        platform, path = item.split("=", 1)
        document, provenance = metrics_mod.load_metrics(path)
        price = float(
            args.price_per_hour
            if args.price_per_hour is not None
            else _find_gpu_price(prices, platform)["on_demand_per_hour"]
        )
        startup = _resolve_startup(document, args)
        analysis = costs.analyze_step(
            document,
            step=args.step,
            price_per_hour=price,
            api_price_per_asset=args.api_price,
            startup_s=startup,
            n_values=tuple(args.n_values),
        )
        rows.append((platform, price, analysis, provenance.source))

    print("| GPU platform | Price/h | Median s | Load s | c per asset | F per run | cost at N=20 | Breakeven N |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for platform, price, analysis, source in rows:
        breakeven = analysis.breakeven_assets
        breakeven_text = "never (0)" if breakeven == 0 else str(breakeven)
        cost_20 = analysis.cost_by_n.get(20)
        cost_text = f"${cost_20:.4f}" if cost_20 is not None else "-"
        print(
            f"| {platform} | ${price:.2f} | {analysis.median_s:.1f} | {analysis.load_s:.1f} | "
            f"${analysis.marginal_usd:.4f} | ${analysis.fixed_usd:.4f} | {cost_text} | {breakeven_text} |"
        )
    print()
    print(f"Per call API price used: ${args.api_price} per asset. Measurements: "
          + ", ".join(sorted({row[3] for row in rows})) + ".")
    return 0


# --------------------------------------------------------------------------
# spot-price
# --------------------------------------------------------------------------
def cmd_spot_price(args: argparse.Namespace) -> int:
    """Read the live spot prices and, optionally, cost a run at them."""
    try:
        prices = spotprice.fetch_spot_prices()
    except Exception as exc:
        print(f"could not read the spot price API: {exc!r}", file=sys.stderr)
        return 1

    if not prices:
        print("the spot price API returned no prices", file=sys.stderr)
        return 1

    print(f"read at {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC")
    print(f"source: {spotprice.SPOT_PRICE_URL}\n")

    if args.platform:
        shown = [price for price in prices if price.platform == args.platform]
        if args.region:
            shown = [price for price in shown if price.region == args.region]
    else:
        shown = prices

    if not shown:
        print(f"no spot price published for {args.platform} "
              f"in {args.region or 'any region'} right now.")
        print("That usually means there is no preemptible capacity for that")
        print("platform in that region at the moment. Check the Nebius console")
        print("Capacity dashboard before you start a run.")
        return 0

    print("| Platform | Region | Spot price per hour | Effective at |")
    print("| --- | --- | ---: | --- |")
    for price in shown:
        print(
            f"| {price.platform} | {price.region} | ${price.price_per_hour:.4f} | "
            f"{price.effective_at} |"
        )

    if args.platform:
        best = spotprice.find_price(prices, args.platform, args.region)
        if best:
            print(f"\ncheapest {args.platform}"
                  f"{' in ' + best.region if best.region else ''}: "
                  f"${best.price_per_hour:.4f} per GPU hour")
        regions = spotprice.platform_regions(prices, args.platform)
        if regions:
            print(f"regions publishing a {args.platform} spot price right now: "
                  f"{', '.join(regions)}")

    if args.metrics:
        document, provenance = metrics_mod.load_metrics(args.metrics)
        price = None
        if args.platform:
            found = spotprice.find_price(prices, args.platform, args.region)
            if found:
                price = found.price_per_hour
        if price is None:
            print("\nno live price for the requested platform, so no projection")
            return 0
        startup = _resolve_startup(document, args)
        seconds = costs.projected_run_seconds(document, args.n, startup_s=startup)
        run_cost = seconds * price / 3600.0
        analysis = costs.analyze_step(
            document,
            step=args.step,
            price_per_hour=price,
            api_price_per_asset=args.api_price,
            startup_s=startup,
        )
        print(f"\nprojected from {args.metrics}")
        print(f"  provenance              : {provenance.source}")
        print(f"  run duration for {args.n} assets : {seconds:.0f} s")
        print(f"  run cost at ${price:.4f}/h       : ${run_cost:.4f}")
        print(f"  marginal cost c         : ${analysis.marginal_usd:.6f}")
        print(f"  fixed cost F            : ${analysis.fixed_usd:.6f}")
        breakeven = analysis.breakeven_assets
        print(f"  breakeven N             : "
              f"{breakeven if breakeven else 'never (0)'} assets per run")
    return 0


# --------------------------------------------------------------------------
# annotate-startup
# --------------------------------------------------------------------------
def cmd_annotate_startup(args: argparse.Namespace) -> int:
    document, _ = metrics_mod.load_metrics(args.metrics)
    created = datetime.fromisoformat(args.created_at)
    started = datetime.fromisoformat(args.started_at)
    startup_s = (started - created).total_seconds()
    document["startup_s"] = round(startup_s, 3)
    metrics_mod.save_metrics(document, Path(args.metrics))
    print(f"startup_s = {startup_s:.3f} written to {args.metrics}")
    return 0


# --------------------------------------------------------------------------
# verify
# --------------------------------------------------------------------------
def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=False
    ).stdout.strip()


def cmd_verify(args: argparse.Namespace) -> int:
    problems: list[str] = []
    rules = _load_rules()

    name = _git("config", "user.name")
    email = _git("config", "user.email")
    if name != rules["git_user_name"]:
        problems.append(
            f"git user.name is {name!r}, expected {rules['git_user_name']!r}"
        )
    if email != rules["git_user_email"]:
        problems.append(
            f"git user.email is {email!r}, expected {rules['git_user_email']!r}"
        )
    print(f"git user.name  : {name}")
    print(f"git user.email : {email}")

    subjects = [
        line for line in _git("log", "--format=%s").splitlines() if line.strip()
    ]
    pattern = re.compile(rules["commit_pattern"])
    bad_subjects = [s for s in subjects if not pattern.match(s)]
    print(f"commits checked: {len(subjects)}")
    for subject in subjects:
        print(f"  {subject}")
    if bad_subjects:
        problems.append(
            "commit messages that do not match <type>(<scope>): <description>: "
            + "; ".join(bad_subjects)
        )

    tracked = _git("ls-files").splitlines()
    exempt = {entry["path"]: entry.get("reason", "") for entry in rules.get("exempt_files", [])}
    checked = 0
    binary = 0
    for relative in tracked:
        path = REPO_ROOT / relative
        if not path.is_file():
            continue
        if relative in exempt:
            print(f"exempt: {relative} ({exempt[relative]})")
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            # A binary file, such as a rendered asset, has no strings to
            # check. It is counted apart rather than counted as checked.
            binary += 1
            print(f"binary: {relative}")
            continue
        checked += 1
        lowered = text.lower()
        for forbidden in rules["forbidden_strings"]:
            if forbidden.lower() in lowered:
                problems.append(f"{relative} contains the forbidden string {forbidden!r}")
        for char in text:
            code = ord(char)
            if any(low <= code <= high for low, high in CJK_RANGES):
                problems.append(f"{relative} contains a CJK character {char!r}")
                break

    print(f"files checked  : {checked} of {len(tracked)}")
    if binary:
        print(f"binary files   : {binary} (no text to check)")
    if problems:
        print("\nFAILED:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("\nAll checks passed.")
    return 0


# --------------------------------------------------------------------------
# agent
# --------------------------------------------------------------------------
def _records_of_the_plan(records_path: str) -> str:
    """Where the records of a run are, if the plan of the run names them.

    A plan names the records file the way the repository writes it, and
    the checkout of the repository is not always the directory the
    command runs in.
    """
    path = Path(records_path)
    if path.is_file():
        return str(path)
    inside = REPO_ROOT / path
    return str(inside) if inside.is_file() else records_path


def _llm_failure(exc: BaseException) -> str:
    """The message for a failed call to the language model.

    A failure of the balance is the one a reader can fix, so it is
    written out as the steps that fix it. Every other failure is a bug,
    a network problem or a model that answered in the wrong shape, and
    for those the traceback says more than a sentence does, so it is
    raised again.
    """
    from mediagen.agent.models import billing_message, is_billing_error

    if is_billing_error(exc):
        return billing_message()
    raise exc


def cmd_agent(args: argparse.Namespace) -> int:
    """Run the Module 2 questions and write the answers.

    The questions that need a GPU run on the backend that was chosen, and
    the ones that do not run on the LLM alone. Q6 runs on the replay, the
    way its generation tools do in lesson 2.4: the point of that question is
    the control flow around the judge, and the replay holds the two images
    the reference labels reject.
    """
    import asyncio

    from mediagen.agent.backends import ReplayBackend
    from mediagen.agent.models import MissingApiKey, lesson_model
    from mediagen.agent.runner import render, run_all

    questions = tuple(
        int(part) for part in str(args.questions).split(",") if part.strip()
    )
    unknown = [number for number in questions if number not in (1, 2, 3, 4, 5, 6)]
    if unknown:
        raise SystemExit(
            "unknown questions: " + ", ".join(str(number) for number in unknown)
        )
    if not questions:
        raise SystemExit("no questions were asked for")

    replay = ReplayBackend()
    if args.backend == "cluster":
        from mediagen.agent.cluster import ClusterBackend

        backend = ClusterBackend(
            ssh_target=args.ssh,
            scratch_root=args.scratch,
            repo_dir=args.cluster_repo,
            partition=args.partition,
        )
    else:
        backend = replay
        # The replay holds a recorded batch of two images, and not the four
        # images a Job makes, so Q2 and Q3 are questions about a real run.
        questions = tuple(number for number in questions if number not in (2, 3))
        if 2 in tuple(
            int(part) for part in str(args.questions).split(",") if part.strip()
        ):
            print(
                "note: the replay makes no Job, so Q2 and Q3 are left out.",
                file=sys.stderr,
            )

    try:
        model = lesson_model()
    except MissingApiKey as exc:
        raise SystemExit(str(exc))

    print(f"backend   : {backend.name}")
    print(f"judge     : {args.judge_model}")
    print(f"questions : {', '.join(str(number) for number in questions)}")
    print()

    try:
        answers = asyncio.run(
            run_all(
                backend,
                model,
                args.judge_model,
                questions=questions,
                replay_backend=replay,
            )
        )
    except Exception as exc:
        raise SystemExit(_llm_failure(exc))

    text = render(answers, backend.name, args.judge_model)
    print()
    print(text)

    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        header = "<!-- Generated by 'mediagen agent'. Do not edit by hand. -->" + chr(10)
        path.write_text(header + chr(10) + text, encoding="utf-8")
        print(f"written to {path}")
    return 0


# --------------------------------------------------------------------------
# showcase
# --------------------------------------------------------------------------
def cmd_showcase(args: argparse.Namespace) -> int:
    """Run the agent on our own idea, and write what the judge said.

    The homework asks for the agent to work on the idea of Homework 1 and
    for a post about something the judge caught or missed. This is that run:
    our own card, our own brief, the judge's verdict.
    """
    import asyncio

    from mediagen.agent.models import MissingApiKey
    from mediagen.agent.showcase import render, run_showcase

    backend = None
    if args.backend == "cluster":
        from mediagen.agent.cluster import ClusterBackend

        backend = ClusterBackend(
            ssh_target=args.ssh,
            scratch_root=args.scratch,
            repo_dir=args.cluster_repo,
            partition=args.partition,
        )

    try:
        showcase = asyncio.run(
            run_showcase(
                args.judge_model,
                origin=args.origin,
                image=args.image,
                backend=backend,
            )
        )
    except MissingApiKey as exc:
        raise SystemExit(str(exc))
    except Exception as exc:
        raise SystemExit(_llm_failure(exc))
    finally:
        if backend is not None:
            backend.cleanup()

    text = render(showcase)
    print()
    print(text)

    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"written to {path}")
    return 0


# --------------------------------------------------------------------------
# factory
# --------------------------------------------------------------------------
def cmd_factory_plan(args: argparse.Namespace) -> int:
    """Plan a run: the shards, the video sample, and what it will cost.

    The plan is written before anything runs, so the prediction of the
    homework can be compared with what the run really did. The numbers it
    predicts with are the ones of this project's own run, read out of that
    run's metrics file.
    """
    from mediagen.factory.plan import (
        build_plan,
        measurements_from_metrics,
        predict,
        write_shard_csvs,
    )
    from mediagen.records import load_records

    rows = load_records(args.records)
    if args.limit:
        rows = rows[: args.limit]
    record_ids = [record.id for record in rows]

    measurements = None
    if args.baseline:
        measurements = measurements_from_metrics(args.baseline)

    run_dir = Path(args.run_dir)
    plan = build_plan(
        args.records,
        record_ids,
        args.run_id,
        shards=args.shards,
        video_count=args.video_count,
        price_per_hour=args.price_per_hour,
        on_demand_price_per_hour=args.on_demand_price_per_hour,
        measurements=measurements,
    )
    write_shard_csvs(plan, args.records, run_dir)
    plan.save(run_dir / "plan.json")
    prediction = predict(plan)

    print(f"run       : {plan.run_id}")
    print(f"records   : {prediction['records']}")
    print(f"jobs      : {prediction['jobs']}")
    print(f"video     : {len(plan.video_sample)} records, seed 42")
    print(f"wall      : {prediction['predicted_wall_min']} min predicted")
    print(
        f"cost      : ${prediction['predicted_cost_usd']:.4f} predicted at "
        f"${plan.price_per_hour:.2f}/h, "
        f"${prediction['predicted_cost_at_on_demand_usd']:.4f} at on demand"
    )
    print(f"plan      : {run_dir / 'plan.json'}")
    print(f"shards    : {run_dir}/shard-*.csv")
    if measurements is not None:
        print(f"measured  : {measurements.source}")
    return 0


def cmd_factory_summary(args: argparse.Namespace) -> int:
    """Read a run's own files and write its summary.

    The summary is not typed in: the plan says what was intended, the event
    logs say what happened and the verdicts say what was good enough.
    """
    from mediagen.factory.limits import Limits
    from mediagen.factory.plan import Plan
    from mediagen.factory.summary import (
        render_answers,
        render_form_answers,
        save_summary,
        summarise,
    )

    run_dir = Path(args.run_dir)
    plan_path = Path(args.plan) if args.plan else run_dir / "plan.json"
    plan = Plan.load(plan_path) if plan_path.is_file() else None

    limits = Limits(
        budget_usd=args.budget_usd,
        timeout_s=args.timeout_s,
        min_acceptance_rate=args.min_acceptance_rate,
    )
    summary = summarise(
        run_dir,
        plan=plan,
        limits=limits,
        baseline_metrics=args.baseline if args.baseline else None,
    )
    path = save_summary(summary, run_dir)

    print(f"run            : {summary['run_id']}")
    print(f"records        : {summary['records']}")
    print(f"jobs           : {summary['jobs']} ({summary['peak_parallel_jobs']} at peak)")
    print(f"completed      : {summary['completed']}")
    print(f"dead-lettered  : {summary['dead_lettered']}")
    print(f"wall clock     : {summary['actual_wall_min']} min")
    print(f"billable time  : {summary['gpu_seconds']} s")
    print(f"total cost     : ${summary['total_cost_usd']:.4f}")
    print(f"saved vs on    : ${summary['saved_vs_on_demand_usd']:.4f}")
    if summary.get("judge_pass_rate") is not None:
        print(f"judge pass rate: {summary['judge_pass_rate']:.2f}%")
    if summary.get("cost_per_accepted_asset_usd") is not None:
        print(
            "cost per accepted asset: "
            f"${summary['cost_per_accepted_asset_usd']:.6f}"
        )
    resume = summary.get("resume") or {}
    print(
        "resume         : "
        f"{resume.get('done_before_interruption', 0)} done before the kill, "
        f"{resume.get('regenerated_after_resume', 0)} regenerated after it"
    )
    if summary.get("stop_reason"):
        print(f"stopped because: {summary['stop_reason']}")
    print(f"written to     : {path}")

    if args.answers:
        answers_path = Path(args.answers)
        answers_path.parent.mkdir(parents=True, exist_ok=True)
        header = (
            "<!-- Generated by 'mediagen factory summary'. "
            "Do not edit by hand. -->" + chr(10) + chr(10)
        )
        answers_path.write_text(header + render_answers(summary), encoding="utf-8")
        print(f"answers        : {answers_path}")

    if args.form_answers:
        form_path = Path(args.form_answers)
        form_path.parent.mkdir(parents=True, exist_ok=True)
        form_header = (
            "<!-- Generated by 'mediagen factory summary --form-answers'. "
            "Do not edit by hand. -->" + chr(10) + chr(10)
        )
        form_path.write_text(
            form_header + render_form_answers(summary), encoding="utf-8"
        )
        print(f"form answers   : {form_path}")
    return 0


def cmd_factory_judge(args: argparse.Namespace) -> int:
    """Judge the assets of a run and write the verdicts.

    The judge can run while the run is running, which is what makes the
    minimum acceptance rate a limit of the run and not a report about it
    afterwards. With --watch it keeps looking for assets that are not
    judged yet.
    """
    import asyncio
    import time as time_mod

    from mediagen.agent.models import MissingApiKey
    from mediagen.factory.plan import Plan
    from mediagen.factory.quality import judge_run

    run_dir = Path(args.run_dir)
    records_path = args.records
    if not records_path:
        plan_path = Path(args.plan) if args.plan else run_dir / "plan.json"
        if plan_path.is_file():
            records_path = _records_of_the_plan(Plan.load(plan_path).records_path)
    if not records_path:
        raise SystemExit("the records file is needed; give --records")

    async def judge_once() -> dict[str, Any]:
        return await judge_run(
            run_dir, records_path, args.judge_model, stage=args.stage
        )

    try:
        result = asyncio.run(judge_once())
    except MissingApiKey as exc:
        raise SystemExit(str(exc))
    except Exception as exc:
        raise SystemExit(_llm_failure(exc))

    print(
        f"judged {result['judged']} assets, {result['accepted']} passed "
        f"({result['pass_rate']:.2f}%)"
    )

    if args.watch:
        print(f"watching {run_dir} every {args.interval} s, ctrl-c to stop")
        try:
            while True:
                time_mod.sleep(args.interval)
                try:
                    result = asyncio.run(judge_once())
                except Exception as exc:
                    raise SystemExit(_llm_failure(exc))
                print(
                    f"judged {result['judged']} assets, {result['accepted']} passed "
                    f"({result['pass_rate']:.2f}%)"
                )
        except KeyboardInterrupt:
            print("stopped")
    return 0


def cmd_factory_traces(args: argparse.Namespace) -> int:
    """Trace every record of a run, and write the three numbers.

    The traces are written in a file of the run, so they can be read
    without a tracing server, and they are sent to one as well when
    there is one to send them to.
    """
    from mediagen.factory.plan import Plan
    from mediagen.factory.traces import (
        build_traces,
        trace_metrics,
        write_trace_metrics,
        write_traces,
    )

    run_dir = Path(args.run_dir)
    plan_path = Path(args.plan) if args.plan else run_dir / "plan.json"
    plan = Plan.load(plan_path) if plan_path.is_file() else None

    traces, overhead = build_traces(run_dir, plan)
    metrics = trace_metrics(run_dir, plan, traces, overhead)
    traces_path = write_traces(run_dir, traces, overhead)
    metrics_path = write_trace_metrics(run_dir, metrics)

    records = metrics["records"]
    print(f"run                 : {metrics['run_id']}")
    print(
        f"records             : {records['valid']} drawn, "
        f"{records['reviewed']} reviewed, {records['accepted']} accepted"
    )
    print(f"success rate        : {metrics['success_rate']}")
    print(f"p95 per asset (s)   : {metrics['p95_time_per_asset_s']}")
    print(f"cost per accepted   : {metrics['cost_per_accepted_asset_usd']}")
    print(f"fixed cost share    : {metrics['fixed_cost_share']}")
    print(f"traces              : {traces_path}")
    print(f"metrics             : {metrics_path}")

    if args.mlflow:
        from mediagen.factory.observability import export

        result = export(
            traces,
            overhead,
            metrics["run_id"],
            args.tracking_uri,
        )
        print(f"tracing server      : {result['tracking_uri']}")
        print(f"experiment          : {result['experiment']}")
    return 0


def cmd_factory_slo(args: argparse.Namespace) -> int:
    """Check a run against its own targets, and write the verdict down.

    A target that cannot be shown fails. The check writes its table
    into the file of the run and keeps the decision that is written
    underneath it.
    """
    from mediagen.factory.plan import Plan
    from mediagen.factory.slo import (
        LABELS,
        REPORT_FILE,
        check,
        load_targets,
        recovery_evidence,
        render,
        secrets_evidence,
        write_report,
    )
    from mediagen.factory.traces import (
        build_traces,
        read_trace_metrics,
        trace_metrics,
    )

    run_dir = Path(args.run_dir)
    plan_path = Path(args.plan) if args.plan else run_dir / "plan.json"
    plan = Plan.load(plan_path) if plan_path.is_file() else None
    targets = load_targets(args.slo)

    stored = read_trace_metrics(run_dir)
    if stored is not None:
        actual = {key: stored.get(key) for key in LABELS}
        source = "trace_metrics.json (the traces of the run)"
    else:
        traces, overhead = build_traces(run_dir, plan)
        metrics = trace_metrics(run_dir, plan, traces, overhead)
        actual = {key: metrics.get(key) for key in LABELS}
        source = "the run's own files"

    rows = check(actual, targets)
    summary_path = run_dir / "summary.json"
    summary: dict[str, Any] = {}
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    recovery, recovery_text = recovery_evidence(summary)
    secrets, secrets_text = secrets_evidence(run_dir)
    evidence = [
        f"Recovery: {recovery}: {recovery_text}",
        f"Permissions, secrets part: {secrets}: {secrets_text}",
    ]
    passed = all(row["pass"] for row in rows)
    run_id = plan.run_id if plan is not None else run_dir.name
    path = write_report(
        run_dir / REPORT_FILE, run_id, render(source, rows, evidence, passed)
    )

    print(f"source              : {source}")
    print(f"{'target':<30}{'threshold':>12}{'actual':>14}   result")
    for row in rows:
        result = "PASS" if row["pass"] else "FAIL"
        print(
            f"{LABELS.get(row['key'], row['key']):<30}"
            f"{row['target']:>12}{str(row['actual']):>14}   {result}"
        )
    print(f"SLO                 : {'PASS' if passed else 'FAIL'}")
    for line in evidence:
        print(f"  {line}")
    print(f"written to          : {path}")
    return 1 if args.check and not passed else 0


def cmd_factory_secrets(args: argparse.Namespace) -> int:
    """Scan a run folder for credentials, and write the evidence."""
    from mediagen.factory.secrets import scan, write_report

    run_dir = Path(args.run_dir)
    report = scan(run_dir)
    path = write_report(run_dir, report)

    print(f"files scanned : {report['files_scanned']}")
    print(f"rules         : {len(report['rules'])}")
    if report["clean"]:
        print("result        : clean")
    else:
        print(f"result        : {len(report['findings'])} possible secrets")
        for finding in report["findings"]:
            print(
                f"  {finding['file']}:{finding['line']} "
                f"{finding['rule']} ({finding['fingerprint']})"
            )
    print(f"written to    : {path}")
    return 1 if report["findings"] else 0


def cmd_factory_evals(args: argparse.Namespace) -> int:
    """The golden set, the judge against it, and the baseline of the run.

    The agreement of the judge with the human labels is only reported
    when the judge has run. The checks of the assets are what can be
    measured without a model, and they are never counted as the judge.
    """
    import asyncio

    from mediagen.factory.evals import (
        EVALS_FILE,
        LABELS_FILE,
        agreement,
        check_assets,
        picture_files,
        read_golden_set,
        read_verdicts,
        write_labels,
    )
    from mediagen.factory.quality import read_verdicts as read_run_verdicts

    run_dir = Path(args.run_dir)
    golden = read_golden_set(args.golden)
    labels_path = write_labels(run_dir / LABELS_FILE, golden)

    if args.judge:
        asyncio.run(_judge_golden_set(args, golden))

    golden_verdicts = read_verdicts(args.golden_verdicts)
    agreed = agreement(golden, golden_verdicts)
    if not golden_verdicts:
        agreed["reason"] = (
            "the judge has not been run on the golden set, so there is "
            "nothing to agree with yet"
        )

    run_verdicts = read_run_verdicts(run_dir)
    pictures = picture_files(run_dir)
    checks = check_assets(pictures)
    accepted = sum(1 for verdict in run_verdicts.values() if verdict == "PASS")

    baseline = {
        "run_id": run_dir.name,
        "golden_set": agreed,
        "run": {
            "assets": len(pictures),
            "judged": len(run_verdicts),
            "accepted": accepted,
            "pass_rate": (
                round(accepted / len(run_verdicts), 4) if run_verdicts else None
            ),
            "reason": (
                ""
                if run_verdicts
                else "the judge has not looked at the assets of this run"
            ),
        },
        "checks": checks,
        "baseline_pass_rate": agreed.get("agreement"),
    }
    path = run_dir / EVALS_FILE
    path.write_text(json.dumps(baseline, indent=2) + chr(10), encoding="utf-8")

    print(f"golden set         : {len(golden)} assets with human labels")
    print(
        f"judge agreement    : {agreed['agreement']} "
        f"({agreed['matching']} of {agreed['judged']})"
    )
    print(f"judged in the run  : {len(run_verdicts)} of {len(pictures)}")
    print(f"checks             : {checks['summary']}")
    print(f"labels             : {labels_path}")
    print(f"baseline           : {path}")
    return 0


async def _judge_golden_set(
    args: argparse.Namespace,
    golden: list[dict[str, str]],
) -> None:
    """Run the judge on the golden set, and write the verdicts.

    The brief is the course's own brief, because the golden set is
    the course's fixtures and a judge with the wrong brief answers a
    different question.
    """
    from mediagen.agent.card import fixtures_dir
    from mediagen.agent.judge import image_judge_for, judge
    from mediagen.agent.models import MissingApiKey, token_factory_model
    from mediagen.agent.runner import FULL_BRIEF, SHORT_BRIEF

    briefs = {"full": FULL_BRIEF, "short": SHORT_BRIEF}
    rows: list[dict[str, Any]] = []
    for entry in golden:
        image = fixtures_dir() / entry["asset"]
        if not image.is_file():
            continue
        agent = image_judge_for(
            token_factory_model(args.judge_model), briefs.get(entry["brief"], FULL_BRIEF)
        )
        for _ in range(args.calls):
            try:
                result = await judge(agent, image)
            except MissingApiKey:
                raise
            except Exception as error:  # pragma: no cover - needs a network
                raise SystemExit(_llm_failure(error)) from error
            rows.append(
                {
                    "asset": entry["asset"],
                    "label": entry["label"],
                    "verdict": result.output.verdict,
                }
            )
    target = Path(args.golden_verdicts)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + chr(10))
    print(f"judged {len(rows)} times, written to {target}")


def cmd_factory_publish(args: argparse.Namespace) -> int:
    """Put the assets of a run into object storage, and write the manifest."""
    from mediagen.factory.plan import Plan
    from mediagen.factory.storage import publish, write_manifest

    run_dir = Path(args.run_dir)
    plan_path = Path(args.plan) if args.plan else run_dir / "plan.json"
    plan = Plan.load(plan_path) if plan_path.is_file() else None
    run_id = plan.run_id if plan is not None else run_dir.name

    manifest = publish(
        run_dir,
        run_id,
        args.target,
        backend=args.backend,
        endpoint_url=args.endpoint_url,
        prefix=args.prefix,
        profile=args.profile,
        dry_run=args.dry_run,
    )
    path = write_manifest(run_dir, manifest)

    print(f"backend       : {manifest['backend']}")
    print(f"target        : {manifest['target']}")
    print(f"assets        : {manifest['assets']}")
    print(f"bytes         : {manifest['bytes']}")
    if args.dry_run:
        print("dry run       : nothing was uploaded")
    for key in manifest["keys"][:10]:
        print(f"  {key}")
    print(f"manifest      : {path}")
    return 0


# --------------------------------------------------------------------------
# parser
# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mediagen", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    plan = sub.add_parser("plan", help="show the records and the prompts")
    plan.add_argument("--records", default=str(DEFAULT_RECORDS))
    plan.add_argument("--limit", type=int, default=0)
    plan.set_defaults(func=cmd_plan)

    for name, help_text in (
        ("analyze", "turn a metrics file into a cost table"),
        ("report", "print the homework answers"),
    ):
        command = sub.add_parser(name, help=help_text)
        # More than one metrics file means more than one run of the same
        # pipeline, and the analysis takes the median of them.
        command.add_argument(
            "--metrics",
            action="append",
            default=None,
            help="a metrics file; give it once per run to analyse them together",
        )
        command.add_argument("--prices", default=str(DEFAULT_PRICES))
        command.add_argument("--api-prices", default=str(DEFAULT_API_PRICES))
        # The platform defaults to the one the run was recorded on, because
        # a metrics file that says it ran on an L40S has to be costed at the
        # price of an L40S. It used to default to the H100, which priced
        # every other run at more than three times its real cost and made
        # a cheap run look as if it never broke even.
        command.add_argument("--platform", default=None)
        command.add_argument("--price-per-hour", type=float, default=None)
        command.add_argument(
            "--api-endpoint", default="fal-ai/wan/v2.2-a14b/image-to-video"
        )
        command.add_argument("--resolution", default="480p")
        command.add_argument("--startup-s", type=float, default=None)
        command.add_argument("--startup-file", default=str(DEFAULT_STARTUP))
        command.add_argument(
            "--step", action="append", default=None, help="step to analyse"
        )
        # The default is left unset on purpose. An append action appends to
        # a list default in place, so "--step clip" would have produced
        # ["clip", "clip"] and analysed the same step twice.
        if name == "report":
            command.set_defaults(func=cmd_report)
        else:
            command.set_defaults(func=cmd_analyze)

    compare = sub.add_parser("compare", help="compare one step across several GPUs")
    compare.add_argument("--runs", action="append", required=True,
                          help="platform=path/to/metrics.json")
    compare.add_argument("--prices", default=str(DEFAULT_PRICES))
    compare.add_argument("--platform", default=H100.platform)
    compare.add_argument("--price-per-hour", type=float, default=None)
    compare.add_argument("--step", default="clip")
    compare.add_argument("--api-price", type=float, default=0.2025)
    compare.add_argument("--startup-s", type=float, default=None)
    compare.add_argument("--startup-file", default=str(DEFAULT_STARTUP))
    compare.add_argument("--n-values", type=int, action="append", default=None)
    compare.set_defaults(func=cmd_compare)

    spot = sub.add_parser("spot-price", help="read the live preemptible prices")
    spot.add_argument("--platform", default=None)
    spot.add_argument("--region", default=None)
    spot.add_argument("--metrics", default=None)
    spot.add_argument("--step", default="clip")
    spot.add_argument("--n", type=int, default=10)
    spot.add_argument("--api-price", type=float, default=0.2025)
    spot.add_argument("--startup-s", type=float, default=None)
    spot.add_argument("--startup-file", default=str(DEFAULT_STARTUP))
    spot.set_defaults(func=cmd_spot_price)

    agent = sub.add_parser("agent", help="run the Module 2 questions")
    agent.add_argument(
        "--backend",
        choices=("cluster", "replay"),
        default="replay",
        help="where the GPU of Q1 to Q3 comes from",
    )
    agent.add_argument(
        "--questions",
        default="1,2,3,4,5,6",
        help="the questions to run, for example 4,5,6",
    )
    agent.add_argument(
        "--judge-model",
        default=MODEL_NAME,
        help="the model the judge runs on, with no fallback",
    )
    agent.add_argument(
        "--out",
        default=str(REPO_ROOT / "docs" / "homework-2-answers.generated.md"),
        help="where the answers are written",
    )
    agent.add_argument(
        "--ssh", default=None, help="the host the cluster commands are run on"
    )
    agent.add_argument(
        "--scratch", default=None, help="the scratch root of the cluster"
    )
    agent.add_argument(
        "--cluster-repo", default=None, help="the checkout on the cluster"
    )
    agent.add_argument(
        "--partition", default=None, help="the partition the cluster jobs go to"
    )
    agent.set_defaults(func=cmd_agent)

    showcase = sub.add_parser(
        "showcase", help="run the agent on our own idea, with our own brief"
    )
    showcase.add_argument(
        "--origin",
        default="o01",
        help="the origin card to show, from data/origins.csv",
    )
    showcase.add_argument(
        "--image",
        default=None,
        help="the image to judge; the asset of the Module 1 run by default",
    )
    showcase.add_argument(
        "--backend",
        choices=("none", "cluster"),
        default="none",
        help="where a fresh keyframe comes from; none means our own asset",
    )
    showcase.add_argument(
        "--judge-model",
        default=MODEL_NAME,
        help="the model the judge runs on, with no fallback",
    )
    showcase.add_argument(
        "--out",
        default=str(REPO_ROOT / "docs" / "showcase.generated.md"),
        help="where the showcase is written",
    )
    showcase.add_argument(
        "--ssh", default=None, help="the host the cluster commands are run on"
    )
    showcase.add_argument(
        "--scratch", default=None, help="the scratch root of the cluster"
    )
    showcase.add_argument(
        "--cluster-repo", default=None, help="the checkout on the cluster"
    )
    showcase.add_argument(
        "--partition", default=None, help="the partition the cluster jobs go to"
    )
    showcase.set_defaults(func=cmd_showcase)

    factory = sub.add_parser(
        "factory",
        help="run the Module 3 factory: plan a batch, judge it, summarise it",
    )
    factory_sub = factory.add_subparsers(dest="factory_command", required=True)

    factory_plan = factory_sub.add_parser(
        "plan", help="split a batch over jobs and predict what it costs"
    )
    factory_plan.add_argument("--records", default=str(DEFAULT_RECORDS))
    factory_plan.add_argument("--limit", type=int, default=0)
    factory_plan.add_argument("--run-id", default="factory")
    factory_plan.add_argument(
        "--run-dir", default="runs/factory", help="where the plan and the shards go"
    )
    factory_plan.add_argument(
        "--shards", type=int, default=5, help="how many jobs the run is split over"
    )
    factory_plan.add_argument(
        "--video-count", type=int, default=10, help="how many records are animated"
    )
    factory_plan.add_argument(
        "--price-per-hour",
        type=float,
        default=SPOT_PRICE_PER_HOUR,
        help="the preemptible rate of the GPU per hour",
    )
    factory_plan.add_argument(
        "--on-demand-price-per-hour",
        type=float,
        default=ON_DEMAND_PRICE_PER_HOUR,
        help="the on demand rate of the same GPU per hour",
    )
    factory_plan.add_argument(
        "--baseline",
        default=str(DEFAULT_BASELINE),
        help="the metrics file the prediction is measured against",
    )
    factory_plan.set_defaults(func=cmd_factory_plan)

    factory_summary = factory_sub.add_parser(
        "summary", help="summarise a run and write the homework answers"
    )
    factory_summary.add_argument("--run-dir", required=True)
    factory_summary.add_argument(
        "--plan", default=None, help="the plan of the run, if it is not in the run dir"
    )
    factory_summary.add_argument(
        "--baseline",
        default=str(DEFAULT_BASELINE),
        help="the metrics file of the earlier run, for the comparison",
    )
    factory_summary.add_argument(
        "--budget-usd", type=float, default=0.0, help="the spending limit of the run"
    )
    factory_summary.add_argument(
        "--timeout-s", type=float, default=0.0, help="the time limit of the run"
    )
    factory_summary.add_argument(
        "--min-acceptance-rate",
        type=float,
        default=0.0,
        help="the minimum acceptance rate of the run, in percent",
    )
    factory_summary.add_argument(
        "--answers",
        default=str(REPO_ROOT / "docs" / "homework-3-answers.generated.md"),
        help="where the answers of the homework are written",
    )
    factory_summary.add_argument(
        "--form-answers",
        default=str(REPO_ROOT / "docs" / "homework-3-form-answers.generated.md"),
        help="where the four answers of the submission form are written",
    )
    factory_summary.set_defaults(func=cmd_factory_summary)

    factory_judge = factory_sub.add_parser(
        "judge", help="judge the assets of a run and write the verdicts"
    )
    factory_judge.add_argument("--run-dir", required=True)
    factory_judge.add_argument(
        "--records", default=None, help="the records of the run, if not in the plan"
    )
    factory_judge.add_argument("--plan", default=None)
    factory_judge.add_argument("--stage", default="illustration")
    factory_judge.add_argument("--judge-model", default=MODEL_NAME)
    factory_judge.add_argument(
        "--watch",
        action="store_true",
        help="keep judging the assets that appear while the run is running",
    )
    factory_judge.add_argument(
        "--interval", type=float, default=30.0, help="how often the watcher looks"
    )
    factory_judge.set_defaults(func=cmd_factory_judge)

    factory_traces = factory_sub.add_parser(
        "traces",
        help="trace every record of a run and write the three numbers",
    )
    factory_traces.add_argument("--run-dir", required=True)
    factory_traces.add_argument("--plan", default=None)
    factory_traces.add_argument(
        "--mlflow",
        action="store_true",
        help="also send the traces to a tracing server",
    )
    factory_traces.add_argument(
        "--tracking-uri",
        default=None,
        help="where the tracing server keeps the traces",
    )
    factory_traces.set_defaults(func=cmd_factory_traces)

    factory_slo = factory_sub.add_parser(
        "slo", help="check a run against its own targets"
    )
    factory_slo.add_argument("--run-dir", required=True)
    factory_slo.add_argument("--plan", default=None)
    factory_slo.add_argument(
        "--slo",
        default=str(REPO_ROOT / "data" / "slo.json"),
        help="the targets of the service level objective",
    )
    factory_slo.add_argument(
        "--check",
        action="store_true",
        help="exit 1 when a target is missed",
    )
    factory_slo.set_defaults(func=cmd_factory_slo)

    factory_secrets = factory_sub.add_parser(
        "secrets-scan", help="scan a run folder for credentials"
    )
    factory_secrets.add_argument("--run-dir", required=True)
    factory_secrets.set_defaults(func=cmd_factory_secrets)

    factory_evals = factory_sub.add_parser(
        "evals", help="the golden set, the judge against it and the baseline"
    )
    factory_evals.add_argument("--run-dir", required=True)
    factory_evals.add_argument(
        "--golden",
        default=str(REPO_ROOT / "data" / "eval" / "golden_set.csv"),
        help="the golden set of human labels",
    )
    factory_evals.add_argument(
        "--golden-verdicts",
        default=str(REPO_ROOT / "data" / "eval" / "golden_verdicts.jsonl"),
        help="where the verdicts on the golden set are kept",
    )
    factory_evals.add_argument(
        "--judge",
        action="store_true",
        help="run the judge on the golden set first, which needs a key",
    )
    factory_evals.add_argument("--judge-model", default=MODEL_NAME)
    factory_evals.add_argument(
        "--calls",
        type=int,
        default=5,
        help="how many times the judge looks at each golden asset",
    )
    factory_evals.set_defaults(func=cmd_factory_evals)

    factory_publish = factory_sub.add_parser(
        "publish", help="put the assets of a run into object storage"
    )
    factory_publish.add_argument("--run-dir", required=True)
    factory_publish.add_argument("--plan", default=None)
    factory_publish.add_argument(
        "--target",
        required=True,
        help="the bucket, or the directory of the local backend",
    )
    factory_publish.add_argument(
        "--backend",
        choices=("s3", "local"),
        default="s3",
        help="the object storage to publish to",
    )
    factory_publish.add_argument(
        "--endpoint-url",
        default=None,
        help="the endpoint of an S3-compatible storage",
    )
    factory_publish.add_argument("--prefix", default="")
    factory_publish.add_argument(
        "--profile",
        default=None,
        help="the profile of the credentials to use",
    )
    factory_publish.add_argument(
        "--dry-run",
        action="store_true",
        help="write the manifest and upload nothing",
    )
    factory_publish.set_defaults(func=cmd_factory_publish)

    annotate = sub.add_parser("annotate-startup", help="fill in the machine startup")
    annotate.add_argument("--metrics", required=True)
    annotate.add_argument("--created-at", required=True)
    annotate.add_argument("--started-at", required=True)
    annotate.set_defaults(func=cmd_annotate_startup)

    verify = sub.add_parser("verify", help="check the repository against its house rules")
    verify.set_defaults(func=cmd_verify)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in ("analyze", "report") and args.step is None:
        args.step = ["clip"]
    if args.command == "compare" and not args.n_values:
        args.n_values = [20]
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
