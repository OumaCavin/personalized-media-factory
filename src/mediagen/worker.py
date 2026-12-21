"""The GPU worker: ten origins in, ten animations out, with the timings written down.

This module runs inside the container, on the GPU, inside a Nebius Serverless AI
Job. It does four things and nothing else:

1. read the origin records,
2. draw one illustration per origin with Sana,
3. turn each illustration into a five second clip with Wan2.2,
4. write the assets and a metrics file that records every second spent.

The GPU heavy imports are inside the functions, so this module can be imported
on a laptop without a GPU. That matters, because the analysis and the tests run
on a laptop and the worker does not.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mediagen import metrics as metrics_mod
from mediagen.records import Origin, load_records
from mediagen.specs import (
    DEFAULT_PROFILE,
    IMAGE_SETTINGS,
    PROFILES,
    RunProfile,
    SANA,
    VIDEO_SETTINGS,
    VideoSettings,
    WAN_I2V,
    WAN_TI2V_5B,
)

#: The steps the worker can run, in the order it runs them.
STEPS = ("illustration", "first_frame", "clip")

#: The file each stage writes, and the name of the file that records it.
#:
#: A resumed run has to keep the timings of the stages it skips, otherwise the
#: metrics file describes a run that never happened. Each stage therefore
#: writes its own timings next to the assets it produced, and a resumed run
#: reads them back.
STAGE_OUTPUTS = {
    "illustration": "illustration.png",
    "first_frame": "first_frame.png",
    "clip": "clip.mp4",
}

#: The stages whose assets are recorded in the metrics file. The first
#: frame is a crop of the illustration and is not an asset of its own.
ASSET_STAGES = ("illustration", "clip")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _record_step(step: dict[str, Any], key: str, seconds: float) -> None:
    step["latency_s"][key] = round(seconds, 3)
    values = list(step["latency_s"].values())
    step["median_s"] = round(sorted(values)[len(values) // 2], 3) if len(values) % 2 else None
    if values:
        ordered = sorted(values)
        middle = len(ordered) // 2
        if len(ordered) % 2:
            step["median_s"] = round(ordered[middle], 3)
        else:
            step["median_s"] = round((ordered[middle - 1] + ordered[middle]) / 2, 3)
    step["total_s"] = round(sum(values), 3)


def load_sana_pipeline():
    """Load Sana onto the GPU.

    The Sana recipe needs the transformer in fp16 and the text encoder and VAE
    in bf16, otherwise the output is black.
    """
    import torch
    from diffusers import SanaPipeline

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; this worker needs a GPU runtime")
    pipe = SanaPipeline.from_pretrained(
        SANA.repo_id,
        revision=SANA.revision,
        variant="fp16",
        torch_dtype=torch.float16,
    ).to("cuda")
    pipe.text_encoder.to(torch.bfloat16)
    pipe.vae.to(torch.bfloat16)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def load_wan_pipeline(profile: RunProfile, cpu_offload: bool = False):
    """Load the clip model of a profile onto the GPU.

    The two Wan models are loaded by the same pipeline class but not in the
    same way. The A14B model is a mixture of two experts and the pipeline
    carries its own VAE. The TI2V-5B model is a single expert with the
    Wan2.2-VAE, which is loaded in float32 on purpose: that VAE is the part
    that is sensitive to its precision, and the model card loads it that way.

    The TI2V-5B model is loaded with ``expand_timesteps`` switched on, which
    is the flag its own model index sets and the one its timestep schedule
    needs.
    """
    import torch
    from diffusers import WanImageToVideoPipeline

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; this worker needs a GPU runtime")

    model = profile.clip_model
    if model.key == WAN_TI2V_5B.key:
        from diffusers import AutoencoderKLWan

        vae = AutoencoderKLWan.from_pretrained(
            model.repo_id,
            revision=model.revision,
            subfolder="vae",
            torch_dtype=torch.float32,
        )
        pipe = WanImageToVideoPipeline.from_pretrained(
            model.repo_id,
            revision=model.revision,
            vae=vae,
            torch_dtype=torch.bfloat16,
            expand_timesteps=True,
        )
    else:
        pipe = WanImageToVideoPipeline.from_pretrained(
            model.repo_id,
            revision=model.revision,
            torch_dtype=torch.bfloat16,
        )

    if cpu_offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe = pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


#: How dark a pixel has to be to count as padding rather than as picture.
PADDING_THRESHOLD = 40


def trim_padding(image, axis: str = "horizontal"):
    """Cut the black padding off an illustration, on the axis that shows.

    Sana draws in the shape it is asked for, but it does not always fill it.
    Some illustrations come out as a portrait composition inside the square
    canvas, with the sides padded in black, and cropping that square to the
    clip's landscape shape keeps the padding: the card comes out with two
    black bars down its sides. Cutting the padding off first is what the crop
    should have done.

    Only the axis the crop keeps is trimmed, because only the padding on that
    axis survives the crop. A portrait picture cut into a landscape frame
    keeps its full width, so its side padding is the part that shows, and a
    dark sky at the top of the picture is left alone.

    A border is padding only when it is dark all the way along it. A night
    sky has bright pixels in the strip beside it, and nothing is cut off one.
    """
    grey = image.convert("L")
    width, height = image.width, image.height
    box = grey.point(lambda value: 255 if value > PADDING_THRESHOLD else 0).getbbox()
    if box is None:
        return image
    left, top, right, bottom = box

    if axis == "horizontal":
        if (right - left) < width * 0.4:
            return image
        strips = ((0, 0, left, height), (right, 0, width, height))
        if any(
            grey.crop(strip).getextrema()[1] > PADDING_THRESHOLD
            for strip in strips
            if strip[2] > strip[0]
        ):
            return image
        return image.crop((left, 0, right, height))

    if (bottom - top) < height * 0.4:
        return image
    strips = ((left, 0, right, top), (left, bottom, right, height))
    if any(
        grey.crop(strip).getextrema()[1] > PADDING_THRESHOLD
        for strip in strips
        if strip[3] > strip[1]
    ):
        return image
    return image.crop((0, top, width, bottom))


def make_first_frame(
    illustration_path: Path,
    target: Path,
    width: int = VIDEO_SETTINGS.width,
    height: int = VIDEO_SETTINGS.height,
) -> float:
    """Crop the square illustration to the clip aspect ratio and resize it.

    The crop is a centre crop to the clip's shape followed by a resize, after
    any black padding on the axis the crop keeps has been cut off. It runs on
    the CPU, but it runs on the GPU machine, so it is billed at the GPU price
    and is counted in the per asset time.
    """
    from PIL import Image

    started = time.perf_counter()
    target_width, target_height = width, height
    with Image.open(illustration_path) as image:
        image = image.convert("RGB")
        source_ratio = image.width / image.height
        target_ratio = target_width / target_height
        if source_ratio > target_ratio:
            # The crop keeps the full height and takes the sides.
            image = trim_padding(image, axis="vertical")
            source_ratio = image.width / image.height
            if source_ratio > target_ratio:
                new_width = int(round(image.height * target_ratio))
                left = (image.width - new_width) // 2
                image = image.crop((left, 0, left + new_width, image.height))
        else:
            # The crop keeps the full width and takes the top and the bottom.
            image = trim_padding(image, axis="horizontal")
            source_ratio = image.width / image.height
            if source_ratio > target_ratio:
                new_width = int(round(image.height * target_ratio))
                left = (image.width - new_width) // 2
                image = image.crop((left, 0, left + new_width, image.height))
            else:
                new_height = int(round(image.width / target_ratio))
                top = (image.height - new_height) // 2
                image = image.crop((0, top, image.width, top + new_height))
        image = image.resize((target_width, target_height), Image.LANCZOS)
        image.save(target, format="PNG")
    return time.perf_counter() - started


def stage_copy(source: Path, target: Path) -> None:
    """Copy a finished file into place.

    Object storage mounts do not support the seeking writes that MP4 and WAV
    writers do, so those files are written to local disk first and copied over
    once they are complete.

    The copy lands under a name of its own and is then renamed over the
    target, so the target either is not there or is the whole file. A job
    that is killed in the middle of a copy leaves the name of its own
    behind, and a resumed job does not mistake a half written file for a
    finished one.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary_path(target)
    shutil.copyfile(source, temporary)
    os.replace(temporary, target)


def _temporary_path(target: Path) -> Path:
    """The name a file is written under before it is renamed into place.

    The extension stays at the end, because the writers of images and of
    video read the format out of it. A name that ends in ".part" is a name
    that PIL cannot read a format from, and the write fails with "unknown
    file extension" before the first byte is written.
    """
    return target.with_name(f"{target.stem}.part{target.suffix}")


def _atomic_save(target: Path, write):
    """Write a file in a way that a killed job cannot leave half of.

    The file is written under a name of its own and then renamed over the
    target. A resumed job skips a record when its file is there, so a half
    written file that was taken for a finished one would leave a truncated
    asset in the run and count it as done.
    """
    temporary = _temporary_path(target)
    result = write(temporary)
    os.replace(temporary, target)
    return result


def _stage_record_path(out: Path, stage: str) -> Path:
    """Where the timings of one stage are kept next to the assets it made."""
    return out / "steps" / f"{stage}.json"


def _stage_is_complete(out: Path, records: list[Origin], stage: str) -> bool:
    """Whether every record already has this stage's output."""
    name = STAGE_OUTPUTS[stage]
    return all((out / "cards" / record.id / name).is_file() for record in records)


def _save_stage_record(out: Path, stage: str, step: dict[str, Any]) -> None:
    path = _stage_record_path(out, stage)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(step, indent=2) + "\n", encoding="utf-8")


def card_fits(profile: RunProfile, vram_gb: float) -> bool:
    """Whether the card in the machine can run this profile.

    The clip model decides the card, and a profile that does not fit is a
    mistake the profile itself prevents. A card that is asked to run the
    H100 path on 48 GB fails inside the model load, with a CUDA error that
    names neither the model nor the card, and the run is over.
    """
    return vram_gb >= profile.min_vram_gb


def _load_stage_record(out: Path, stage: str) -> dict[str, Any] | None:
    path = _stage_record_path(out, stage)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def run(
    records_path: str | Path,
    out_dir: str | Path,
    limit: int = 10,
    steps: tuple[str, ...] = STEPS,
    profile_key: str = DEFAULT_PROFILE,
    gpu: str | None = None,
    region: str | None = None,
    platform: str | None = None,
    preset: str | None = None,
    billing: str | None = None,
    run_id: str = "",
    startup_s: float | None = None,
    resume: bool = False,
    cpu_offload: bool = False,
    events_path: str | Path | None = None,
    attempt: int = 1,
    shard: int = -1,
    budget_usd: float = 0.0,
    timeout_s: float = 0.0,
    price_per_hour: float = 1.35,
    min_acceptance_rate: float = 0.0,
    video_sample: str | None = None,
    verdicts_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run the pipeline and write the metrics.

    ``profile_key`` picks the run shape: which GPU is billed, which clip model
    runs and the video settings that go with it. The explicit arguments win
    over the profile, so a run on a different platform of the same kind is
    still possible.

    ``resume`` skips a stage whose outputs are already on disk and reads its
    timings back from the file the stage wrote. Without it a resubmitted job
    would redo the whole batch; with it, a job that hit the wall clock picks
    up where it stopped and the metrics still describe every asset.
    """
    if profile_key not in PROFILES:
        raise SystemExit(
            f"unknown profile {profile_key!r}; known profiles: {', '.join(PROFILES)}"
        )
    profile = PROFILES[profile_key]
    gpu = gpu or profile.gpu
    region = region or profile.region
    platform = platform or profile.platform
    preset = preset or profile.preset
    billing = billing or profile.billing

    records = load_records(records_path)[:limit]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    provenance = metrics_mod.new_provenance(
        source=metrics_mod.OWN_RUN,
        measured_by="Cavin Otieno",
        measured_at=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        license="MIT",
        url="",
        note=(
            f"Measured by the {profile_key} profile on {gpu}. The startup is "
            "filled in afterwards with 'mediagen annotate-startup'."
        ),
    )
    document = metrics_mod.new_metrics(
        mode="job",
        gpu=gpu,
        region=region,
        platform=platform,
        preset=preset,
        billing=billing,
        config={
            "profile": profile.key,
            "illustration_model": SANA.pinned_id,
            "clip_model": profile.clip_model.pinned_id,
            "image": {
                "width": IMAGE_SETTINGS.width,
                "height": IMAGE_SETTINGS.height,
                "num_inference_steps": IMAGE_SETTINGS.num_inference_steps,
                "guidance_scale": IMAGE_SETTINGS.guidance_scale,
            },
            "video": {
                "width": profile.video.width,
                "height": profile.video.height,
                "num_frames": profile.video.num_frames,
                "fps": profile.video.fps,
                "video_seconds": profile.video.video_seconds,
                "num_inference_steps": profile.video.num_inference_steps,
                "guidance_scale": profile.video.guidance_scale,
            },
            "records": str(records_path),
            "run_id": run_id,
            "shard": shard,
            "attempt": attempt,
        },
        provenance=provenance,
    )
    if startup_s is not None:
        document["startup_s"] = round(float(startup_s), 3)
    for step in steps:
        document["steps"][step] = metrics_mod.new_step()

    # A run that was split into several stages leaves a metrics file behind
    # after every one of them, so the earlier stages have to be carried
    # forward. Without this the last stage would write a metrics file that
    # describes only itself, and the analysis would have nothing to price.
    metrics_path = out / "metrics.json"
    previous: dict[str, Any] | None = None
    if resume and metrics_path.is_file():
        try:
            previous = json.loads(metrics_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            previous = None
    if previous is not None:
        for name, step in (previous.get("steps") or {}).items():
            document["steps"].setdefault(name, step)
        if document.get("startup_s") is None and previous.get("startup_s") is not None:
            document["startup_s"] = previous["startup_s"]
        if previous.get("started_at"):
            document["started_at"] = previous["started_at"]

    document["started_at"] = document.get("started_at") or _now()
    started = time.perf_counter()
    print(f"records: {len(records)} from {records_path}", flush=True)
    print(f"out: {out}", flush=True)
    print(f"profile: {profile.label}", flush=True)

    try:
        import torch

        document["env"] = {
            "driver": torch.version.cuda,
            "torch": torch.__version__,
            "gpu": gpu,
        }
        if torch.cuda.is_available():
            document["env"]["device"] = torch.cuda.get_device_name(0)
            total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            document["env"]["vram_gb"] = round(total_gb, 1)
            if not card_fits(profile, total_gb):
                raise SystemExit(
                    f"the {profile.clip_model.key} clip model of the {profile.key} "
                    f"profile needs {profile.min_vram_gb} GB of VRAM and this card "
                    f"has {total_gb:.1f} GB. Use the profile that matches the card, "
                    f"for example --profile l40s on an L40S."
                )
    except Exception as exc:  # pragma: no cover - torch is absent off-GPU
        document["env"] = {"error": repr(exc)}

    # The stages this invocation actually runs. A stage that is skipped because
    # its outputs are already on disk is not in this list.
    executed: list[str] = []

    # The progress log of the run.
    #
    # It is what makes a resumed run cheap: a record that is already in the
    # log is not made again, and the seconds it took are read back from the
    # log, so the metrics of the resumed run describe the whole run and not
    # only the part of it that was left.
    events = None
    if events_path is not None:
        from mediagen.factory.events import EventLog

        events = EventLog(events_path)
        print(f"events: {events_path} ({len(events.events)} already there)", flush=True)

    # The startup of the machine is paid once per job, so it is logged with
    # its own stage. The job that is submitted by hand cannot know it, and
    # the script that submits it measures it.
    if events is not None and startup_s is not None:
        _log_fixed(events, document, "startup", float(startup_s))

    # The limits of the run, and the clock they are measured against.
    guard = {
        "started": started,
        "budget_usd": budget_usd,
        "timeout_s": timeout_s,
        "price_per_hour": price_per_hour,
        "min_acceptance_rate": min_acceptance_rate,
        "verdicts_path": str(verdicts_path or (out / "verdicts.jsonl")),
    }

    # The records that are animated.
    #
    # A batch of two hundred records does not need two hundred clips: the
    # video is expensive and the course asks for a sample of it, picked with
    # a fixed seed. The sample is given by its record ids, and the stages
    # that make a video are given only the records of the sample.
    video_records = records
    if video_sample:
        wanted = {
            part.strip() for part in str(video_sample).split(",") if part.strip()
        }
        video_records = [record for record in records if record.id in wanted]
        print(
            f"video sample: {len(video_records)} of {len(records)} records are animated",
            flush=True,
        )

    try:
        for stage in steps:
            stage_records = records if stage == "illustration" else video_records
            if resume and _stage_is_complete(out, stage_records, stage):
                saved = _load_stage_record(out, stage)
                if saved is not None:
                    document["steps"][stage] = saved
                    # The assets of the stage are on disk, and the metrics
                    # file of the run has to say so: a job that finds the
                    # work done still reports the whole shard, or the
                    # run's own files describe less than the run made.
                    _record_skipped_assets(out, stage_records, stage, document)
                    print(f"{stage}: already on disk, skipping", flush=True)
                    continue
                print(
                    f"{stage}: the outputs are on disk but the timings are not, "
                    "so the stage runs again",
                    flush=True,
                )
            if stage in ("first_frame", "clip") and not video_records:
                # A shard whose records are not animated does not load the
                # clip model. The load is the most expensive second of the
                # run, and paying it for nothing is the waste lesson 3.3 is
                # about.
                print(f"{stage}: no record of this shard is animated, skipping", flush=True)
                continue
            executed.append(stage)
            breach = None
            if stage == "illustration":
                breach = _run_illustration_stage(records, out, document, events, guard)
            elif stage == "first_frame":
                breach = _run_first_frame_stage(
                    video_records, out, document, profile.video, events, guard
                )
            else:
                breach = _run_clip_stage(
                    video_records, out, document, profile, cpu_offload, events, guard
                )
            if breach:
                document["stop_reason"] = breach
                break
            _save_stage_record(out, stage, document["steps"][stage])
        document["status"] = "completed"
    except Exception as exc:
        document["status"] = "failed"
        document["error"] = repr(exc)
        raise
    finally:
        document["finished_at"] = _now()
        elapsed = round(time.perf_counter() - started, 3)
        if previous is not None:
            if not executed and previous.get("startup_s") is not None:
                # This invocation ran no stage at all: every output was already
                # on disk. The startup that belongs in the metrics file is the
                # one of the job that produced the measurements, not the one of
                # a job that only looked at the disk and left. A job that
                # starts later has a different startup, and writing that one
                # here would price the run with a number that no work paid.
                document["startup_s"] = previous["startup_s"]
            # The assets and the wall clock of the earlier stages are carried
            # forward, and an asset that was made again replaces the old
            # record of itself rather than being listed twice.
            assets = {asset.get("id"): asset for asset in document["assets"]}
            for asset in previous.get("assets") or []:
                assets.setdefault(asset.get("id"), asset)
            document["assets"] = list(assets.values())
            elapsed = round(float(previous.get("runtime_s") or 0.0) + elapsed, 3)
        document["runtime_s"] = elapsed
        metrics_mod.save_metrics(document, out / "metrics.json")

    print(f"done: {out} (metrics: {out / 'metrics.json'})", flush=True)
    return document


def _limit_breach(events: Any, guard: dict[str, Any]) -> str | None:
    """Why the run has to stop now, if it does.

    The limits are checked between records, because a record is the unit of
    work: a run that stops in the middle of one throws away the work it
    did. The cost is what the log says was spent, at the price of the GPU
    that spent it.

    The acceptance rate is the limit that needs something from outside the
    job. The judge cannot run on a compute node, because the compute nodes
    have no route out to the internet, so it runs on the login node and
    writes its verdicts next to the assets. The worker reads them between
    records, and stops when the share of accepted assets falls under the
    limit.
    """
    if events is None:
        return None
    from mediagen.factory.limits import Limits

    started = guard["started"]
    budget_usd = guard["budget_usd"]
    timeout_s = guard["timeout_s"]
    price_per_hour = guard["price_per_hour"]
    min_acceptance_rate = guard.get("min_acceptance_rate", 0.0)
    verdicts_path = guard.get("verdicts_path")

    spent = sum(event.seconds for event in events.events if event.ok)
    cost = spent / 3600 * price_per_hour
    elapsed = time.perf_counter() - started

    accepted = 0
    produced = 0
    if min_acceptance_rate > 0 and verdicts_path is not None:
        from mediagen.factory.quality import read_verdicts

        verdicts = read_verdicts(Path(verdicts_path).parent)
        produced = len(verdicts)
        accepted = sum(1 for verdict in verdicts.values() if verdict == "PASS")

    limits = Limits(
        budget_usd=budget_usd,
        timeout_s=timeout_s,
        min_acceptance_rate=min_acceptance_rate,
    )
    breach = limits.check(cost, elapsed, accepted, produced)
    if breach is None:
        return None
    from mediagen.factory.events import Event

    events.append(
        Event(
            record_id="",
            stage="limit",
            status="failed",
            error=breach.message,
        )
    )
    print(f"STOP: {breach.message}", flush=True)
    return breach.message


def _record_skipped_assets(
    out: Path,
    records: list[Origin],
    stage: str,
    document: dict[str, Any],
) -> None:
    """The assets of a stage that was skipped because they are on disk.

    The metrics file is the artefact that says what a run produced, and a
    replacement that skipped a stage must not write a file that describes
    less than the run made: the pictures are on disk, so the file has to
    name them.
    """
    if stage not in ASSET_STAGES:
        return
    for record in records:
        target = out / "cards" / record.id / STAGE_OUTPUTS[stage]
        document["assets"].append(_asset_entry(out, record, target))


def _asset_entry(out: Path, record: Origin, target: Path) -> dict[str, Any]:
    """What the metrics file says about one asset."""
    return {
        "id": record.id,
        "file": str(target.relative_to(out)),
        "bytes": target.stat().st_size,
        "sha256": _sha256(target),
    }


def _log_fixed(events: Any, document: dict[str, Any], stage: str, seconds: float) -> None:
    """Log the seconds a job spent before it made any asset.

    The startup of the machine and the loading of the weights are paid once
    per job and not once per record. A summary that only added up the record
    stages would leave the most expensive part of a small run out of the
    bill, and the cost of an asset would be too low by a third.
    """
    if events is None:
        return
    from mediagen.factory.events import Event

    events.append(
        Event(
            record_id="",
            stage=stage,
            seconds=seconds,
            run_id=str(document.get("config", {}).get("run_id") or ""),
            shard=int(document.get("config", {}).get("shard", -1)),
            attempt=int(document.get("config", {}).get("attempt", 1)),
        )
    )


def _already_done(events: Any, record: Origin, stage: str, target: Path) -> float | None:
    """The seconds this record took last time, if it is already done.

    A record is done when the log says it finished at this stage and the
    file is on disk. Both are needed: the log can survive a file that was
    removed, and a file can survive a run that was killed before it wrote
    the log.
    """
    if events is None:
        return None
    previous = events.done(record.id, stage)
    if previous is None or not target.is_file():
        return None
    return previous.seconds


def _run_illustration_stage(
    records: list[Origin],
    out: Path,
    document: dict[str, Any],
    events: Any = None,
    guard: dict[str, Any] | None = None,
) -> str | None:
    import torch

    step = document["steps"]["illustration"]
    load_started = time.perf_counter()
    pipe = load_sana_pipeline()
    step["load_s"] = round(time.perf_counter() - load_started, 3)
    print(f"illustration model loaded in {step['load_s']} s", flush=True)
    _log_fixed(events, document, "load_illustration", step["load_s"])

    for record in records:
        folder = out / "cards" / record.id
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / "illustration.png"
        seconds = _already_done(events, record, "illustration", target)
        if seconds is not None:
            step["latency_s"][record.id] = seconds
            document["assets"].append(_asset_entry(out, record, target))
            print(f"illustration {record.id} already done, skipping", flush=True)
            continue
        started = time.perf_counter()
        generator = torch.Generator(device="cuda").manual_seed(record.seed)
        image = pipe(
            prompt=record.image_prompt,
            width=IMAGE_SETTINGS.width,
            height=IMAGE_SETTINGS.height,
            num_inference_steps=IMAGE_SETTINGS.num_inference_steps,
            guidance_scale=IMAGE_SETTINGS.guidance_scale,
            generator=generator,
        ).images[0]
        _atomic_save(target, image.save)
        elapsed = time.perf_counter() - started
        _record_step(step, record.id, elapsed)
        document["assets"].append(_asset_entry(out, record, target))
        if events is not None:
            from mediagen.factory.events import Event

            events.append(
                Event(
                    record_id=record.id,
                    stage="illustration",
                    seconds=elapsed,
                    files=[str(target.relative_to(out))],
                    run_id=str(document.get("config", {}).get("run_id") or ""),
                    shard=int(document.get("config", {}).get("shard", -1)),
                    attempt=int(document.get("config", {}).get("attempt", 1)),
                )
            )
        print(f"illustration {record.id} {step['latency_s'][record.id]} s", flush=True)
        if guard is not None:
            breach = _limit_breach(events, guard)
            if breach:
                return breach

    del pipe
    torch.cuda.empty_cache()
    return None


def _run_first_frame_stage(
    records: list[Origin],
    out: Path,
    document: dict[str, Any],
    video: VideoSettings,
    events: Any = None,
    guard: dict[str, Any] | None = None,
) -> str | None:
    step = document["steps"]["first_frame"]
    for record in records:
        folder = out / "cards" / record.id
        source = folder / "illustration.png"
        if not source.is_file():
            raise FileNotFoundError(f"missing illustration for {record.id}")
        target = folder / "first_frame.png"
        seconds = _already_done(events, record, "first_frame", target)
        if seconds is not None:
            step["latency_s"][record.id] = seconds
            print(f"first frame {record.id} already done, skipping", flush=True)
            continue
        seconds = _atomic_save(
            target,
            lambda temporary: make_first_frame(
                source, temporary, video.width, video.height
            ),
        )
        _record_step(step, record.id, seconds)
        if events is not None:
            from mediagen.factory.events import Event

            events.append(
                Event(
                    record_id=record.id,
                    stage="first_frame",
                    seconds=seconds,
                    files=[str(target.relative_to(out))],
                    run_id=str(document.get("config", {}).get("run_id") or ""),
                    shard=int(document.get("config", {}).get("shard", -1)),
                    attempt=int(document.get("config", {}).get("attempt", 1)),
                )
            )
        if guard is not None:
            breach = _limit_breach(events, guard)
            if breach:
                return breach
    print(f"first frame: {step['median_s']} s median", flush=True)
    return None


def _run_clip_stage(
    records: list[Origin],
    out: Path,
    document: dict[str, Any],
    profile: RunProfile,
    cpu_offload: bool = False,
    events: Any = None,
    guard: dict[str, Any] | None = None,
) -> str | None:
    import torch
    from PIL import Image

    step = document["steps"]["clip"]
    video = profile.video
    load_started = time.perf_counter()
    pipe = load_wan_pipeline(profile, cpu_offload=cpu_offload)
    step["load_s"] = round(time.perf_counter() - load_started, 3)
    print(f"clip model loaded in {step['load_s']} s", flush=True)
    _log_fixed(events, document, "load_clip", step["load_s"])

    # The A14B model is a mixture of two experts and takes a second guidance
    # scale for the low noise one. The TI2V-5B model is a single expert and the
    # pipeline refuses the second scale when it has no boundary between two
    # experts, so the argument is only passed for the model that has it.
    two_experts = profile.clip_model.key == WAN_I2V.key

    for record in records:
        folder = out / "cards" / record.id
        first_frame = folder / "first_frame.png"
        if not first_frame.is_file():
            raise FileNotFoundError(f"missing first frame for {record.id}")
        target = folder / "clip.mp4"
        seconds = _already_done(events, record, "clip", target)
        if seconds is not None:
            step["latency_s"][record.id] = seconds
            document["assets"].append(_asset_entry(out, record, target))
            print(f"clip {record.id} already done, skipping", flush=True)
            continue
        started = time.perf_counter()
        # The pipeline takes a decoded image, not a path. Its video processor
        # inherits the VAE image processor, which accepts a PIL image, a numpy
        # array or a tensor, and raises on anything else.
        with Image.open(first_frame) as source:
            conditioning = source.convert("RGB")
        call = {
            "prompt": record.motion_prompt,
            "image": conditioning,
            "width": video.width,
            "height": video.height,
            "num_frames": video.num_frames,
            "num_inference_steps": video.num_inference_steps,
            "guidance_scale": video.guidance_scale,
            "generator": torch.Generator(device="cuda").manual_seed(record.seed),
        }
        if two_experts:
            call["guidance_scale_2"] = video.guidance_scale_2
        result = pipe(**call)
        frames = result.frames[0]
        staged = out / "cards" / record.id / "clip.staged.mp4"
        _export_video(frames, staged, video.fps)
        stage_copy(staged, target)
        staged.unlink(missing_ok=True)
        elapsed = time.perf_counter() - started
        _record_step(step, record.id, elapsed)
        document["assets"].append(_asset_entry(out, record, target))
        if events is not None:
            from mediagen.factory.events import Event

            events.append(
                Event(
                    record_id=record.id,
                    stage="clip",
                    seconds=elapsed,
                    files=[str(target.relative_to(out))],
                    run_id=str(document.get("config", {}).get("run_id") or ""),
                    shard=int(document.get("config", {}).get("shard", -1)),
                    attempt=int(document.get("config", {}).get("attempt", 1)),
                )
            )
        print(f"clip {record.id} {step['latency_s'][record.id]} s", flush=True)
        if guard is not None:
            breach = _limit_breach(events, guard)
            if breach:
                return breach

    del pipe
    torch.cuda.empty_cache()
    return None


def _export_video(frames, path: Path, fps: int) -> None:
    """Write the frames to an MP4 file."""
    import numpy as np
    from diffusers.utils import export_to_video

    export_to_video(frames, str(path), fps=fps)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mediagen-worker",
        description="Generate ten living origin cards in one GPU run.",
    )
    parser.add_argument("--records", required=True, help="path to the origins CSV")
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--n", type=int, default=10, help="how many records to process")
    parser.add_argument(
        "--step",
        default="all",
        help="comma separated subset of: illustration, first_frame, clip",
    )
    parser.add_argument(
        "--profile",
        default=DEFAULT_PROFILE,
        help=(
            "run shape: the GPU that is billed, the clip model that fits on it "
            "and the video settings that go with it. One of: "
            + ", ".join(sorted(PROFILES))
        ),
    )
    parser.add_argument("--gpu", default=None, help="overrides the profile GPU name")
    parser.add_argument("--region", default=None, help="overrides the profile region")
    parser.add_argument("--platform", default=None, help="overrides the profile platform")
    parser.add_argument("--preset", default=None, help="overrides the profile preset")
    parser.add_argument("--billing", default=None, help="overrides the profile billing")
    parser.add_argument("--run-id", default="")
    parser.add_argument(
        "--startup-s",
        type=float,
        default=None,
        help="seconds the machine took to start, when the runner cannot see it",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="skip a stage whose outputs are already on disk and read its timings back",
    )
    parser.add_argument(
        "--cpu-offload",
        action="store_true",
        help="keep the model on the CPU and move it to the GPU part by part",
    )
    parser.add_argument(
        "--events",
        default=None,
        help="the progress log of the run: one line per finished record",
    )
    parser.add_argument(
        "--attempt",
        type=int,
        default=1,
        help="which attempt of the run this is, for the resume proof",
    )
    parser.add_argument(
        "--shard",
        type=int,
        default=-1,
        help="which shard of the run this job is responsible for",
    )
    parser.add_argument(
        "--budget-usd",
        type=float,
        default=0.0,
        help="the run stops when it has spent this much",
    )
    parser.add_argument(
        "--timeout-s",
        type=float,
        default=0.0,
        help="the run stops when it has taken this long",
    )
    parser.add_argument(
        "--price-per-hour",
        type=float,
        default=1.35,
        help="the price of the GPU per hour, in USD, for the spending limit",
    )
    parser.add_argument(
        "--min-acceptance-rate",
        type=float,
        default=0.0,
        help="the run stops when the judge accepts less than this percent",
    )
    parser.add_argument(
        "--video-sample",
        default=None,
        help="the record ids that are animated, comma separated",
    )
    parser.add_argument(
        "--verdicts",
        default=None,
        help="the file the judge writes its verdicts to, when it runs elsewhere",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    steps = STEPS if args.step == "all" else tuple(
        part.strip() for part in args.step.split(",") if part.strip()
    )
    unknown = [step for step in steps if step not in STEPS]
    if unknown:
        raise SystemExit(f"unknown steps: {', '.join(unknown)}")
    run(
        records_path=args.records,
        out_dir=args.out,
        limit=args.n,
        steps=steps,
        profile_key=args.profile,
        gpu=args.gpu,
        region=args.region,
        platform=args.platform,
        preset=args.preset,
        billing=args.billing,
        run_id=args.run_id,
        startup_s=args.startup_s,
        resume=args.resume,
        cpu_offload=args.cpu_offload,
        events_path=args.events,
        attempt=args.attempt,
        shard=args.shard,
        budget_usd=args.budget_usd,
        timeout_s=args.timeout_s,
        price_per_hour=args.price_per_hour,
        min_acceptance_rate=args.min_acceptance_rate,
        video_sample=args.video_sample,
        verdicts_path=args.verdicts,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
