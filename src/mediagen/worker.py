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
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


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
    except Exception as exc:  # pragma: no cover - torch is absent off-GPU
        document["env"] = {"error": repr(exc)}

    # The stages this invocation actually runs. A stage that is skipped because
    # its outputs are already on disk is not in this list.
    executed: list[str] = []

    try:
        for stage in steps:
            if resume and _stage_is_complete(out, records, stage):
                saved = _load_stage_record(out, stage)
                if saved is not None:
                    document["steps"][stage] = saved
                    print(f"{stage}: already on disk, skipping", flush=True)
                    continue
                print(
                    f"{stage}: the outputs are on disk but the timings are not, "
                    "so the stage runs again",
                    flush=True,
                )
            executed.append(stage)
            if stage == "illustration":
                _run_illustration_stage(records, out, document)
            elif stage == "first_frame":
                _run_first_frame_stage(records, out, document, profile.video)
            else:
                _run_clip_stage(records, out, document, profile, cpu_offload)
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


def _run_illustration_stage(
    records: list[Origin], out: Path, document: dict[str, Any]
) -> None:
    import torch

    step = document["steps"]["illustration"]
    load_started = time.perf_counter()
    pipe = load_sana_pipeline()
    step["load_s"] = round(time.perf_counter() - load_started, 3)
    print(f"illustration model loaded in {step['load_s']} s", flush=True)

    for record in records:
        folder = out / "cards" / record.id
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / "illustration.png"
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
        image.save(target)
        _record_step(step, record.id, time.perf_counter() - started)
        document["assets"].append(
            {
                "id": record.id,
                "file": str(target.relative_to(out)),
                "bytes": target.stat().st_size,
                "sha256": _sha256(target),
            }
        )
        print(f"illustration {record.id} {step['latency_s'][record.id]} s", flush=True)

    del pipe
    torch.cuda.empty_cache()


def _run_first_frame_stage(
    records: list[Origin], out: Path, document: dict[str, Any], video: VideoSettings
) -> None:
    step = document["steps"]["first_frame"]
    for record in records:
        folder = out / "cards" / record.id
        source = folder / "illustration.png"
        if not source.is_file():
            raise FileNotFoundError(f"missing illustration for {record.id}")
        target = folder / "first_frame.png"
        seconds = make_first_frame(source, target, video.width, video.height)
        _record_step(step, record.id, seconds)
    print(f"first frame: {step['median_s']} s median", flush=True)


def _run_clip_stage(
    records: list[Origin],
    out: Path,
    document: dict[str, Any],
    profile: RunProfile,
    cpu_offload: bool = False,
) -> None:
    import torch
    from PIL import Image

    step = document["steps"]["clip"]
    video = profile.video
    load_started = time.perf_counter()
    pipe = load_wan_pipeline(profile, cpu_offload=cpu_offload)
    step["load_s"] = round(time.perf_counter() - load_started, 3)
    print(f"clip model loaded in {step['load_s']} s", flush=True)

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
        _record_step(step, record.id, time.perf_counter() - started)
        document["assets"].append(
            {
                "id": record.id,
                "file": str(target.relative_to(out)),
                "bytes": target.stat().st_size,
                "sha256": _sha256(target),
            }
        )
        print(f"clip {record.id} {step['latency_s'][record.id]} s", flush=True)

    del pipe
    torch.cuda.empty_cache()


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
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
