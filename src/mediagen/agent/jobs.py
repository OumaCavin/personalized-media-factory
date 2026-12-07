"""The GPU jobs of the agent: keyframe options in one start, and one clip.

Two kinds of job, both of them one GPU start and one bill:

    images   load Sana once and make one image per prompt;
    video    load Wan2.2-TI2V-5B once and animate one keyframe.

The request is a small JSON file, the way the course's job_gen.py takes one:

    {"kind": "images", "prompts": [...], "width": 832, "height": 480, "out": "/path"}
    {"kind": "video", "prompt": "...", "keyframe": "/path/image-0.png", "out": "/path"}

Both write metrics.json in the output directory, with the time the model
took to load, the time of each generation and the total time the GPU was
held. The total is the number the cost of a job is computed from: a job
bills from the moment it starts until the moment it ends, and on the
course's platform most of that is the start and the load.

The jobs run inside a Slurm job on the cluster. The GPU heavy imports are
inside the functions, so this module can be imported on a laptop without a
GPU, and the tests can run without one too.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

#: The name of the file that records what a job did.
METRICS_FILE = "metrics.json"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _log(message: str) -> None:
    print(f"{_now()} {message}", flush=True)


def load_sana(out: Path, width: int, height: int, steps: int, seed: int):
    """Load the image model onto the GPU and return the pipeline."""
    from mediagen.worker import load_sana_pipeline

    started = time.perf_counter()
    pipe = load_sana_pipeline()
    load_s = time.perf_counter() - started
    _log(f"image model loaded in {load_s:.1f} s")
    return pipe, load_s


def make_images(request: dict[str, Any]) -> dict[str, Any]:
    """One image per prompt, with the model loaded once for all of them."""
    import torch

    prompts = list(request.get("prompts") or [])
    if not prompts:
        raise ValueError("the request has no prompts")
    out = Path(str(request["out"]))
    out.mkdir(parents=True, exist_ok=True)
    width = int(request.get("width") or 832)
    height = int(request.get("height") or 480)
    steps = int(request.get("steps") or 20)
    seed = int(request.get("seed") or 7)

    started_at = _now()
    started = time.perf_counter()
    pipe, load_s = load_sana(out, width, height, steps, seed)

    latency: list[float] = []
    files: list[str] = []
    for index, prompt in enumerate(prompts):
        one = time.perf_counter()
        generator = torch.Generator(device="cuda").manual_seed(seed + index)
        image = pipe(
            prompt=prompt,
            width=width,
            height=height,
            num_inference_steps=steps,
            guidance_scale=4.5,
            generator=generator,
        ).images[0]
        name = f"image-{index}.png"
        image.save(out / name)
        latency.append(time.perf_counter() - one)
        files.append(name)
        _log(f"{name} in {latency[-1]:.1f} s")

    total_s = time.perf_counter() - started
    metrics = {
        "kind": "images",
        "started_at": started_at,
        "finished_at": _now(),
        "load_s": round(load_s, 3),
        "latency_s": [round(value, 3) for value in latency],
        "total_s": round(total_s, 3),
        "files": files,
    }
    (out / METRICS_FILE).write_text(json.dumps(metrics, indent=2) + chr(10), encoding="utf-8")
    _log(f"done: {out}")
    return metrics


def make_video(request: dict[str, Any]) -> dict[str, Any]:
    """One clip from one keyframe, with the clip model loaded once."""
    from mediagen.worker import load_wan_pipeline
    from mediagen.specs import PROFILES

    keyframe = Path(str(request["keyframe"]))
    if not keyframe.is_file():
        raise FileNotFoundError(f"the keyframe is missing: {keyframe}")
    out = Path(str(request["out"]))
    out.mkdir(parents=True, exist_ok=True)
    prompt = str(request.get("prompt") or "a slow camera drift")
    profile_key = str(request.get("profile") or "l40s")
    profile = PROFILES[profile_key]
    video = profile.video

    started_at = _now()
    started = time.perf_counter()
    load_started = time.perf_counter()
    pipe = load_wan_pipeline(profile)
    load_s = time.perf_counter() - load_started
    _log(f"clip model loaded in {load_s:.1f} s")

    from PIL import Image

    generator = torch_generator(video)
    gen_started = time.perf_counter()
    with Image.open(keyframe) as source:
        conditioning = source.convert("RGB")
    result = pipe(
        prompt=prompt,
        image=conditioning,
        width=video.width,
        height=video.height,
        num_frames=video.num_frames,
        num_inference_steps=video.num_inference_steps,
        guidance_scale=video.guidance_scale,
        generator=generator,
    )
    frames = result.frames[0]
    name = "clip.mp4"
    export_video(frames, out / name, video.fps)
    latency = time.perf_counter() - gen_started
    total_s = time.perf_counter() - started

    metrics = {
        "kind": "video",
        "started_at": started_at,
        "finished_at": _now(),
        "load_s": round(load_s, 3),
        "latency_s": [round(latency, 3)],
        "total_s": round(total_s, 3),
        "files": [name],
    }
    (out / METRICS_FILE).write_text(json.dumps(metrics, indent=2) + chr(10), encoding="utf-8")
    _log(f"done: {out}")
    return metrics


def torch_generator(video: Any):
    """A generator with a fixed seed, so a clip can be made again."""
    import torch

    return torch.Generator(device="cuda").manual_seed(7)


def export_video(frames: Any, path: Path, fps: int) -> None:
    """Write the frames to an MP4 file."""
    from diffusers.utils import export_to_video

    export_to_video(frames, str(path), fps=fps)


def run_request(request: dict[str, Any]) -> dict[str, Any]:
    """Run the job the request asks for."""
    kind = str(request.get("kind") or "images")
    if kind == "images":
        return make_images(request)
    if kind == "video":
        return make_video(request)
    raise ValueError(f"unknown kind: {kind}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mediagen-agent-job",
        description="Make keyframe options or one clip, in one GPU start.",
    )
    parser.add_argument("--request", required=True, help="path to the request JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    request = json.loads(Path(args.request).read_text(encoding="utf-8"))
    run_request(request)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
