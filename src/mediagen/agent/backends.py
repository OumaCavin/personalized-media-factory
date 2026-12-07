"""The GPU behind the agent's tools.

A backend is whatever can make an image and hold a GPU while the agent asks
for one. Three of them:

- ReplayBackend: no GPU at all. It returns the recorded images of Module 2,
  which is what the judge and the review loop are measured on.
- NebiusBackend: the course's path. An Endpoint that the agent starts and
  stops, and a Job that makes several images in one GPU start.
- ClusterBackend: a Slurm batch job on a shared cluster, the way this
  project ran Module 1.

They all answer the same four questions, so the agent does not know which one
it is talking to: how do I get a GPU, how do I make an image, how do I make
several images in one job, and how do I let the GPU go again.
"""

from __future__ import annotations

from typing import Protocol

from mediagen.agent.card import CLIP, KEYFRAME_BATCHES


class GpuBackend(Protocol):
    """What the agent's tools need from a GPU."""

    name: str

    def start_endpoint(self, model: str) -> str:
        """Get a GPU for this model and hold it until it is stopped."""

    def stop_endpoint(self, model: str) -> str:
        """Let the GPU go. The model can be started again afterwards."""

    def generate_image(self, prompt: str) -> str:
        """Make one image and return the path it was written to."""

    def generate_keyframe_options(self, prompts: list[str]) -> tuple[list[str], float]:
        """Make one image per prompt in one GPU start.

        Returns the paths and the seconds the GPU was held for, which is what
        the cost of one image is computed from.
        """

    def generate_video(self, prompt: str, keyframe: str) -> tuple[str, float]:
        """Make a clip from a keyframe. Returns the path and the seconds it took."""

    def cleanup(self) -> None:
        """Leave nothing running and nothing billed."""


class ReplayBackend:
    """The recorded images, with no GPU.

    The judge and the review loop are measured on prepared images, so the
    whole loop can run without a GPU and without a bucket. The second batch
    is not better because of the judge's fix: it is the next recording.
    """

    name = "replay"

    def __init__(self, batches: list[list[str]] | None = None, clip: str = CLIP) -> None:
        self.batches = batches if batches is not None else list(KEYFRAME_BATCHES)
        self.clip = clip
        self.made = 0
        self.job_seconds = 0.0

    def start_endpoint(self, model: str) -> str:
        return f"The {model} endpoint is ready"

    def stop_endpoint(self, model: str) -> str:
        return f"The {model} endpoint is stopped"

    def generate_image(self, prompt: str) -> str:
        return self.batches[0][0]

    def generate_keyframe_options(self, prompts: list[str]) -> tuple[list[str], float]:
        batch = self.batches[self.made % len(self.batches)]
        self.made += 1
        return list(batch), self.job_seconds

    def generate_video(self, prompt: str, keyframe: str) -> tuple[str, float]:
        return self.clip, 0.0

    def cleanup(self) -> None:
        return None
