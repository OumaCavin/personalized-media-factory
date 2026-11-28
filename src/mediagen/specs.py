"""Pinned specifications: models, GPU platforms and generation settings.

Everything that changes the bytes on disk or the seconds on the clock is pinned
here on purpose. A generative media run is only reproducible when the model
revision, the resolution, the step count and the seed are all fixed, so leaving
one of them to float silently is how two runs of the same prompt end up with
different prices.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    """One model, pinned to a specific revision."""

    key: str
    repo_id: str
    revision: str
    modality: str
    license_name: str
    license_url: str
    note: str = ""

    @property
    def pinned_id(self) -> str:
        """The identifier to pass to ``from_pretrained`` so the revision is fixed."""
        return f"{self.repo_id}@{self.revision}"


SANA = ModelSpec(
    key="sana",
    repo_id="Efficient-Large-Model/Sana_1600M_1024px_diffusers",
    revision="ac0da2ff55fbe434795be0dce883042e4d49e2fc",
    modality="text-to-image",
    license_name="Apache-2.0 (the Gemma-2-2B text encoder is under the Gemma terms)",
    license_url=(
        "https://huggingface.co/Efficient-Large-Model/"
        "Sana_1600M_1024px_diffusers/blob/main/LICENSE"
    ),
    note=(
        "1648M parameters, native 1024px. Measured peak GPU memory 10.9 GB on an "
        "H100, so it also fits an L40S."
    ),
)

WAN_I2V = ModelSpec(
    key="wan2.2-i2v-a14b",
    repo_id="Wan-AI/Wan2.2-I2V-A14B-Diffusers",
    revision="596658fd9ca6b7b71d5057529bbf319ecbc61d74",
    modality="image-to-video",
    license_name="Apache-2.0",
    license_url="https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B-Diffusers/blob/main/LICENSE",
    note=(
        "27B parameters in total, two experts of about 14B with 14B active per "
        "step. The model card asks for at least 80 GB of VRAM, so it needs an "
        "H100 or H200 and never fits an L40S."
    ),
)

WAN_TI2V_5B = ModelSpec(
    key="wan2.2-ti2v-5b",
    repo_id="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
    revision="b8fff7315c768468a5333511427288870b2e9635",
    modality="image-to-video",
    license_name="Apache-2.0",
    license_url="https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers/blob/main/LICENSE",
    note=(
        "5B dense parameters with the Wan2.2-VAE, and it takes a text prompt "
        "and a first frame in one pipeline. The course measured it on an L40S: "
        "peak 27.89 GB and 157.49 s for an 832x480, 121 frame clip at 50 steps. "
        "That fits the 48 GB of an L40S, which the 27B A14B model does not."
    ),
)

MODELS = {model.key: model for model in (SANA, WAN_I2V, WAN_TI2V_5B)}


@dataclass(frozen=True)
class ImageSettings:
    """Settings for the illustration stage."""

    width: int = 512
    height: int = 512
    num_inference_steps: int = 20
    guidance_scale: float = 4.5
    negative_prompt: str = ""


@dataclass(frozen=True)
class VideoSettings:
    """Settings for the animation stage.

    ``num_frames`` and ``fps`` are the two numbers that decide what a per call
    API charges, because these APIs bill video seconds and count 16 frames as
    one second.
    """

    width: int = 832
    height: int = 480
    num_frames: int = 81
    fps: int = 16
    num_inference_steps: int = 20
    guidance_scale: float = 1.0
    guidance_scale_2: float = 1.0

    @property
    def video_seconds(self) -> float:
        """Length of the clip in the unit a per call API bills."""
        return self.num_frames / self.fps


IMAGE_SETTINGS = ImageSettings()
VIDEO_SETTINGS = VideoSettings()

#: The video settings for the 48 GB path.
#:
#: The TI2V-5B model is a single expert, so it has one guidance scale and no
#: boundary between two of them. It runs at 24 fps, which is its native rate,
#: so a 121 frame clip is 5.04 s rather than the 5.06 s of the 81 frame clip
#: at 16 fps. The 50 steps are the ones the course measured on the L40S, and
#: the resolution is the same one, so the numbers below are the ones the
#: course published for this model.
VIDEO_SETTINGS_L40S = VideoSettings(
    width=832,
    height=480,
    num_frames=121,
    fps=24,
    num_inference_steps=50,
    guidance_scale=5.0,
    guidance_scale_2=1.0,
)


@dataclass(frozen=True)
class GpuPlatform:
    """A Nebius Serverless AI platform, preset and region."""

    platform: str
    preset: str
    region: str
    gpu: str
    vram_gb: int


H100 = GpuPlatform(
    platform="gpu-h100-sxm",
    preset="1gpu-16vcpu-200gb",
    region="eu-north1",
    gpu="NVIDIA H100 80GB HBM3",
    vram_gb=80,
)

L40S = GpuPlatform(
    platform="gpu-l40s-a",
    preset="1gpu-8vcpu-32gb",
    region="eu-north1",
    gpu="NVIDIA L40S",
    vram_gb=48,
)

GPU_PLATFORMS = {gpu.platform: gpu for gpu in (H100, L40S)}


@dataclass(frozen=True)
class RunProfile:
    """One run shape: a GPU, the clip model that fits on it, and its settings.

    The clip model decides the GPU, not the other way round, so a profile ties
    the three together rather than letting them be chosen separately and
    disagree. A profile that does not fit is a mistake the profile itself
    prevents, because the model in it is the one that was measured on that GPU.

    ``platform`` is the Nebius platform whose price is used to cost the run.
    For the L40S profile that platform is also the comparable GPU in Nebius
    AI Cloud, which is how the course asks for a run on someone else's GPU to
    be costed.
    """

    key: str
    gpu: str
    platform: str
    preset: str
    region: str
    clip_model: ModelSpec
    video: VideoSettings
    min_vram_gb: int
    billing: str = "preemptible"

    @property
    def label(self) -> str:
        """A short human name for the profile."""
        return f"{self.clip_model.key} on {self.gpu}"


H100_PROFILE = RunProfile(
    key="h100",
    gpu=H100.gpu,
    platform=H100.platform,
    preset=H100.preset,
    region=H100.region,
    clip_model=WAN_I2V,
    video=VIDEO_SETTINGS,
    min_vram_gb=80,
)

L40S_PROFILE = RunProfile(
    key="l40s",
    gpu=L40S.gpu,
    platform=L40S.platform,
    preset=L40S.preset,
    region=L40S.region,
    clip_model=WAN_TI2V_5B,
    video=VIDEO_SETTINGS_L40S,
    min_vram_gb=40,
    billing="on-cluster",
)

PROFILES = {profile.key: profile for profile in (H100_PROFILE, L40S_PROFILE)}

#: The profile used when nothing is asked for. The H100 path is the one the
#: course measured, so it is the one the published numbers describe.
DEFAULT_PROFILE = "h100"

#: The modality of the asset this pipeline produces. The illustration stage is
#: an intermediate image: it is the first frame that the clip animates, and the
#: clip is what gets delivered.
ASSET_MODALITY = "Video (image to video)"

#: The modality of the intermediate frame.
INTERMEDIATE_MODALITY = "Image (text to image)"

#: Disk size for the worker container. The Wan weights alone are about 126 GB,
#: and a larger disk writes faster, so the download finishes sooner.
CONTAINER_DISK_SIZE = "500Gi"

#: Hard stop for the Job. Ten origins take about 35 minutes on one H100.
JOB_TIMEOUT = "2h"
