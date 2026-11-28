"""Tests for the pinned specifications.

The specs are what makes two runs of the same prompt comparable: the model
revision, the resolution, the step count and the seed all live there. A
specification that drifts is a run that cannot be reproduced, so the pinned
values are checked here rather than trusted.
"""

from __future__ import annotations

import pytest

from mediagen import specs


def test_the_two_clip_models_are_pinned_to_a_revision():
    for model in (specs.WAN_I2V, specs.WAN_TI2V_5B):
        assert len(model.revision) == 40
        assert all(c in "0123456789abcdef" for c in model.revision)
        assert model.pinned_id == f"{model.repo_id}@{model.revision}"


def test_the_48_gb_clip_model_is_the_one_that_fits():
    """The A14B model asks for 80 GB, so it can never run on a 48 GB card."""
    assert "80 GB" in specs.WAN_I2V.note
    assert "27.89 GB" in specs.WAN_TI2V_5B.note
    assert specs.L40S.vram_gb == 48
    assert specs.H100.vram_gb == 80
    # The profile puts the model that fits on the GPU that fits the model.
    assert specs.L40S_PROFILE.clip_model is specs.WAN_TI2V_5B
    assert specs.L40S_PROFILE.min_vram_gb < specs.L40S.vram_gb
    assert specs.H100_PROFILE.clip_model is specs.WAN_I2V


def test_every_model_is_licensed_and_reachable():
    for model in specs.MODELS.values():
        assert model.license_name
        assert model.license_url.startswith("https://huggingface.co/")
        assert model.modality


def test_the_48_gb_video_settings_are_the_measured_ones():
    """832x480, 121 frames at 24 fps, 50 steps, as the course measured on an L40S."""
    video = specs.VIDEO_SETTINGS_L40S
    assert (video.width, video.height) == (832, 480)
    assert video.num_frames == 121
    assert video.fps == 24
    assert video.num_inference_steps == 50
    # 121 frames at 24 fps is a five second clip.
    assert video.video_seconds == pytest.approx(5.0416667, abs=1e-6)


def test_the_h100_video_settings_are_unchanged():
    """The published reference numbers depend on these values."""
    video = specs.VIDEO_SETTINGS
    assert (video.width, video.height) == (832, 480)
    assert video.num_frames == 81
    assert video.fps == 16
    assert video.num_inference_steps == 20
    assert video.video_seconds == pytest.approx(5.0625)


def test_the_illustration_fits_an_l40s():
    """Sana peaked at 10.91 GB on an L40S, so it fits either card."""
    assert "10.9 GB" in specs.SANA.note
    assert specs.IMAGE_SETTINGS.num_inference_steps == 20


def test_every_profile_names_a_priceable_platform():
    for profile in specs.PROFILES.values():
        assert profile.platform in specs.GPU_PLATFORMS
        assert profile.preset
        assert profile.region
        assert profile.billing


def test_the_default_profile_is_the_one_the_course_measured():
    assert specs.DEFAULT_PROFILE == "h100"
    assert specs.PROFILES[specs.DEFAULT_PROFILE].clip_model is specs.WAN_I2V
