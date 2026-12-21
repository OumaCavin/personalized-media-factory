"""Tests for the worker: the stage timings, the resume and the merge.

The GPU stages cannot run in this environment, so what is tested here is the
part around them: that a finished stage keeps its timings, that a stage whose
outputs are already on disk is skipped, and that the stages of one run end up
in one metrics file rather than in three.

The first frame stage is used for that, because it is the one stage that needs
no GPU: it is a crop and a resize.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from mediagen import worker
from mediagen.records import load_records

REPO_ROOT = Path(__file__).resolve().parents[1]
RECORDS = REPO_ROOT / "data" / "origins.csv"


def _illustrations(out: Path, count: int = 3) -> None:
    """Put the illustrations on disk so the first frame stage has its input."""
    for record in load_records(RECORDS)[:count]:
        folder = out / "cards" / record.id
        folder.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (512, 512), (30, 90, 60)).save(folder / "illustration.png")


def test_a_stage_writes_its_timings_next_to_its_assets(tmp_path):
    _illustrations(tmp_path)
    document = worker.run(
        RECORDS, tmp_path, limit=3, steps=("first_frame",), profile_key="l40s"
    )
    assert document["steps"]["first_frame"]["median_s"] is not None
    assert len(document["steps"]["first_frame"]["latency_s"]) == 3
    assert (tmp_path / "steps" / "first_frame.json").is_file()
    assert (tmp_path / "metrics.json").is_file()


def test_a_finished_stage_is_skipped_and_keeps_its_timings(tmp_path):
    _illustrations(tmp_path)
    first = worker.run(
        RECORDS, tmp_path, limit=3, steps=("first_frame",), profile_key="l40s"
    )
    second = worker.run(
        RECORDS,
        tmp_path,
        limit=3,
        steps=("first_frame",),
        profile_key="l40s",
        resume=True,
    )
    assert second["steps"]["first_frame"]["median_s"] == (
        first["steps"]["first_frame"]["median_s"]
    )


def test_the_assets_of_a_skipped_stage_are_recorded(tmp_path):
    """A job that finds the work done still reports the whole shard.

    The metrics file is the artefact that says what a run produced, and
    a replacement that skipped a stage must not write a file that
    describes less than the run made. The pictures are on disk, so the
    file has to name them.
    """
    _illustrations(tmp_path, count=2)
    document = {"assets": []}
    records = list(load_records(RECORDS))[:2]
    worker._record_skipped_assets(tmp_path, records, "illustration", document)
    files = {asset["file"] for asset in document["assets"]}
    assert files == {
        "cards/o01/illustration.png",
        "cards/o02/illustration.png",
    }
    for asset in document["assets"]:
        assert asset["bytes"] > 0
        assert len(asset["sha256"]) == 64


def test_the_stages_of_one_run_end_up_in_one_metrics_file(tmp_path):
    """A run split into stages must not lose the earlier stages."""
    _illustrations(tmp_path, count=2)
    earlier = {
        "schema_version": 1,
        "mode": "job",
        "provenance": {
            "source": "own-run",
            "measured_by": "Cavin Otieno",
            "measured_at": "2026-11-29",
        },
        "gpu": "NVIDIA L40S",
        "region": "eu-north1",
        "platform": "gpu-l40s-a",
        "preset": "1gpu-8vcpu-32gb",
        "billing": "on-cluster",
        "started_at": "2026-11-29T10:00:00+00:00",
        "runtime_s": 12.5,
        "startup_s": 3.25,
        "steps": {
            "illustration": {
                "load_s": 8.0,
                "latency_s": {"a": 1.0, "b": 1.2},
                "median_s": 1.1,
                "total_s": 2.2,
            }
        },
        "config": {"profile": "l40s"},
        "assets": [{"id": "a", "file": "cards/a/illustration.png", "bytes": 1, "sha256": "x"}],
        "status": "running",
    }
    (tmp_path / "metrics.json").write_text(json.dumps(earlier, indent=2), encoding="utf-8")

    document = worker.run(
        RECORDS,
        tmp_path,
        limit=2,
        steps=("first_frame",),
        profile_key="l40s",
        resume=True,
    )
    assert "illustration" in document["steps"]
    assert document["steps"]["illustration"]["median_s"] == 1.1
    assert document["startup_s"] == 3.25
    assert [asset["id"] for asset in document["assets"]] == ["a"]
    # The wall clock of the earlier stage is carried forward, not replaced.
    assert document["runtime_s"] >= 12.5


def test_the_metrics_record_which_profile_ran(tmp_path):
    _illustrations(tmp_path, count=1)
    document = worker.run(
        RECORDS, tmp_path, limit=1, steps=("first_frame",), profile_key="l40s"
    )
    config = document["config"]
    assert config["profile"] == "l40s"
    assert config["clip_model"] == (
        "Wan-AI/Wan2.2-TI2V-5B-Diffusers@b8fff7315c768468a5333511427288870b2e9635"
    )
    assert config["video"]["num_frames"] == 121
    assert config["video"]["fps"] == 24
    assert document["gpu"] == "NVIDIA L40S"
    assert document["platform"] == "gpu-l40s-a"


def test_an_unknown_profile_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        worker.run(RECORDS, tmp_path, limit=1, steps=(), profile_key="v100")


def test_the_startup_can_be_supplied_from_outside(tmp_path):
    _illustrations(tmp_path, count=1)
    document = worker.run(
        RECORDS,
        tmp_path,
        limit=1,
        steps=("first_frame",),
        profile_key="l40s",
        startup_s=4.5,
    )
    assert document["startup_s"] == 4.5


def test_a_job_that_only_finds_the_work_done_keeps_the_startup_of_the_job_that_worked(
    tmp_path,
):
    """A job that skips every stage must not report its own startup.

    This is what happened on the cluster. Job 63500 did the work and its startup
    was 105 s. The later job 63564 found every stage on disk, wrote the metrics
    file again, and put its own startup of 93 s in it. The file then described
    a startup that no work had paid for, and the cost model read that number.
    The startup in the file has to be the one of the job that produced the
    measurements.
    """
    _illustrations(tmp_path, count=1)
    worker.run(
        RECORDS,
        tmp_path,
        limit=1,
        steps=("first_frame",),
        profile_key="l40s",
        startup_s=105.0,
    )
    on_disk = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert on_disk["startup_s"] == 105.0

    later = worker.run(
        RECORDS,
        tmp_path,
        limit=1,
        steps=("first_frame",),
        profile_key="l40s",
        startup_s=93.0,
        resume=True,
    )
    assert later["startup_s"] == 105.0
    on_disk = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert on_disk["startup_s"] == 105.0


def test_a_resumed_job_that_does_work_reports_its_own_startup(tmp_path):
    """The rule is about the work, not about the job being later.

    A job that picks the run up and does a stage is the job that paid the
    startup for that stage, so its own startup is the one that belongs in the
    file.
    """
    _illustrations(tmp_path, count=1)
    worker.run(
        RECORDS,
        tmp_path,
        limit=1,
        steps=("first_frame",),
        profile_key="l40s",
        startup_s=105.0,
    )
    for path in (tmp_path / "cards").glob("*/first_frame.png"):
        path.unlink()

    later = worker.run(
        RECORDS,
        tmp_path,
        limit=1,
        steps=("first_frame",),
        profile_key="l40s",
        startup_s=93.0,
        resume=True,
    )
    assert later["startup_s"] == 93.0
    on_disk = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert on_disk["startup_s"] == 93.0


def _padded_illustration(path: Path, bars: int = 64) -> None:
    """A square with black bars down both sides and a picture in the middle."""
    image = Image.new("RGB", (512, 512), (0, 0, 0))
    for x in range(bars, 512 - bars):
        for y in range(512):
            image.putpixel((x, y), (30, 90 + (y % 60), 60))
    image.save(path)


def test_black_padding_is_cut_off_before_the_crop(tmp_path):
    """The Nyeri card of the run came out with two black bars down its sides.

    Sana drew it as a portrait composition inside the square canvas and padded
    the sides, and cropping the square to the landscape shape of the clip kept
    the padding.
    """
    source = tmp_path / "illustration.png"
    target = tmp_path / "first_frame.png"
    _padded_illustration(source)
    worker.make_first_frame(source, target, 832, 480)
    with Image.open(target) as frame:
        grey = frame.convert("L")
        assert grey.getextrema()[1] > 40, "the frame is entirely black"
        columns = grey.point(lambda value: 255 if value > 40 else 0).getbbox()
        assert columns[0] == 0, "the frame still has a black bar on the left"
        assert columns[2] == 832, "the frame still has a black bar on the right"


def test_a_full_bleed_illustration_is_not_cut(tmp_path):
    """A picture that fills the canvas is a picture, not a padded one."""
    source = tmp_path / "illustration.png"
    target = tmp_path / "first_frame.png"
    image = Image.new("RGB", (512, 512), (30, 90, 60))
    for x in range(512):
        for y in range(512):
            image.putpixel((x, y), (30 + (x % 200), 90, 60))
    image.save(source)
    worker.make_first_frame(source, target, 832, 480)
    with Image.open(target) as frame:
        grey = frame.convert("L")
        box = grey.point(lambda value: 255 if value > 40 else 0).getbbox()
        assert box[0] == 0 and box[2] == 832


def test_a_dark_sky_is_not_mistaken_for_padding(tmp_path):
    """A night sky at the top is part of the picture and must survive.

    Only a border that is dark all the way along it is padding. A picture
    whose top is a dark sky has bright pixels in the strip above its content,
    and nothing is cut off it.
    """
    source = tmp_path / "illustration.png"
    target = tmp_path / "first_frame.png"
    image = Image.new("RGB", (512, 512), (4, 6, 12))
    for x in range(512):
        for y in range(200, 512):
            image.putpixel((x, y), (30, 90, 60))
    image.save(source)
    worker.make_first_frame(source, target, 832, 480)
    with Image.open(target) as frame:
        grey = frame.convert("L")
        box = grey.point(lambda value: 255 if value > 40 else 0).getbbox()
        assert box[1] > 0, "the dark sky was cut off"
