"""The plan of a run: which records, in how many shards, and what it costs.

The course's lesson 3.1 splits a batch across parallel Jobs, and lesson 3.3
asks for the run to be predicted before it is launched. Both need the same
thing: a plan that says which record goes to which job, before anything
runs.

The plan is a file, not a guess. It holds the records, the shards, the
video sample and the measurements the prediction uses, and every number in
the summary is derived from it and from what the run actually did.

The measurements come from a run this project already made. The plan reads
them out of the metrics file of that run, so the prediction is made with the
startup and the model loads that were really measured, and not with
constants that were typed in.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

#: The seed that picks the video sample, the one the course uses.
VIDEO_SAMPLE_SEED = 42

#: The preemptible rate of the L40S, from the price snapshot of 2026-11-23.
#:
#: A cluster does not bill, so the cost of a run here is what the same
#: billable time would cost on the serverless platform, at the published
#: rate of the same card. The preemptible rate is the one a spot run pays
#: and the on demand rate is the one it would have paid without the
#: discount; the difference between them is what the preemptible price
#: saved.
SPOT_PRICE_PER_HOUR = 0.65
ON_DEMAND_PRICE_PER_HOUR = 1.35


@dataclass
class Shard:
    """One job's share of the records."""

    index: int
    records: list[str] = field(default_factory=list)
    csv: str = ""


@dataclass
class Measurements:
    """What a run of this pipeline costs in seconds, as it was measured.

    The startup is the time the machine took to be ready, the loads are the
    times the two models took to come up, and the medians are the times a
    single record took at each stage.
    """

    startup_s: float = 0.0
    illustration_load_s: float = 0.0
    clip_load_s: float = 0.0
    illustration_median_s: float = 0.0
    first_frame_median_s: float = 0.0
    clip_median_s: float = 0.0
    source: str = ""

    @property
    def fixed_s(self) -> float:
        """The seconds a job pays before it makes its first record."""
        return self.startup_s + self.illustration_load_s + self.clip_load_s

    def to_dict(self) -> dict[str, Any]:
        """The measurements, as a document."""
        return asdict(self)


def repository_path(path: str | Path) -> str:
    """The path of a file, as the repository writes it.

    An absolute path names the machine that wrote the file, and the
    plan and the summary of a run are committed to a repository that is
    read on other machines. A file of the repository is therefore named
    by its path inside the repository, and a file of anywhere else by
    the path it was given with.
    """
    repository = Path(__file__).resolve().parents[3]
    try:
        return str(Path(path).resolve().relative_to(repository))
    except ValueError:
        return str(path)

def measurements_from_metrics(path: str | Path) -> Measurements:
    """Read the measurements of a run out of its metrics file.

    The metrics file of a run this project made holds the startup of the
    machine, the load of every model and the time of every record. Those
    are the numbers the prediction of the next run is made of.
    """
    from mediagen import metrics as metrics_mod

    document, _ = metrics_mod.load_metrics(path)
    steps = document.get("steps") or {}

    def median(step_name: str) -> float:
        step = steps.get(step_name) or {}
        recorded = step.get("median_s")
        if recorded is not None:
            return float(recorded)
        values = step.get("latency_s") or {}
        if not values:
            return 0.0
        ordered = sorted(float(value) for value in values.values())
        middle = len(ordered) // 2
        if len(ordered) % 2:
            return ordered[middle]
        return (ordered[middle - 1] + ordered[middle]) / 2

    def load(step_name: str) -> float:
        step = steps.get(step_name) or {}
        value = step.get("load_s")
        return float(value) if value is not None else 0.0

    return Measurements(
        startup_s=float(document.get("startup_s") or 0.0),
        illustration_load_s=load("illustration"),
        clip_load_s=load("clip"),
        illustration_median_s=median("illustration"),
        first_frame_median_s=median("first_frame"),
        clip_median_s=median("clip"),
        source=repository_path(path),
    )


@dataclass
class Plan:
    """What the run is going to do."""

    run_id: str
    records_path: str
    record_ids: list[str] = field(default_factory=list)
    shards: list[Shard] = field(default_factory=list)
    video_sample: list[str] = field(default_factory=list)
    price_per_hour: float = SPOT_PRICE_PER_HOUR
    on_demand_price_per_hour: float = ON_DEMAND_PRICE_PER_HOUR
    measurements: Measurements = field(default_factory=Measurements)
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    @property
    def startup_s(self) -> float:
        """The startup of the machine, as it was measured."""
        return self.measurements.startup_s

    @property
    def load_s(self) -> float:
        """The two model loads together, as they were measured."""
        return self.measurements.illustration_load_s + self.measurements.clip_load_s

    @property
    def per_asset_s(self) -> float:
        """The seconds one record takes, with its clip."""
        return (
            self.measurements.illustration_median_s
            + self.measurements.first_frame_median_s
            + self.measurements.clip_median_s
        )

    def shard(self, index: int) -> Shard:
        """One shard, by its index."""
        for shard in self.shards:
            if shard.index == index:
                return shard
        raise KeyError(f"no shard {index} in this plan")

    def to_dict(self) -> dict[str, Any]:
        """The plan, as a document."""
        document = asdict(self)
        document["startup_s"] = self.startup_s
        document["load_s"] = self.load_s
        document["per_asset_s"] = self.per_asset_s
        return document

    def save(self, path: str | Path) -> Path:
        """Write the plan to its file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2) + chr(10), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "Plan":
        """Read a plan back."""
        document = json.loads(Path(path).read_text(encoding="utf-8"))
        shards = [
            Shard(
                index=int(shard.get("index", index)),
                records=list(shard.get("records") or []),
                csv=str(shard.get("csv") or ""),
            )
            for index, shard in enumerate(document.get("shards") or [])
        ]
        measurements = document.get("measurements") or {}
        return cls(
            run_id=str(document.get("run_id") or ""),
            records_path=str(document.get("records_path") or ""),
            record_ids=list(document.get("record_ids") or []),
            shards=shards,
            video_sample=list(document.get("video_sample") or []),
            price_per_hour=float(document.get("price_per_hour", SPOT_PRICE_PER_HOUR)),
            on_demand_price_per_hour=float(
                document.get("on_demand_price_per_hour", ON_DEMAND_PRICE_PER_HOUR)
            ),
            measurements=Measurements(
                startup_s=float(measurements.get("startup_s", 0.0)),
                illustration_load_s=float(measurements.get("illustration_load_s", 0.0)),
                clip_load_s=float(measurements.get("clip_load_s", 0.0)),
                illustration_median_s=float(measurements.get("illustration_median_s", 0.0)),
                first_frame_median_s=float(measurements.get("first_frame_median_s", 0.0)),
                clip_median_s=float(measurements.get("clip_median_s", 0.0)),
                source=str(measurements.get("source") or ""),
            ),
            created_at=str(document.get("created_at") or ""),
        )


def split_records(record_ids: list[str], shards: int) -> list[list[str]]:
    """Split the records between the shards.

    Round robin, so that every shard has about the same amount of work and
    one slow record cannot make one job the long pole. The order of the
    records is kept inside a shard, so the assets of a run are made in the
    order of the records.
    """
    if shards < 1:
        raise ValueError("a run needs at least one shard")
    buckets: list[list[str]] = [[] for _ in range(shards)]
    for index, record_id in enumerate(record_ids):
        buckets[index % shards].append(record_id)
    return [bucket for bucket in buckets]


def video_sample(record_ids: list[str], count: int, seed: int = VIDEO_SAMPLE_SEED) -> list[str]:
    """The records that are animated.

    A fixed seed, so the same records are animated in every run of the same
    plan, and the sample can be compared between runs.
    """
    if count <= 0 or not record_ids:
        return []
    chooser = random.Random(seed)
    picked = chooser.sample(list(record_ids), min(count, len(record_ids)))
    return sorted(picked, key=record_ids.index)


def build_plan(
    records_path: str | Path,
    record_ids: list[str],
    run_id: str,
    shards: int = 10,
    video_count: int = 10,
    price_per_hour: float = SPOT_PRICE_PER_HOUR,
    on_demand_price_per_hour: float = ON_DEMAND_PRICE_PER_HOUR,
    measurements: Measurements | None = None,
    out_dir: str | Path | None = None,
) -> Plan:
    """The plan of a run, and the shard files it points at.

    Each shard gets its own CSV of records, so a job only ever reads the
    records it is responsible for, and the summary can tell which job did
    what.
    """
    plan = Plan(
        run_id=run_id,
        records_path=repository_path(records_path),
        record_ids=list(record_ids),
        price_per_hour=price_per_hour,
        on_demand_price_per_hour=on_demand_price_per_hour,
        measurements=measurements or Measurements(),
        video_sample=video_sample(record_ids, video_count),
    )
    buckets = split_records(record_ids, shards)
    base = Path(out_dir) if out_dir is not None else None
    for index, bucket in enumerate(buckets):
        shard = Shard(index=index, records=list(bucket))
        if base is not None:
            shard.csv = str(base / f"shard-{index}.csv")
        plan.shards.append(shard)
    return plan


def write_shard_csvs(
    plan: Plan, records_path: str | Path, out_dir: str | Path
) -> list[Path]:
    """Write one CSV of records per shard."""
    from mediagen.records import load_records

    by_id = {record.id: record for record in load_records(records_path)}
    written: list[Path] = []
    base = Path(out_dir)
    base.mkdir(parents=True, exist_ok=True)
    for shard in plan.shards:
        target = base / f"shard-{shard.index}.csv"
        lines = ["id,origin,county,altitude_m,varietal,process,tasting_notes,scene"]
        for record_id in shard.records:
            record = by_id[record_id]
            lines.append(
                ",".join(
                    [
                        record.id,
                        record.origin,
                        record.county,
                        str(record.altitude_m),
                        record.varietal,
                        record.process,
                        '"' + record.tasting_notes.replace('"', '""') + '"',
                        '"' + record.scene.replace('"', '""') + '"',
                    ]
                )
            )
        target.write_text(chr(10).join(lines) + chr(10), encoding="utf-8")
        shard.csv = str(target)
        written.append(target)
    return written


def predict(
    plan: Plan,
    records: int | None = None,
    shards: int | None = None,
    video_count: int | None = None,
) -> dict[str, Any]:
    """What the run is predicted to cost and to take.

    The homework asks for the prediction before the launch, and the
    comparison with what the run really did is the point of the question.
    The formula is the course's: every job pays its own startup and model
    load, the assets inside a job run one after another, and there are no
    idle gaps.

    The jobs run at the same time, so the wall clock of the run is the
    slowest job and the bill is the sum of all of them.
    """
    record_ids = plan.record_ids if records is None else plan.record_ids[:records]
    job_count = len(plan.shards) if shards is None else shards
    if job_count < 1:
        raise ValueError("a run needs at least one job")
    video_ids = (
        plan.video_sample
        if video_count is None
        else video_sample(record_ids, video_count)
    )
    buckets = split_records(list(record_ids), job_count)

    measurements = plan.measurements
    per_job: list[dict[str, Any]] = []
    for index, bucket in enumerate(buckets):
        seconds = measurements.startup_s + measurements.illustration_load_s
        clips = [record for record in bucket if record in video_ids]
        if clips:
            seconds += measurements.clip_load_s
        for record in bucket:
            seconds += measurements.illustration_median_s
            seconds += measurements.first_frame_median_s
        seconds += len(clips) * measurements.clip_median_s
        per_job.append(
            {
                "job": index,
                "records": len(bucket),
                "clips": len(clips),
                "seconds": round(seconds, 1),
            }
        )

    wall_s = max(job["seconds"] for job in per_job)
    total_s = sum(job["seconds"] for job in per_job)
    cost = total_s / 3600 * plan.price_per_hour
    cost_on_demand = total_s / 3600 * plan.on_demand_price_per_hour
    return {
        "records": len(record_ids),
        "jobs": job_count,
        "records_per_job": len(record_ids) / job_count if job_count else 0.0,
        "per_job": per_job,
        "predicted_wall_s": round(wall_s, 1),
        "predicted_wall_min": round(wall_s / 60, 1),
        "predicted_total_s": round(total_s, 1),
        "predicted_total_node_hours": round(total_s / 3600, 4),
        "predicted_cost_usd": round(cost, 4),
        "predicted_cost_at_on_demand_usd": round(cost_on_demand, 4),
        "predicted_saved_vs_on_demand_usd": round(cost_on_demand - cost, 4),
        "price_per_hour": plan.price_per_hour,
        "on_demand_price_per_hour": plan.on_demand_price_per_hour,
    }


def compare_configs(
    plan: Plan,
    shard_counts: tuple[int, ...] = (1, 2, 5, 10),
    acceptance_rate: float = 100.0,
) -> list[dict[str, Any]]:
    """What each shape of the run costs per accepted asset.

    The homework asks which setting gave the lowest cost per accepted
    asset, and the answer is a number rather than an opinion: the fixed
    part of a job is paid once per job, so the more records a job carries,
    the smaller that fixed part becomes per asset.
    """
    rows: list[dict[str, Any]] = []
    for job_count in shard_counts:
        prediction = predict(plan, shards=job_count)
        cost = float(prediction["predicted_cost_usd"])
        assets = len(plan.record_ids) + len(plan.video_sample)
        accepted = assets * acceptance_rate / 100.0
        rows.append(
            {
                "jobs": job_count,
                "records_per_job": round(
                    len(plan.record_ids) / job_count, 2
                ),
                "assets": assets,
                "predicted_wall_min": prediction["predicted_wall_min"],
                "predicted_cost_usd": cost,
                "accepted_assets": round(accepted, 2),
                "cost_per_accepted_asset_usd": (
                    round(cost / accepted, 6) if accepted else None
                ),
            }
        )
    return rows
