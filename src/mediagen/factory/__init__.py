"""Module 3: the factory that makes a batch of assets at scale.

The course's Module 3 is about scale: run the same generation for every
record over parallel Jobs, survive an interrupted run without paying twice,
lower the cost of usable outputs, and stop a run that breaks a limit.

This package is that, for a shared cluster instead of a serverless
platform. The parts are the same:

- a plan, which says which record goes to which job, before anything runs;
- a progress log, which says what finished, after every record;
- a summary, which says what the run cost and what it produced;
- limits, which stop a run that breaks a spending, a time or a quality
  limit.

The jobs are Slurm jobs, one per shard, and they run in parallel as a job
array. The cost of a run is the published rate of the card the jobs ran on,
because a cluster does not bill.
"""

from __future__ import annotations

from typing import Any

from mediagen.factory.events import (
    FIXED_STAGES,
    STAGES,
    Event,
    EventLog,
    is_asset_stage,
)
from mediagen.factory.limits import LimitBreach, Limits
from mediagen.factory.plan import (
    ON_DEMAND_PRICE_PER_HOUR,
    SPOT_PRICE_PER_HOUR,
    Measurements,
    Plan,
    build_plan,
    compare_configs,
    measurements_from_metrics,
    predict,
    split_records,
    video_sample,
    write_shard_csvs,
)
from mediagen.factory.quality import RunJudge, append_verdicts, read_verdicts
from mediagen.factory.summary import percentile, render_answers, save_summary, summarise

__all__ = [
    "FIXED_STAGES",
    "ON_DEMAND_PRICE_PER_HOUR",
    "SPOT_PRICE_PER_HOUR",
    "STAGES",
    "Event",
    "EventLog",
    "LimitBreach",
    "Limits",
    "Measurements",
    "Plan",
    "RunJudge",
    "append_verdicts",
    "build_plan",
    "compare_configs",
    "is_asset_stage",
    "measurements_from_metrics",
    "percentile",
    "predict",
    "read_verdicts",
    "render_answers",
    "save_summary",
    "split_records",
    "summarise",
    "video_sample",
    "write_shard_csvs",
]
