"""The progress log of a run: one line per finished record and stage.

The course's lesson 3.2 is about saving progress after each completed
record, so that an interrupted run resumes without regenerating the assets
it already made. This is that log: a JSON Lines file, one object per line,
appended and flushed as each record finishes.

A JSON Lines file is the right shape for it. The writer appends, so a run
that is killed leaves the lines it had already written, and a reader can
read a half-written run without failing on the last line.

The log is also what makes the resume cheap: the worker asks it whether a
record is already done, and it does not have to open every asset to find
out.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

#: The stages a record goes through, in the order it goes through them.
STAGES = ("illustration", "first_frame", "clip")

#: The stages that produce a picture for a record.
#:
#: The clip is an animation of a picture, and not a picture, so a
#: question about the pictures that were saved and drawn again is
#: answered by the stages that hold an image.
PICTURE_STAGES = ("illustration", "first_frame")

#: The stages that cost time but do not make an asset for a record.
#:
#: The startup of the machine and the loading of the weights are paid once
#: per job, not once per record, so they are logged with their own stages.
#: A summary that only added up the record stages would leave the most
#: expensive part of a small run out of the bill.
FIXED_STAGES = ("startup", "load_illustration", "load_clip")

#: The stage a limit breach is logged under.
LIMIT_STAGE = "limit"


def is_asset_stage(stage: str) -> bool:
    """Whether a stage is one that produces an asset for a record."""
    return stage in STAGES


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Event:
    """One finished thing: a record, at one stage, with its timing."""

    record_id: str
    stage: str
    status: str = "done"
    seconds: float = 0.0
    files: list[str] = field(default_factory=list)
    error: str = ""
    run_id: str = ""
    shard: int = -1
    attempt: int = 1
    at: str = field(default_factory=_now)

    @property
    def ok(self) -> bool:
        """Whether the thing worked."""
        return self.status == "done"


class EventLog:
    """The log of a run, and the answers it gives about it."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.events: list[Event] = []
        self._load()

    def _load(self) -> None:
        """Read the lines that are already there.

        A line that is not JSON is skipped rather than fatal: a run that was
        killed while it was writing a line leaves a half line behind, and
        that is not a reason to throw away the lines before it.
        """
        if not self.path.is_file():
            return
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                document = json.loads(line)
            except ValueError:
                continue
            self.events.append(
                Event(
                    record_id=str(document.get("record_id") or ""),
                    stage=str(document.get("stage") or ""),
                    status=str(document.get("status") or "done"),
                    seconds=float(document.get("seconds") or 0.0),
                    files=list(document.get("files") or []),
                    error=str(document.get("error") or ""),
                    run_id=str(document.get("run_id") or ""),
                    shard=int(document.get("shard", -1)),
                    attempt=int(document.get("attempt", 1)),
                    at=str(document.get("at") or ""),
                )
            )

    def append(self, event: Event) -> Event:
        """Add one event and put it on disk at once.

        The file is flushed and synced, because the point of the log is to
        survive a job that is killed, and a buffer would lose the last
        lines of the run that was killed.
        """
        self.events.append(event)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(asdict(event)) + chr(10))
            handle.flush()
            os.fsync(handle.fileno())
        return event

    def done(self, record_id: str, stage: str) -> Event | None:
        """The last time this record finished this stage, if it did."""
        found: Event | None = None
        for event in self.events:
            if event.record_id == record_id and event.stage == stage and event.ok:
                found = event
        return found

    def failed(self, record_id: str, stage: str) -> Event | None:
        """The last time this record failed at this stage, if it did."""
        found: Event | None = None
        for event in self.events:
            if event.record_id == record_id and event.stage == stage and not event.ok:
                found = event
        return found

    def fixed_seconds(self) -> float:
        """The seconds this job spent before it made anything.

        The startup of the machine and the two model loads. They are paid
        once per job, and a run of ten records pays them once, so they have
        to be in the bill of a run even though no record carries them.
        """
        return sum(
            event.seconds
            for event in self.events
            if event.ok and event.stage in FIXED_STAGES
        )

    def max_attempt(self) -> int:
        """The highest attempt number in this log.

        One means the job ran once. Two means it ran, was killed and was
        submitted again, and the records of the first attempt are the ones
        a resumed job must not make again.
        """
        return max((event.attempt for event in self.events), default=1)

    def next_attempt(self) -> int:
        """The attempt number the next run of this job is.

        A log that holds nothing yet is the first run, so the number is 1.
        A log that holds the first attempt is the second run, and that is
        what makes the resume proof checkable: the records of the first
        attempt carry its number and the records of the resumed run carry
        the next one.
        """
        highest = max((event.attempt for event in self.events), default=0)
        return max(1, highest + 1)

    def records_done(self, stage: str | None = None) -> list[str]:
        """The records that finished, in the order they finished.

        The stages that belong to the job and not to a record, the startup
        and the model loads, carry no record id and are not records.
        """
        seen: list[str] = []
        for event in self.events:
            if not event.ok or not event.record_id:
                continue
            if stage is not None and event.stage != stage:
                continue
            if event.record_id not in seen:
                seen.append(event.record_id)
        return seen

    def to_dicts(self) -> list[dict[str, Any]]:
        """The events, as plain documents."""
        return [asdict(event) for event in self.events]
