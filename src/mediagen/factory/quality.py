"""The judge over a run: which of the assets are worth keeping.

The course's lesson 3.3 asks for the cost of a usable output and not the
cost of an output, and the homework asks for the judge pass rate of the
run. Both need the judge to look at every asset the run made, with the
brief of the run.

The verdicts are written to a file of their own, one line per record, so
the summary can read them without a language model, and so a run can be
summarised again later without paying for the judge twice.

The judge can also run while the run is running. The minimum acceptance
rate of lesson 3.4 is a limit on the run, and a limit on a run can only be
checked against the assets the judge has already seen. The compute nodes of
the cluster have no route out to the internet, so the judge runs on the
login node and writes the same file, and the worker reads it between
records.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

#: The name of the file the verdicts are written to.
VERDICTS_FILE = "verdicts.jsonl"


def read_verdicts(run_dir: str | Path) -> dict[str, str]:
    """The verdicts of a run, by record."""
    path = Path(run_dir) / VERDICTS_FILE
    if not path.is_file():
        return {}
    verdicts: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            document = json.loads(line)
        except ValueError:
            continue
        record_id = str(document.get("record_id") or "")
        if record_id:
            verdicts[record_id] = str(document.get("verdict") or "")
    return verdicts


def append_verdicts(run_dir: str | Path, rows: list[dict[str, Any]]) -> Path:
    """Add verdicts to the file of the run.

    The file is appended to and not rewritten, because a judge that runs
    while the run is running must not throw away the verdicts of the
    assets that were judged before it.
    """
    run = Path(run_dir)
    run.mkdir(parents=True, exist_ok=True)
    path = run / VERDICTS_FILE
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + chr(10))
        handle.flush()
    return path


class RunJudge:
    """The judge of a run, asked while the run is still going.

    It keeps the counts the acceptance rate is made of, so the caller does
    not have to read the file back after every call.
    """

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.judged = 0
        self.passed = 0
        self.verdicts: dict[str, str] = {}

    async def judge(self, record: Any, image: Path) -> dict[str, Any]:
        """Judge one asset, and remember what it said."""
        from mediagen.agent.judge import image_judge_for, judge
        from mediagen.agent.models import token_factory_model
        from mediagen.agent.showcase import origin_brief

        agent = image_judge_for(
            token_factory_model(self.model_name), origin_brief(record)
        )
        result = await judge(agent, image)
        review = result.output
        self.judged += 1
        if review.verdict == "PASS":
            self.passed += 1
        self.verdicts[record.id] = review.verdict
        return {
            "record_id": record.id,
            "verdict": review.verdict,
            "problems": list(review.problems),
            "fix": review.fix,
            "file": str(image),
        }

    @property
    def pass_rate(self) -> float:
        """The share of the judged assets that passed, in percent."""
        return 100.0 * self.passed / self.judged if self.judged else 0.0


def asset_of_run(run_dir: str | Path, record_id: str, stage: str) -> Path | None:
    """Where the asset of a record is, in a run that is split over shards.

    A run that is split over several jobs keeps the assets of a job in the
    directory of that job, and the judge has to find them wherever they
    are. The run directory is searched first, and then the shard
    directories of the run.
    """
    run = Path(run_dir)
    name = f"{stage}.png"
    direct = run / "cards" / record_id / name
    if direct.is_file():
        return direct
    for shard in sorted(run.glob("shard-*")):
        if not shard.is_dir():
            continue
        candidate = shard / "cards" / record_id / name
        if candidate.is_file():
            return candidate
    return None


async def judge_run(
    run_dir: str | Path,
    records_path: str | Path,
    judge_model_name: str,
    stage: str = "illustration",
) -> dict[str, Any]:
    """Judge every asset of a run, and write the verdicts.

    The brief is ours, the same one the showcase uses, so the verdict means
    the same thing here as it does in the post.
    """
    from mediagen.records import load_records

    run = Path(run_dir)
    records = {record.id: record for record in load_records(records_path)}
    judge_agent = RunJudge(judge_model_name)

    rows: list[dict[str, Any]] = []
    for record_id, record in records.items():
        image = asset_of_run(run, record_id, stage)
        if image is None:
            continue
        row = await judge_agent.judge(record, image)
        row["stage"] = stage
        rows.append(row)

    append_verdicts(run, rows)

    return {
        "judged": judge_agent.judged,
        "accepted": judge_agent.passed,
        "pass_rate": round(judge_agent.pass_rate, 2),
    }
