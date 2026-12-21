"""The service level objective of a run, and the check against it.

An SLO is three targets that a single run has to meet: the success
rate, the p95 time per asset and the cost per accepted asset. Each
target needs a reason. A target with no reason behind it is a guess, and
a guess that happens to pass is worse than no target at all.

The rule of the check is that a number that cannot be shown fails. A
missing success rate is not a pass and not a skip: it is a failure,
because the run has not shown that it works.

The check writes its result into a file of its own and keeps whatever
was written around it. The verdict of the run is written by a person
underneath the generated block, and re-running the check must not erase
it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

#: The three targets of an SLO, and how they are read.
LABELS = {
    "success_rate": "Success rate",
    "p95_time_per_asset_s": "p95 time per asset (s)",
    "cost_per_accepted_asset_usd": "Cost per accepted asset ($)",
}

#: The markers of the generated block. The prose outside them survives.
START = "<!-- slo-check:start -->"
END = "<!-- slo-check:end -->"

#: The name of the file the check writes.
REPORT_FILE = "slo.md"

#: The decision block, written when the file does not exist yet.
DECISION = """## Go / no-go decision

The rule: **go** if the SLO passes and the readiness review has no red
row. **Go with conditions** if the SLO passes and every red row has an
owner and a date. Otherwise **no-go**.

_Write the decision and the reason in two or three sentences._
"""


def load_targets(path: str | Path) -> dict[str, Any]:
    """The targets of the SLO, from their file.

    The file is JSON rather than YAML because this project has no
    runtime dependency, and a target that needs a library to be read is
    a target that cannot be read on the machine that checks it.
    """
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("the SLO file has to hold an object of targets")
    return document


def check(actual: dict[str, Any], targets: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per target: the threshold, the actual value and the verdict.

    A target with no value fails. That is the whole point of the rule:
    what cannot be shown does not pass.
    """
    rows: list[dict[str, Any]] = []
    for key, target in targets.items():
        if key not in LABELS:
            raise ValueError(
                f"'{key}' is not a target of this SLO; the targets are "
                + ", ".join(LABELS)
            )
        if not isinstance(target, dict) or not {"min", "max"} & set(target):
            raise ValueError(f"the target '{key}' needs a min or a max")
        value = actual.get(key)
        if "min" in target:
            bound = f">= {target['min']}"
            ok = value is not None and value >= target["min"]
        else:
            bound = f"<= {target['max']}"
            ok = value is not None and value <= target["max"]
        rows.append(
            {
                "key": key,
                "target": bound,
                "actual": value,
                "pass": ok,
                "why": str(target.get("why", "")),
            }
        )
    return rows


def recovery_evidence(summary: dict[str, Any]) -> tuple[str, str]:
    """The evidence of the first row of the readiness review.

    A run that was stopped and resumed has to say that it did not make
    anything twice, and the summary of the run is where that is written
    down.
    """
    resume = summary.get("resume") or {}
    before = int(resume.get("pictures_before_interruption") or 0)
    again = resume.get("pictures_drawn_again")
    if again is None:
        return "red", "the summary has no resume proof in it"
    if not resume.get("interrupted_shards"):
        return "red", "no shard of this run was interrupted, so there is no resume to prove"
    if again:
        return "red", f"resumed after {before} pictures and drew {again} of them again"
    return (
        "green",
        f"a shard was killed and submitted again; {before} pictures were saved "
        f"before the kill and {again} of them were drawn again",
    )


def secrets_evidence(folder: str | Path) -> tuple[str, str]:
    """The evidence of the secrets part of the third row."""
    report = None
    path = Path(folder) / "secrets_scan.json"
    if path.is_file():
        report = json.loads(path.read_text(encoding="utf-8"))
    if report is None:
        return "red", "the folder has not been scanned for credentials"
    if report.get("clean"):
        return "green", f"the secrets scan is clean ({report.get('files_scanned')} files)"
    findings = report.get("findings") or []
    return "red", f"the secrets scan found {len(findings)} possible secrets"


def render(
    source: str,
    rows: list[dict[str, Any]],
    evidence: list[str],
    passed: bool,
) -> str:
    """The generated block: the table of targets and the evidence."""
    lines = [START, ""]
    lines += [
        f"Source: `{source}`",
        "",
        "| Target | Threshold | Actual | Result | Why this target |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        result = "PASS" if row["pass"] else "**FAIL**"
        lines.append(
            f"| {LABELS.get(row['key'], row['key'])} | {row['target']} | "
            f"{row['actual']} | {result} | {row['why']} |"
        )
    failed = sum(1 for row in rows if not row["pass"])
    verdict = "PASS" if passed else f"FAIL ({failed} of {len(rows)} targets missed)"
    lines += ["", f"**SLO: {verdict}**", ""]
    lines += ["Evidence for the readiness review:", ""]
    lines += [f"- {item}" for item in evidence]
    lines += ["", END]
    return chr(10).join(lines)


def write_report(path: str | Path, run_id: str, block: str) -> Path:
    """Write the check into the file, and keep what was written around it."""
    target = Path(path)
    text = target.read_text(encoding="utf-8") if target.is_file() else ""
    if START in text and END in text:
        head, rest = text.split(START, 1)
        target.write_text(head + block + rest.split(END, 1)[1], encoding="utf-8")
    else:
        target.write_text(
            f"# The SLO check of {run_id}"
            + chr(10)
            + chr(10)
            + block
            + chr(10)
            + chr(10)
            + DECISION,
            encoding="utf-8",
        )
    return target
