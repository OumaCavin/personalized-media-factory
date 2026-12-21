"""The scan of a run folder for credentials, and the evidence it writes.

A run folder is the evidence of a run, and it is the evidence that gets
shared: a reader is sent to it, a reviewer opens it, and the capstone
report quotes it. A key that fell into it is therefore a key that is
published, and the check that says so has to run before the folder is
sent anywhere.

The scan is deliberately narrow. It looks for the shapes a credential
takes, and it reports them by file, line, rule and a short fingerprint
rather than by value: a report that quotes the secret is a second copy
of the secret. The fingerprint is the first eight characters of the
sha256 of the value, so the same secret in two places is recognisable as
one secret and nobody can read it.

A clean scan is not a proof that there is no secret in the folder. It is
the statement that none of these patterns matched.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

#: The name of the file the scan writes.
REPORT_FILE = "secrets_scan.json"

#: The rules of the scan. Each one is a name and a pattern.
RULES: tuple[tuple[str, str], ...] = (
    ("github-token", r"gh[pousr]_[A-Za-z0-9]{20,}"),
    ("github-fine-grained-token", r"github_pat_[A-Za-z0-9_]{20,}"),
    ("huggingface-token", r"hf_[A-Za-z0-9]{20,}"),
    ("openai-key", r"sk-[A-Za-z0-9]{20,}"),
    ("anthropic-key", r"sk-ant-[A-Za-z0-9\-_]{20,}"),
    ("aws-access-key-id", r"AKIA[0-9A-Z]{16}"),
    ("jwt", r"eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}"),
    ("private-key", r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    # a password in a URL. The redaction placeholder starts with a
    # bracket, so it is not one.
    ("url-password", r"://[^/\s:<]+:[^/\s@<]{8,}@"),
)

#: The files that are not scanned.
#:
#: The rules file of this repository holds the forbidden strings on
#: purpose, because it is the file that lists them. It is reviewed by
#: hand, the same way the hygiene checker treats it.
EXEMPT_NAMES = ("house-rules.json",)

#: The size of the largest file the scan reads. A run folder holds
#: images and clips, and the credentials are in the text.
MAX_BYTES = 2_000_000


def _fingerprint(value: str) -> str:
    """A short, stable mark of a value, that is not the value."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:8]


def _read(path: Path) -> str | None:
    """The text of a file, or nothing when it is not a text file."""
    try:
        if path.stat().st_size > MAX_BYTES:
            return None
        return path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return None


def scan(folder: str | Path) -> dict[str, Any]:
    """Scan a folder, and report what looks like a credential.

    The report is safe to share: it names the file, the line and the
    rule, and it marks the value with a fingerprint instead of quoting
    it.
    """
    root = Path(folder)
    findings: list[dict[str, Any]] = []
    scanned = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name in EXEMPT_NAMES:
            continue
        text = _read(path)
        if text is None:
            continue
        scanned += 1
        for number, line in enumerate(text.splitlines(), start=1):
            for name, pattern in RULES:
                match = re.search(pattern, line)
                if match:
                    findings.append(
                        {
                            "file": str(path.relative_to(root)),
                            "line": number,
                            "rule": name,
                            "fingerprint": _fingerprint(match.group(0)),
                        }
                    )
    return {
        "clean": not findings,
        "folder": str(root),
        "files_scanned": scanned,
        "rules": [name for name, _ in RULES],
        "findings": findings,
    }


def write_report(folder: str | Path, report: dict[str, Any]) -> Path:
    """Write the scan next to the run it is about."""
    root = Path(folder)
    root.mkdir(parents=True, exist_ok=True)
    path = root / REPORT_FILE
    path.write_text(json.dumps(report, indent=2) + chr(10), encoding="utf-8")
    return path


def read_report(folder: str | Path) -> dict[str, Any] | None:
    """The scan of a folder, if it has been scanned."""
    path = Path(folder) / REPORT_FILE
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
