"""The golden set, the judge against it, and the quality baseline of a run.

Lesson 4.1 asks for three things: a golden set of fixed briefs with
human-labelled outputs, the agreement of the judge with those labels,
and a quality baseline for a run.

The golden set of this project is the course's own three judge fixtures
with the course's own reference verdicts. They are human labels: a
person looked at each image and said whether it met the brief. They are
kept as data, in a file of their own, so that the labels can be read
without the language model stack, and a test holds them to the reference
verdicts of the Module 2 runner.

The agreement between the judge and the labels is a measurement and not
an opinion, so it is only reported when the judge has actually run. A
judge that has not run has no agreement rate, and the file says so.

The baseline of a run has two parts that do not need each other. The
judge says whether an asset meets the brief, and the checks say whether
the file is a whole picture of the right size rather than a truncated
write or a flat canvas. The checks are not a judge and are never counted
as one: they are what can be measured without a model, and a run whose
judge has not run still gets a baseline from them.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

#: The name of the file the labels are written to.
LABELS_FILE = "labels.csv"

#: The name of the file the baseline is written to.
EVALS_FILE = "evals.json"

#: The size the illustration stage writes, and the size of the frame it
#: is cropped into. The clip is a video and is not a picture.
ILLUSTRATION_SIZE = (512, 512)
FRAME_SIZE = (832, 480)
PICTURE_SIZES = {
    "illustration.png": ILLUSTRATION_SIZE,
    "first_frame.png": FRAME_SIZE,
}

#: How dark a pixel has to be to count as padding rather than as picture.
#: It is the same threshold the worker trims with, so the check and the
#: fix agree about what padding is.
PADDING_THRESHOLD = 40

#: How wide the strip of the edge is that the check looks at.
EDGE_STRIP = 4

#: The smallest an illustration may be and still hold a picture.
#: A flat 512 by 512 canvas compresses to about a kilobyte, and every
#: illustration of the course and of this project is over 180 KB.
MIN_BYTES = 8_000


def read_golden_set(path: str | Path) -> list[dict[str, str]]:
    """The golden set: the assets, their labels and the brief of each.

    The file is a CSV with a header, so it can be read by a person and
    by a program, and so a new label is one line of text.
    """
    rows: list[dict[str, str]] = []
    with Path(path).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            asset = (row.get("asset") or "").strip()
            label = (row.get("label") or "").strip().upper()
            if not asset or label not in {"PASS", "RETRY"}:
                continue
            rows.append(
                {
                    "asset": asset,
                    "label": label,
                    "brief": (row.get("brief") or "full").strip() or "full",
                    "note": (row.get("note") or "").strip(),
                }
            )
    return rows


def write_labels(path: str | Path, rows: list[dict[str, str]]) -> Path:
    """Write the labels of the golden set, so they can be read as data."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["asset", "label", "brief", "note"],
            lineterminator=chr(10),
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "asset": row.get("asset", ""),
                    "label": row.get("label", ""),
                    "brief": row.get("brief", "full"),
                    "note": row.get("note", ""),
                }
            )
    return target


def read_verdicts(path: str | Path) -> dict[str, str]:
    """The verdicts of a file of judge calls, by asset.

    The file is JSON Lines, one object per call, and the key is the
    name of the asset. A file that is not there is an empty set of
    verdicts, and not an error.
    """
    target = Path(path)
    if not target.is_file():
        return {}
    verdicts: dict[str, str] = {}
    for line in target.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            document = json.loads(line)
        except ValueError:
            continue
        asset = str(document.get("asset") or document.get("record_id") or "")
        verdict = str(document.get("verdict") or "")
        if asset and verdict:
            verdicts[asset] = verdict
    return verdicts


def agreement(
    golden: list[dict[str, str]],
    verdicts: dict[str, str],
) -> dict[str, Any]:
    """How often the judge agrees with the human labels.

    The denominator is the assets the judge has looked at, so a judge
    that has run on one asset of three is not scored on the two it has
    not seen.
    """
    judged = [row for row in golden if row["asset"] in verdicts]
    matching = [row for row in judged if verdicts[row["asset"]] == row["label"]]
    return {
        "assets": len(golden),
        "judged": len(judged),
        "matching": len(matching),
        "agreement": round(len(matching) / len(judged), 4) if judged else None,
        "disagreements": [
            {"asset": row["asset"], "label": row["label"], "verdict": verdicts[row["asset"]]}
            for row in judged
            if verdicts[row["asset"]] != row["label"]
        ],
    }


def png_size(path: Path) -> tuple[int, int] | None:
    """The size of a PNG, read out of its header.

    The header is read instead of the picture, because a run folder holds
    images and a baseline that has to decode them all is a baseline
    that needs the imaging library.
    """
    try:
        data = path.read_bytes()[:24]
    except OSError:
        return None
    if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    width = int.from_bytes(data[16:20], "big")
    height = int.from_bytes(data[20:24], "big")
    return width, height


def _is_complete_png(path: Path) -> bool:
    """Whether the file ends with the end marker of a whole picture.

    The last twelve bytes of a PNG are the length of the end chunk, the
    four characters of its name and its checksum, so the name sits
    eight bytes from the end and not twelve.
    """
    try:
        return path.read_bytes()[-8:-4] == b"IEND"
    except OSError:
        return False


def _edge_is_dark(path: Path) -> bool | None:
    """Whether an edge of the picture is dark all the way down.

    The rule is the one the worker trims with: a border is padding
    only when it is dark all the way along it, so a night sky at the
    top of a picture is not padding.

    The picture is decoded, so this needs the imaging library. Without
    it the answer is nothing, and the check says it did not run.
    """
    try:
        from PIL import Image
    except ImportError:
        return None
    try:
        with Image.open(path) as image:
            grey = image.convert("L")
            width, height = grey.size
            if width <= EDGE_STRIP or height <= EDGE_STRIP:
                return None
            left = grey.crop((0, 0, EDGE_STRIP, height)).getextrema()[1]
            right = grey.crop((width - EDGE_STRIP, 0, width, height)).getextrema()[1]
    except (OSError, ValueError):
        return None
    return left <= PADDING_THRESHOLD or right <= PADDING_THRESHOLD


def picture_files(run_dir: str | Path) -> list[Path]:
    """The pictures of a run: the illustrations and the frames.

    The clip is a video and is not a picture, so it is not checked here.
    """
    root = Path(run_dir)
    found: list[Path] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name in PICTURE_SIZES:
            found.append(path)
    return found


def role_of(path: Path) -> str:
    """What an asset is: the illustration, or the frame that is delivered.

    The frame is what a roaster receives, and it is the frame that has
    to be free of a dark edge. The illustration is what the model drew,
    and a padded illustration is the model composing in portrait inside
    a square canvas, which the crop is there to cut away.
    """
    return "frame" if path.name == "first_frame.png" else "illustration"


def check_asset(path: Path, size: tuple[int, int] | None = None) -> dict[str, Any]:
    """The checks that can be made on one asset without a model.

    Each check names the thing it looked at, so a failure says what is
    wrong with the file and not only that something is.

    The bleed check belongs to the frame and not to the illustration:
    the frame is the picture that is delivered, and the padding of an
    illustration is cut away by the crop that makes the frame.
    """
    expected = size or PICTURE_SIZES.get(path.name, ILLUSTRATION_SIZE)
    role = role_of(path)
    found = png_size(path)
    checks: dict[str, bool | None] = {
        "png_header": found == expected,
        "complete": _is_complete_png(path),
        "not_flat": path.stat().st_size >= MIN_BYTES if path.is_file() else False,
    }
    dark = _edge_is_dark(path)
    if role == "frame":
        checks["full_bleed"] = None if dark is None else not dark
    passed = [value for value in checks.values() if value is not None]
    return {
        "asset": path.name,
        "role": role,
        "size": list(found) if found else None,
        "bytes": path.stat().st_size if path.is_file() else 0,
        "checks": checks,
        "dark_edge": dark,
        "passed": all(passed) if passed else False,
    }


def check_assets(paths: list[Path]) -> dict[str, Any]:
    """The checks over the assets of a run, and what they add up to."""
    rows = [check_asset(path) for path in paths]
    names: list[str] = []
    for row in rows:
        for name, value in row["checks"].items():
            if name not in names:
                names.append(name)
    summary: dict[str, Any] = {"assets": len(rows), "passed": 0}
    for name in names:
        ran = [row["checks"].get(name) for row in rows]
        answered = [value for value in ran if value is not None]
        summary[name] = {
            "checked": len(answered),
            "passed": sum(1 for value in answered if value),
        }
    summary["passed"] = sum(1 for row in rows if row["passed"])
    return {"summary": summary, "assets": rows}
