"""The assets of a run, in object storage.

The capstone scores media that is stored in object storage, and the
storage of the course is an S3-compatible endpoint: Nebius object
storage answers the same API as S3, with its own endpoint URL and its
own credentials. The same API means the same code, and a local
filesystem backend with the same shape means the path can be tested on
a laptop, without an account and without a key.

What is published is decided here and not by the caller: every asset of
the run, under a key that says which run and which record it belongs
to. A run that is split over shards keeps the assets of a shard in the
directory of that shard, and the key of an asset says the record and
not the shard, so the layout of a run does not leak into the storage.

The manifest is written next to the run. It is the evidence that the
media is in the storage: the key, the size and the sha256 of every
file, and nothing that needs a key to read.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

#: The name of the file the manifest is written to.
MANIFEST_FILE = "upload_manifest.json"

#: The files that are published. The metrics and the logs of a run are
#: the evidence of the run and stay in the run folder.
PUBLISHED_SUFFIXES = (".png", ".webp", ".jpg", ".jpeg", ".mp4", ".webm", ".wav", ".mp3")


def _sha256(path: Path) -> str:
    """The hash of a file, so the storage can be checked against it."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def asset_files(run_dir: str | Path) -> list[Path]:
    """The assets of a run, wherever the run keeps them.

    A run that is split over shards keeps the assets of a shard in the
    directory of that shard, and the directory of the run keeps the
    ones of a run that was not split.
    """
    root = Path(run_dir)
    found: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in PUBLISHED_SUFFIXES:
            continue
        found.append(path)
    return found


def _key_of(path: Path, root: Path, run_id: str, prefix: str) -> tuple[str, str]:
    """The key of an asset in the bucket, and the record it belongs to.

    The layout of a run is cards/<record>/<file>, and the key says the
    same thing: the record and not the shard, so the shape of a run does
    not leak into the storage. A file that is not a card of a record,
    the contact sheet of the run for instance, keeps its own place in
    the run.
    """
    parts = path.relative_to(root).parts
    if "cards" in parts:
        index = parts.index("cards")
        if index + 1 < len(parts) - 1:
            record = parts[index + 1]
            return f"{prefix}runs/{run_id}/cards/{record}/{path.name}", record
    relative = "/".join(parts)
    return f"{prefix}runs/{run_id}/{relative}", parts[-2] if len(parts) >= 2 else path.stem


def build_keys(
    run_dir: str | Path,
    run_id: str,
    prefix: str = "",
) -> list[dict[str, Any]]:
    """The key of every asset of the run, and what is in it."""
    root = Path(run_dir)
    rows: list[dict[str, Any]] = []
    for path in asset_files(root):
        key, record = _key_of(path, root, run_id, prefix)
        rows.append(
            {
                "key": key,
                "record_id": record,
                "file": path.name,
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
                "source": str(path),
            }
        )
    return rows


def publish_local(target: str | Path, rows: list[dict[str, Any]]) -> list[str]:
    """Write the assets into a directory, with the same layout as a bucket."""
    root = Path(target)
    written: list[str] = []
    for row in rows:
        path = root / row["key"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(Path(row["source"]).read_bytes())
        written.append(row["key"])
    return written


def publish_s3(
    rows: list[dict[str, Any]],
    bucket: str,
    endpoint_url: str | None = None,
    profile: str | None = None,
) -> list[str]:
    """Put the assets into an S3-compatible bucket.

    The client library is imported here and not at the top of the
    module, because the analysis of a run has to work on a machine that
    has no object storage library and no account.
    """
    try:
        import boto3
    except ImportError as error:  # pragma: no cover - depends on the machine
        raise RuntimeError(
            "the object storage client is not installed: "
            "pip install 'mediagen[storage]'"
        ) from error

    session = boto3.session.Session(profile_name=profile) if profile else boto3.session.Session()
    client = session.client("s3", endpoint_url=endpoint_url)
    written: list[str] = []
    for row in rows:
        client.upload_file(row["source"], bucket, row["key"])
        written.append(row["key"])
    return written


def publish(
    run_dir: str | Path,
    run_id: str,
    target: str,
    backend: str = "s3",
    endpoint_url: str | None = None,
    prefix: str = "",
    profile: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Publish the assets of a run, and write the manifest of what was sent.

    A dry run builds the manifest and writes nothing but the manifest,
    which is how the keys are checked before anything is uploaded.
    """
    root = Path(run_dir)
    rows = build_keys(root, run_id, prefix)
    bucket = ""
    if backend == "s3":
        bucket = target.removeprefix("s3://").strip("/")
    written: list[str] = []
    if not dry_run:
        if backend == "local":
            written = publish_local(target, rows)
        elif backend == "s3":
            written = publish_s3(rows, bucket, endpoint_url, profile)
        else:
            raise ValueError(f"unknown backend: {backend}")
    manifest = {
        "run_id": run_id,
        "backend": backend,
        "target": target,
        "endpoint_url": endpoint_url or "",
        "prefix": prefix,
        "dry_run": dry_run,
        "assets": len(rows),
        "bytes": sum(row["bytes"] for row in rows),
        "keys": written,
        "files": [
            {
                "key": row["key"],
                "record_id": row["record_id"],
                "file": row["file"],
                "bytes": row["bytes"],
                "sha256": row["sha256"],
            }
            for row in rows
        ],
    }
    return manifest


def write_manifest(run_dir: str | Path, manifest: dict[str, Any]) -> Path:
    """Write the manifest next to the run it is about."""
    root = Path(run_dir)
    root.mkdir(parents=True, exist_ok=True)
    path = root / MANIFEST_FILE
    path.write_text(json.dumps(manifest, indent=2) + chr(10), encoding="utf-8")
    return path
