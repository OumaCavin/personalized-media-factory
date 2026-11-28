"""Fetch the model weights the pipeline needs, on a machine that has the internet.

The compute nodes of a shared cluster often have no route out to the internet,
so the weights are fetched on the login node and read from the shared
filesystem by the batch job.

Two models are needed:

* ``Sana_1600M_1024px_diffusers`` for the illustration, and
* ``Wan2.2-TI2V-5B-Diffusers`` for the clip.

The third model of the Nebius path, ``Wan2.2-I2V-A14B-Diffusers``, is not
needed here: it asks for at least 80 GB of VRAM and an L40S has 48 GB.

The exit codes are meaningful, because the setup script and the job script
both act on them:

``0``
    the Hub was reachable and the weights are in the cache
``3``
    the Hub could not be reached from this node
``4``
    the Hub was reachable but the weights are not in the cache
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

#: Roughly how much space the two repositories take, to say so before the
#: transfer starts rather than after it fails.
APPROXIMATE_GB = 60


def _hub():
    """The Hugging Face Hub library, with a helpful message when it is absent."""
    try:
        import huggingface_hub
    except ImportError:  # pragma: no cover - the library is always there in practice
        print(
            "huggingface_hub is not installed. Install the gpu extra first:\n"
            "  pip install -e '.[gpu]'",
            file=sys.stderr,
        )
        raise SystemExit(2)
    return huggingface_hub


def _specs():
    """The pinned revisions, read from the project so there is one source."""
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from mediagen import specs

    return (
        (specs.SANA.repo_id, specs.SANA.revision),
        (specs.WAN_TI2V_5B.repo_id, specs.WAN_TI2V_5B.revision),
    )


def check_reachable(repo_id: str, revision: str) -> bool:
    """Whether the Hub can be reached from this node."""
    huggingface_hub = _hub()
    try:
        huggingface_hub.model_info(repo_id, revision=revision)
    except Exception as exc:  # network errors, DNS failures, 404s
        print(f"cannot reach the Hub for {repo_id}: {exc!r}", file=sys.stderr)
        return False
    return True


def is_cached(repo_id: str, revision: str) -> bool:
    """Whether the weights of a model are already in the cache."""
    huggingface_hub = _hub()
    try:
        huggingface_hub.snapshot_download(
            repo_id, revision=revision, local_files_only=True
        )
    except Exception:
        return False
    return True


def fetch(repo_id: str, revision: str) -> str:
    """Download one model at its pinned revision and return the cache path."""
    huggingface_hub = _hub()
    print(f"fetching {repo_id}@{revision[:12]} ...", flush=True)
    path = huggingface_hub.snapshot_download(repo_id, revision=revision)
    print(f"  -> {path}", flush=True)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fetch-weights",
        description="Download the model weights the pipeline needs.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="report whether the Hub is reachable and the weights are cached",
    )
    parser.add_argument(
        "--model",
        action="append",
        default=[],
        help="fetch only this model id (repeatable); the default is every model",
    )
    args = parser.parse_args(argv)

    models = _specs()
    if args.model:
        wanted = set(args.model)
        models = tuple(m for m in models if m[0] in wanted)

    missing = []
    for repo_id, revision in models:
        if not check_reachable(repo_id, revision):
            return 3
        if not is_cached(repo_id, revision):
            missing.append((repo_id, revision))

    if args.check_only:
        if missing:
            for repo_id, revision in missing:
                print(f"not cached: {repo_id}@{revision[:12]}", file=sys.stderr)
            return 4
        print("the weights are in the cache")
        return 0

    if not missing:
        print("the weights are already in the cache")
        return 0

    print(f"about {APPROXIMATE_GB} GB of weights will be downloaded")
    for repo_id, revision in missing:
        fetch(repo_id, revision)
    print("done")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
