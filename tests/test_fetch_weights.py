"""Tests for the weight fetcher.

The fetcher answers two questions that have to be asked on different kinds of
node. "Are the weights in the cache?" is asked by the batch job, on a
compute node that cannot reach the internet and that sets ``HF_HUB_OFFLINE``
because of it. "Can the Hub be reached?" is asked by the setup script, on
the login node, and only matters when something has to be downloaded.

Asking the Hub first, on a node that cannot reach it, is a bug that costs a
run. It has happened: the check read "offline mode is enabled" as "the Hub
cannot be reached" and ended a job whose weights were in the cache all along,
and it made the setup script report a working login node as a dead one.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "fetch_weights.py"


def _load():
    """Import the fetcher as a module, so its functions can be driven."""
    spec = importlib.util.spec_from_file_location("fetch_weights", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fetch_weights = _load()


class FakeHub:
    """A stand-in for the Hugging Face library that records what was asked."""

    def __init__(self, cached: set[str], reachable: bool = True):
        self.cached = cached
        self.reachable = reachable
        self.model_info_calls: list[tuple[str, str | None]] = []
        self.snapshot_calls: list[tuple[str, str | None, bool]] = []

    def model_info(self, repo_id, revision=None):
        self.model_info_calls.append((repo_id, revision))
        if not self.reachable:
            raise RuntimeError(
                "OfflineModeIsEnabled('Cannot reach https://huggingface.co: "
                "offline mode is enabled.')"
            )
        return object()

    def snapshot_download(self, repo_id, revision=None, local_files_only=False):
        self.snapshot_calls.append((repo_id, revision, local_files_only))
        if repo_id not in self.cached:
            raise FileNotFoundError(f"{repo_id} is not in the cache")
        return f"/cache/{repo_id}"


def _model_ids() -> list[str]:
    return [repo_id for repo_id, _ in fetch_weights._specs()]


def test_the_cache_check_never_contacts_the_hub(monkeypatch):
    """A compute node cannot reach the Hub, so the check must not try.

    This is the exact failure that ended a job on the cluster: the check
    asked the Hub first, the Hub could not be reached because the node is
    offline on purpose, and the job was told the weights were unreachable
    while they were sitting in the cache.
    """
    ids = _model_ids()
    hub = FakeHub(cached=set(ids))
    monkeypatch.setattr(fetch_weights, "_hub", lambda: hub)

    assert fetch_weights.main(["--check-only"]) == 0
    assert hub.model_info_calls == [], "the check contacted the Hub"


def test_the_cache_check_reads_the_cache_locally(monkeypatch):
    """The cache is asked with local_files_only, so no connection is opened."""
    ids = _model_ids()
    hub = FakeHub(cached=set(ids))
    monkeypatch.setattr(fetch_weights, "_hub", lambda: hub)

    assert fetch_weights.main(["--check-only"]) == 0
    assert hub.snapshot_calls, "the cache was not read"
    for repo_id, revision, local_files_only in hub.snapshot_calls:
        assert local_files_only, f"{repo_id} was not read locally"


def test_missing_weights_are_reported_as_not_cached(monkeypatch):
    """Exit 4 means the cache does not hold them, which is not a failure."""
    ids = _model_ids()
    hub = FakeHub(cached={ids[0]})
    monkeypatch.setattr(fetch_weights, "_hub", lambda: hub)

    assert fetch_weights.main(["--check-only"]) == 4
    assert hub.model_info_calls == [], "the check contacted the Hub"


def test_the_check_never_reports_an_unreachable_hub(monkeypatch):
    """Exit 3 is for a download that cannot happen, never for a check.

    The check runs on a node that is offline on purpose, so it has no way
    to tell whether the Hub is reachable, and it must not claim that it
    does.
    """
    ids = _model_ids()
    hub = FakeHub(cached=set(ids), reachable=False)
    monkeypatch.setattr(fetch_weights, "_hub", lambda: hub)

    assert fetch_weights.main(["--check-only"]) == 0


def test_a_download_asks_the_hub_first(monkeypatch):
    """The Hub is asked when there is something to fetch, and only then."""
    ids = _model_ids()
    hub = FakeHub(cached=set(ids))
    monkeypatch.setattr(fetch_weights, "_hub", lambda: hub)

    assert fetch_weights.main([]) == 0
    assert not hub.model_info_calls, "the Hub was asked with nothing to fetch"


def test_an_unreachable_hub_stops_a_download(monkeypatch):
    """Exit 3 means the weights are missing and cannot be fetched."""
    ids = _model_ids()
    hub = FakeHub(cached=set(), reachable=False)
    monkeypatch.setattr(fetch_weights, "_hub", lambda: hub)

    assert fetch_weights.main([]) == 3
    assert hub.model_info_calls, "the Hub was not asked"


@pytest.mark.skipif(
    pytest.importorskip("huggingface_hub", reason="huggingface_hub is not installed") is None,
    reason="huggingface_hub is not installed",
)
def test_the_check_works_with_the_real_library_and_offline_mode(tmp_path):
    """The reproduction of the cluster failure, with the real library.

    The cache is built the way the Hugging Face library builds it, offline
    mode is switched on the way the job switches it on, and the check has to
    come back with the weights found and without a single connection.
    """
    ids = _model_ids()
    revisions = dict(fetch_weights._specs())
    cache = tmp_path / "hub"
    for repo_id in ids:
        revision = revisions[repo_id]
        folder = cache / f"models--{repo_id.replace('/', '--')}" / "snapshots" / revision
        folder.mkdir(parents=True)
        (folder / "config.json").write_text("{}", encoding="utf-8")

    env = {
        **os.environ,
        "HF_HUB_CACHE": str(cache),
        "HF_HOME": str(tmp_path / "hf"),
        "HF_HUB_OFFLINE": "1",
    }
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--check-only"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 0, result.stderr
    assert "the weights are in the cache" in result.stdout


@pytest.mark.skipif(
    pytest.importorskip("huggingface_hub", reason="huggingface_hub is not installed") is None,
    reason="huggingface_hub is not installed",
)
def test_an_empty_cache_is_reported_as_not_cached_offline(tmp_path):
    """An empty cache with offline mode on is exit 4, never exit 3."""
    env = {
        **os.environ,
        "HF_HUB_CACHE": str(tmp_path / "hub"),
        "HF_HOME": str(tmp_path / "hf"),
        "HF_HUB_OFFLINE": "1",
    }
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--check-only"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 4, result.stdout + result.stderr
    assert "not cached" in result.stderr
