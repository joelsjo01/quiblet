"""Preserve experiment byte identities and atomic publication across the JSON writers."""

import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from quiblet import cases, investigator, public_research, team_investigator


@pytest.mark.parametrize(
    ("writer", "expected"),
    [
        (cases.write_json, '{\n  "a": 2,\n  "z": "\\u03c0"\n}\n'),
        (cases.publish_json, '{\n  "a": 2,\n  "z": "\\u03c0"\n}\n'),
        (investigator.write, '{\n  "z": "\\u03c0",\n  "a": 2\n}\n'),
        (team_investigator.atomic_write, '{\n  "z": "π",\n  "a": 2\n}'),
        (public_research._write, '{\n  "z": "π",\n  "a": 2\n}\n'),
    ],
)
def test_original_json_wire_bytes(tmp_path, writer, expected):
    path = tmp_path / "receipt.json"
    writer(path, {"z": "π", "a": 2})
    assert path.read_bytes() == expected.encode("utf-8")
    assert list(tmp_path.iterdir()) == [path]


def test_session_save_streams_without_building_the_whole_json_string(tmp_path, monkeypatch):
    data = {"turns": [{"thought": "π" * 100} for _ in range(100)]}
    path = tmp_path / "session.json"
    with monkeypatch.context() as patch:
        patch.setattr(cases.json, "dumps", lambda *a, **k: pytest.fail("materialized the full session"))
        team_investigator.atomic_write(path, data)
    assert cases.read_json(path) == data


@pytest.mark.parametrize("writer", [cases.write_json, cases.publish_json])
def test_partial_serialization_or_sync_failure_leaves_no_new_record(tmp_path, monkeypatch, writer):
    path = tmp_path / "receipt.json"
    if writer is cases.write_json:
        path.write_bytes(b"previous")
    with pytest.raises(ValueError):
        writer(path, ["valid so far", float("nan")])

    def failed_sync(descriptor):
        # All serialized bytes should already have reached the file.
        assert os.fstat(descriptor).st_size == len(b"[\n  1\n]\n")
        raise OSError("failed to sync")

    monkeypatch.setattr(cases.os, "fsync", failed_sync)
    with pytest.raises(OSError, match="failed to sync"):
        writer(path, [1])
    if writer is cases.write_json:
        assert path.read_bytes() == b"previous"
        assert list(tmp_path.iterdir()) == [path]
    else:
        assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("writer", "suffix"),
    [
        (investigator.write, ".tmp"),
        (team_investigator.atomic_write, ".new"),
        (public_research._write, ".tmp"),
    ],
)
def test_writers_leave_stale_staging_symlinks_untouched(tmp_path, writer, suffix):
    path = tmp_path / "result.json"
    unrelated = tmp_path / "unrelated"
    unrelated.write_bytes(b"keep")
    stale = tmp_path / (path.name + suffix)
    stale.symlink_to(unrelated)
    writer(path, {"success": True})
    assert cases.read_json(path) == {"success": True}
    assert stale.is_symlink() and unrelated.read_bytes() == b"keep"


@pytest.mark.parametrize("immutable", [True, False])
def test_concurrent_publication(tmp_path, monkeypatch, immutable):
    path = tmp_path / "study.json"
    writer = cases.publish_json if immutable else cases.write_json
    records = [{"worker": i, "labels": [i] * 100} for i in range(4)]
    ready = Barrier(len(records), timeout=10)
    sync = os.fsync

    def synchronize(descriptor):
        sync(descriptor)
        # Force every writer to have staged its bytes before anyone publishes.
        ready.wait()

    def publish(record):
        try:
            writer(path, record)
        except FileExistsError:
            return None
        assert cases.read_json(path) in records
        return record

    monkeypatch.setattr(cases.os, "fsync", synchronize)
    with ThreadPoolExecutor(max_workers=len(records)) as pool:
        committed = [r for r in pool.map(publish, records) if r is not None]
    assert len(committed) == (1 if immutable else len(records))
    assert cases.read_json(path) in committed
    assert path.stat().st_nlink == 1 and list(tmp_path.iterdir()) == [path]
