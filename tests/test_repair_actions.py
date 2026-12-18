from hashlib import sha256
from importlib.metadata import distribution
import json
import re

import pytest

from quiblet.causal_answers import correct
from tools import repair_actions


def test_fresh_action_payloads_and_provenance():
    sizes = {"qualification": 128, "fit": 48, "verify": 48, "check": 128, "train": 128}
    parts = repair_actions.action_rows(sizes)
    assert {s: len(rows) for s, rows in parts.items()} == sizes
    replay = repair_actions.action_rows({s: 4 for s in reversed(sizes)})
    assert replay == {s: rows[:4] for s, rows in parts.items()}

    packages = {}
    rows = [r for part in parts.values() for r in part]
    for field in ("id", "family", "prompt"):
        assert len({r[field] for r in rows}) == len(rows)
    assert len({r["source"]["sha256"] for r in rows}) == len(rows)
    assert len({r["check"]["answer"]["path"] for r in rows}) == len(rows)
    for split, part in parts.items():
        for row in part:
            assert row["behavior"] == "tool_json"
            source = row["source"]
            package = source["dataset"]
            assert packages.setdefault(package, split) == split
            wheel = distribution(package)
            assert source["version"] == wheel.version
            data = wheel.locate_file(source["row"]).read_bytes()
            assert source["sha256"] == sha256(data).hexdigest()
            damaged = row["prompt"].split("\nBroken reply:\n")[1]
            assert not correct(row["check"], damaged)
            repaired = damaged.replace("path:", '"path":').replace(' "limit":', ', "limit":')
            assert correct(row["check"], repaired)
            assert len(repaired.encode()) + 1 <= 96
            payload = json.loads(repaired)
            assert payload == {"action": "READ", "path": source["row"], "offset": payload["offset"], "limit": 40}
            line = data.splitlines()[payload["offset"]]
            assert re.match(rb"(?:class|(?:async )?def)\s+\w+", line)


def test_rejects_source_drift_and_invalid_requests(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="partition"):
        repair_actions.action_rows({"final": 1})
    with pytest.raises(ValueError, match="partition"):
        repair_actions.action_rows({"train": 1, "panel": 1})
    lock = tmp_path / "lock"
    lock.write_text("fsspec==0\nmpmath==0\n")
    monkeypatch.setattr(repair_actions, "_LOCK", lock)
    with pytest.raises(ValueError, match="Expected fsspec==0"):
        repair_actions.action_rows({"fit": 1})
