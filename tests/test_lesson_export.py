"""Check the real export boundary with the same journal used for pooled lessons."""

import fcntl
import json
from pathlib import Path

import pytest

from quiblet.cases import digest, read_json, write_json
from quiblet_fixtures.lessons import FIRST, _example
from tools import lesson_export as export

PAIR = [("demo", "recovery")]


def test_repeatable_export_excludes_student_and_requires_unlocked_history(tmp_path, collect):
    _, root = collect("example", FIRST)
    target = tmp_path / "lessons"
    summary = export.export(root / "study.json", target, PAIR)
    assert summary == read_json(root.parent / "matched/summary.json") == read_json(target / "summary.json")
    for arm, start in (("clean", 0), ("correction", 4)):
        file = target / f"{arm}.jsonl"
        assert summary[arm]["sha256"] == digest(file)
        rows = [json.loads(line) for line in file.read_text().splitlines()]
        assert [r["turn"] for r in rows] == list(range(start, start + 3))
        assert sum(r["weight"] for r in rows) == 1
    with pytest.raises(ValueError, match="fresh"):
        export.export(root, target, PAIR)
    with (root / "LOCK").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError):
            export.export(root, tmp_path / "out", PAIR)


@pytest.mark.parametrize(
    "fault",
    ["partial", "rl", "mask", "prefix", "panel", "suffix", "prior-test", "rebuild", "patch", "outcomes"],
)
def test_invalid_or_unmatched_labels_never_publish(tmp_path, collect, monkeypatch, fault):
    def altered_mask(*args):
        row = _example(*args)
        row["mask"][0] = True
        return row

    def alter(record, grade):
        start = grade["start_turn"]
        first = record["turns"][start]
        if fault == "partial":
            first["observations"][0]["valid"] = False
        elif fault == "rl":
            grade["eligible_for_rl"] = True
        elif fault == "mask":
            monkeypatch.setattr(export.batches, "teacher_example", altered_mask)
        elif fault == "prefix":
            record["generations"][0]["teacher"] = {}
        elif fault == "panel":
            grade["panel_sha256"] = "wrong"
        elif fault == "suffix":
            answer = "different teacher response"
            record["generations"][start]["final_response"] = answer
            row = _example(read_json(first["protocol"]), answer, export.batches.tokenizer_for("stub"))
            write_json(Path(first["protocol"]).with_name("response-tokens.json"), row["tokens"])
        elif fault == "prior-test":
            record["turns"][0]["actions"] = [{"action": "test"}]
        elif fault == "rebuild":
            first["context"]["retained_exchange_ids"] = []
        elif fault == "patch":
            record["tests"][0]["patch_sha256"] = record["selection"]["patch_sha256"] = grade[
                "patch_sha256"
            ] = "other"
        elif fault == "outcomes":
            grade["objective"] = {"recovered": 0}

    with pytest.raises(ValueError):
        collect("example", FIRST, alter_correction=alter)
    assert not (tmp_path / "lesson-example/matched").exists()
