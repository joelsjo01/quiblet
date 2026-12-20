"""No inference. Use synthetic public-only pilot outputs to test the audit boundary."""

from types import SimpleNamespace

import pytest

from quiblet.cases import digest, read_json, write_json
from quiblet.supervision import fingerprint
from tools import diversity_pilot as pilot, diversity_regrade as regrade


def test_reject_ambiguous_tasks_and_nondiscovery_indices():
    provider = SimpleNamespace(PILOTS={"x": ["t"]})
    assert pilot._validate("x", provider, None, 480, 96) == ["t"]
    for tasks, start in (([], 0), (["x", "x"], 0), (["x"], 24), (["x"], 432), (["x"], False)):
        with pytest.raises(ValueError):
            pilot._validate("x", provider, tasks, start, 96)
    with pytest.raises(ValueError, match="--tasks"):
        pilot._validate("x", object(), None, 0, 96)


def test_pilot_rejects_duplicate_or_mismatched_token_inputs():
    questions = SimpleNamespace(example=lambda slug, task, i: (str(i), {"number": i}))
    one = SimpleNamespace(apply_chat_template=lambda messages, **kwargs: [1])
    two = SimpleNamespace(apply_chat_template=lambda messages, **kwargs: [2])
    for tokens in ((one, one), (one, two)):
        with pytest.raises(ValueError, match="incompatible"):
            pilot._inputs("x", questions, ["t"], 0, tokens)


def _fake(folder, pinned=True):
    rows = [
        dict(
            id=f"task-a-{i}",
            family=f"task-a-{i}",
            pack="pilot",
            task="task-a",
            split="development",
            tokens=[i],
        )
        for i in range(24)
    ]
    items = {r["id"]: dict(prompt=r["id"], expected={"equation": [39, "*", 9], "result": 351}) for r in rows}
    write_json(folder / "pilot.json", dict(rows=rows, questions=items))
    manifest = dict(
        discovery=True,
        receipts=dict.fromkeys(pilot.ROLES, "source"),
        grader="historical",
        profile={"packs": {"pilot": dict(max_tokens=3, require_stop=True)}},
    )
    if pinned:
        manifest.update(version=2, start=0, tasks=["task-a"], inputs_sha256=digest(folder / "pilot.json"))
    write_json(folder / "manifest.json", manifest)
    raw = {}
    for role in pilot.ROLES:
        hashes = {}
        for i, row in enumerate(rows):
            stopped = i != 3
            # One conversion in each direction and one capped true-looking answer.
            first = ["352", "351", "bad"] if role == "original" else ["351", "352", "bad"]
            text = first[i] if i < 3 else "39 × 9 = 351"
            record = dict(
                row,
                role=role,
                answer=text,
                prompt_tokens=1,
                tokens=[1] if stopped else [1, 2, 3],
                finish="stop" if stopped else "length",
            )
            path = pilot.io.answerfile(folder, role, row)
            write_json(path, record)
            hashes[row["id"]] = digest(path)
        raw[role] = dict(counts={"task-a": 1}, clips={"task-a": 1})
        if pinned:
            raw[role]["answers_sha256"] = fingerprint(hashes)
    write_json(folder / "results.json", raw)


def test_review_public_blocks_pairs_and_skip_incomplete_jobs(tmp_path):
    folder = tmp_path / "wave/0/model"
    _fake(folder)
    write_json(tmp_path / "unfinished/pilot.json", {})
    report = regrade.review(tmp_path)
    assert report["skipped"] == {"unfinished": ["manifest.json", "results.json"]}
    task = report["pilots"]["wave/0/model"]["tasks"]["task-a"]
    assert task["original"] == task["updated"] == dict(raw=1, correct=21, valid_wrong=1, invalid=1, clips=1)
    assert task["paired"] == dict(
        gained=1, lost=1, both=20, neither=2, gained_from_valid_wrong=1, lost_to_valid_wrong=1
    )
    output = tmp_path / "review.json"
    regrade.save(output, report)
    _fake(tmp_path / "legacy", pinned=False)
    updated = regrade.review(tmp_path)
    regrade.save(output, updated)
    assert not read_json(output)["pilots"]["legacy"]["pinned"]
    with pytest.raises(ValueError, match="Previously reviewed evidence"):
        regrade.save(output, report)


def test_reject_mismatched_completions_or_edited_text(tmp_path):
    _fake(tmp_path)
    path = pilot.io.answerfile(tmp_path, "original", {"id": "task-a-3"})
    original = read_json(path)
    write_json(path, dict(original, finish="stop"))
    with pytest.raises(ValueError, match="Answer does not match"):
        regrade.audit(tmp_path)
    write_json(path, dict(original, answer="changed"))
    with pytest.raises(ValueError, match="Pilot answers changed"):
        regrade.audit(tmp_path)


def test_reject_edited_questions_and_non_discovery_data(tmp_path):
    _fake(tmp_path)
    path = tmp_path / "pilot.json"
    data = read_json(path)
    data["rows"][0]["split"] = "heldout"
    write_json(path, data)
    with pytest.raises(ValueError, match="questions changed"):
        regrade.audit(tmp_path)
    with pytest.raises(ValueError, match="Malformed discovery rows"):
        regrade._questions(data, {})
    manifest = tmp_path / "manifest.json"
    write_json(manifest, dict(read_json(manifest), discovery=False))
    with pytest.raises(ValueError, match="Only public discovery"):
        regrade.audit(tmp_path)
