"""Verify combined worker inputs against the original teacher journal."""

import json

import pytest

from quiblet.cases import digest, write_json
from quiblet_fixtures import lessons as fixtures
from tools import expansion_lessons
from tools.paired_sft.examples import ARMS, verify_examples


@pytest.fixture
def inputs(tmp_path, collect):
    a, first = collect("a")
    b, second = collect("b", fixtures.FIRST)
    pool, source = tmp_path / "matched", tmp_path / "selected"
    registry = dict(version=1, cases=[a, b])
    summary = expansion_lessons.combine(registry, [first, second], pool)
    write_json(source / "registry.json", registry)
    write_json(source / "summary.json", dict(summary, pool_sha256=digest(pool / "summary.json")))
    jobs = {
        a: dict(items=[json.loads(line) for line in (pool / f"{a}.jsonl").read_text().splitlines()])
        for a in ARMS
    }
    return source, jobs, first


def test_reconstruct_both_arms_with_unequal_lengths(inputs):
    source, jobs, _ = inputs
    choices = verify_examples(source, jobs)
    (choice,) = choices.values()
    assert choice["case"] == "a"
    assert choice["target"] == ord("0") and choice["other"] == ord("1")
    for arm in ARMS:
        rows = jobs[arm]["items"]
        assert len(rows) == 8
        assert {r["weight"] for r in rows} == {1 / 2 / 3, 1 / 2 / 5}


@pytest.mark.parametrize("field", ["weight", "prompt", "tokens", "mask", "turn", "assessment", "generation"])
def test_reject_swapped_or_changed_decision(inputs, field):
    source, jobs, _ = inputs
    row = jobs["correction"]["items"][0]
    changed = {
        "weight": 1 / 8,
        "prompt": jobs["clean"]["items"][0]["prompt"],
        "tokens": row["tokens"][:-1],
        "mask": [True] * len(row["mask"]),
        "turn": 0,
        "assessment": "other",
        "generation": "other",
    }
    row[field] = changed[field]
    with pytest.raises(ValueError, match="correction input"):
        verify_examples(source, jobs)


@pytest.mark.parametrize("file", ["protocol", "generation", "prompt-tokens", "response-tokens"])
def test_reject_changed_source_even_with_intact_export(inputs, file):
    source, jobs, first = inputs
    write_json(first / "jobs/demo/attempt/session/0" / f"{file}.json", {})
    with pytest.raises(ValueError, match=r"teacher|tokens"):
        verify_examples(source, jobs)


@pytest.mark.parametrize("lesson,damage", [("demo", "modified"), ("recovery", "missing"), ("demo", "link")])
def test_archived_source_is_required_for_each_teacher(inputs, lesson, damage):
    source, jobs, first = inputs
    archive = first / "jobs" / lesson / "attempt/session/source.zip"
    if damage == "modified":
        archive.write_bytes(b"changed")
    elif damage == "missing":
        archive.unlink()
    else:
        original = archive.rename(archive.with_suffix(".backup"))
        archive.symlink_to(original)
    with pytest.raises(ValueError, match="source archive"):
        verify_examples(source, jobs)


def test_reject_shared_exporter_and_worker_mask_error(inputs, monkeypatch):
    source, jobs, _ = inputs

    def unmasked(*args):
        example = fixtures._example(*args)
        example["mask"][0] = True
        return example

    for job in jobs.values():
        for row in job["items"]:
            row["mask"][0] = True
    monkeypatch.setattr(expansion_lessons.lesson_export.batches, "teacher_example", unmasked)
    with pytest.raises(ValueError, match="loss mask"):
        verify_examples(source, jobs)


def test_reject_unusable_teacher_decision_even_if_labels_are_intact(inputs, monkeypatch):
    source, jobs, _ = inputs
    monkeypatch.setattr(expansion_lessons.lesson_export.batches, "_usable", lambda turn: False)
    with pytest.raises(ValueError, match="teacher"):
        verify_examples(source, jobs)
