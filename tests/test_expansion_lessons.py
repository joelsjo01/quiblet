"""Exercise real queue registration, receipts, matched export and balancing without inference."""

import json
from collections import defaultdict

import pytest

from quiblet.cases import digest, read_json
from quiblet.supervision import fingerprint
from quiblet_fixtures.lessons import EARLIER, FIRST, _entry
from tools import expansion_lessons as lessons


def test_joint_weights_and_earlier_selection(tmp_path, collect):
    a, study_a = collect("a")
    b, study_b = collect("b", FIRST)
    output = tmp_path / "all"
    summary = lessons.combine(dict(version=1, cases=[a, b]), [study_b, study_a], output)
    assert summary == read_json(output / "summary.json")
    assert summary["pairs"]["a"]["selected"] == 0
    assert summary["clean"]["labels"] == summary["correction"]["labels"]
    for arm, start in (("clean", 0), ("correction", 4)):
        file = output / (arm + ".jsonl")
        assert digest(file) == summary[arm]["sha256"]
        rows = [json.loads(line) for line in file.read_text().splitlines()]
        assert len(rows) == 8 and min(row["turn"] for row in rows) == start
        mass = defaultdict(float)
        for row in rows:
            mass[row["case"]] += row["weight"]
        assert mass == pytest.approx({fingerprint(a): 0.5, fingerprint(b): 0.5})


@pytest.mark.parametrize("fault", ["test", "skipped", "failed"])
def test_unusable_attempts_preserve_history(tmp_path, collect, fault):
    with pytest.raises(ValueError):
        collect("a", fault=fault)
    path = tmp_path / "lesson-a"
    assert not (path / "matched").exists()
    assert (path / "study/jobs/opening/result.json").exists()
    assert (path / "study/jobs/demo").exists() == (fault == "failed")


@pytest.mark.parametrize(
    "actions",
    [[], FIRST[:2], FIRST[:2] + [dict(action="finish", test=1)], EARLIER[:4] * 2 + FIRST[-2:], FIRST * 2],
)
def test_invalid_script_before_sampling(actions):
    with pytest.raises(ValueError):
        lessons._selection(actions)


def test_no_cherry_picking_or_tampered_studies(tmp_path, collect):
    a, study = collect("a")
    b, other = collect("b", fault="script")
    output = tmp_path / "all"
    registry = dict(version=1, cases=[a, b])
    with pytest.raises(ValueError, match="All registered"):
        lessons.combine(registry, [study], output)
    with pytest.raises(ValueError, match="Repeated"):
        lessons.combine(registry, [study, study], output)
    with pytest.raises(ValueError, match="script"):
        lessons.combine(registry, [study, other], output)
    with pytest.raises(ValueError, match="Unregistered"):
        lessons.combine(dict(version=1, cases=[dict(a, panel_sha256="wrong")]), [study], output)
    (study / "jobs/recovery/attempt/grade/assessment.json").write_text("{}")
    with pytest.raises(ValueError, match="altered"):
        lessons.combine(registry, [study], output)
    assert not output.exists()


def test_repeated_training_evidence(tmp_path, collect):
    a = _entry(tmp_path, "a")
    b = dict(_entry(tmp_path, "b"), panel=a["panel"])
    with pytest.raises(ValueError, match="overlapping"):
        lessons.combine(dict(version=1, cases=[a, b]), [], tmp_path / "out")
