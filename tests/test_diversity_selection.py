import json
from pathlib import Path

import pytest

from quiblet.cases import publish_json, read_json
from quiblet_fixtures.portfolio import data, pool
from tools import diverse_selection as selection, diversity_portfolio as portfolio


def trial(name, success=True, rank=0.7, total=100, recovery=20, keep=30, broken=1):
    return dict(
        patch_sha256=name,
        method=name,
        rank=[success, rank],
        outcome=dict(
            status="graded",
            success=success,
            items=dict(
                proposed=total,
                recovered=recovery,
                lost=25,
                gains=32,
                retained=keep,
                stable=60,
                damaged=broken,
            ),
        ),
    )


def test_require_real_observable_choice():
    winner = trial("best")
    for row in (
        trial("dominated", rank=0.6, broken=0),
        trial("tied", keep=12),
        trial("best", rank=0.4, recovery=12),
        trial("identical", rank=0.4),
    ):
        assert selection.contrast([winner, row]) is None
    other = trial("unsafe", success=False, rank=0.0, total=104, recovery=25, keep=26)
    runner = trial("other", rank=0.68, keep=29)
    assert selection.contrast([winner, other, runner]) == (winner, other)
    assert selection.contrast([runner, winner]) == (winner, runner)
    assert selection.contrast([other]) is None
    other["outcome"]["status"] = "inconclusive"
    assert selection.contrast([other, winner]) is None
    bad = trial("other", rank=0.6, keep=18)
    bad["outcome"]["items"]["stable"] = 71
    with pytest.raises(ValueError):
        selection.contrast([winner, bad])


def test_note_projects_only_observed_counts():
    row = trial("secret", rank=0.385, keep=18)
    note = selection._note([row, trial("unsafe")])
    assert note["action"] == "remember"
    assert "20/25" in note["note"] and "18/32" in note["note"]
    assert all(x not in note["note"] for x in ("secret", "unsafe", ".385", "graded"))


def test_ties_have_no_fake_stable_members_and_singleton_does_not_vote():
    _, x = data()
    x["train-00"]["has_choice"] = False
    x["train-01"]["has_choice"] = False
    result = portfolio.select(x)
    best = result["scenarios"]["balanced"]
    assert best["tied"] > 1 and len(best["mandatory"]) < 12
    assert best["metrics"]["position_imbalance"] == 10
    assert "train-00" in best["mandatory"]
    assert result == portfolio.select(dict(reversed(list(x.items()))))


def test_a_historical_case_can_lose_to_a_fresh_one():
    _, x = data()
    x["train-00"].update(content="format")
    x["train-12"].update(content="substantive", winner="margin", both_pass=True, kind="constructed")
    result = portfolio.select(x)
    assert "train-00" not in result["scenarios"]["balanced"]["ids"]
    assert "train-12" not in result["scenarios"]["natural"]["ids"]
    assert len(result["common"]) < 12
    for r in x.values():
        r["kind"] = "constructed"
    with pytest.raises(ValueError, match="concentration"):
        portfolio.select(x)


def test_equal_weight_by_case_no_rl(tmp_path):
    source, output = tmp_path / "pool", tmp_path / "selected"
    registry, x = pool(source)
    result = portfolio.export(source, output, registry, x)
    assert result["eligible_for_rl"] is False
    assert len(read_json(output / "registry.json")["cases"]) == 12
    for arm in ("clean", "correction"):
        rows = list(map(json.loads, (output / f"{arm}.jsonl").read_text().splitlines()))
        for key in {r["case"] for r in rows}:
            assert sum(r["weight"] for r in rows if r["case"] == key) == pytest.approx(1 / 12)
    source = tmp_path / "changed"
    registry, x = pool(source, True)
    with pytest.raises(ValueError, match="actions differ"):
        portfolio.export(source, tmp_path / "bad", registry, x)
    x["train-00"]["case_sha256"] = "changed"
    with pytest.raises(ValueError, match="identities"):
        portfolio.export(source, tmp_path / "shift", registry, x)


def test_native_teacher_actions_from_public_comparison(tmp_path, monkeypatch):
    from quiblet.learning.teacher import make_teacher
    from tools.expansion_lessons import _selection

    controls = tmp_path / "controls"
    controls.mkdir()
    publish_json(controls / "selection.json", {})
    entry = dict(directory=str(tmp_path / "training"), split="train")
    blends = [dict(index=i, reference_fraction=f) for i, f in enumerate((0.25, 0.5, 0.75), 2)]
    monkeypatch.setattr(selection, "_public_inputs", lambda e, c: ({"bundle": "public"}, {}, blends))
    monkeypatch.setattr(selection.causal_lab, "ResearchCase", lambda p: None)

    def simulate(private, rules, pair, out, method, program, b):
        folder = out / Path(program[0]).stem
        folder.mkdir()
        t = trial(method, success=not b, rank=0 if b else 1, keep=26 if b else 30)
        t.update(strategy=program[0], source_sha256="hash", reference_fraction=b and b["reference_fraction"])
        return t

    monkeypatch.setattr(selection, "_trial", simulate)
    for i, method in enumerate(sorted(selection.EXTRA)):
        recipe = dict(first=i % 2 == 0, alternatives=[method])
        actions = selection.select(entry, controls, tmp_path / str(i), recipe)
        make_teacher(dict(provider="scripted", actions=actions), tmp_path)
        assert _selection(actions) == i % 2
        assert actions[-3]["action"] == "remember"
        assert actions[0]["code"] == selection.INSPECT
        compile(actions[0]["code"], "<inspect>", "exec")
        assert "test-id" not in str(actions)


def test_method_vote_excludes_relatives_and_ties():
    first = dict(
        has_choice=True,
        shown=["blend", "margin"],
        winner="margin",
        selected=1,
        totals=[12, 10],
        damaged=[5, 0],
        lineage="a",
    )
    assert portfolio.shortcuts([first, first]).get("method_vote_attempts", 0) == 0
    report = portfolio.shortcuts([first, dict(first, lineage="b")])
    assert report["method_vote_correct"] == report["safer_winner"] == 2
