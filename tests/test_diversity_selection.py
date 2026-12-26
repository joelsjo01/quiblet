from pathlib import Path

import pytest

from quiblet.cases import publish_json
from tools import diverse_selection as selection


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


def test_native_teacher_actions_from_public_comparison(tmp_path, monkeypatch):
    from quiblet.learning.teacher import make_teacher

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
        assert actions[-2] == {"action": "finish", "test": i % 2}
        assert actions[-3]["action"] == "remember"
        assert actions[0]["code"] == selection.INSPECT
        compile(actions[0]["code"], "<inspect>", "exec")
        assert "test-id" not in str(actions)
