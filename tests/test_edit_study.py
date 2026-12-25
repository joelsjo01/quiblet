"""Verify supervision boundaries, paired starts and the independent success rule."""

from itertools import permutations

import pytest

from quiblet import edit_program, investigator as gen, overnight
from quiblet.learning import plan
from quiblet.workspace_tools import team_tools
from tools.edit_study import data, design, runner


def test_teaching_uses_the_registered_workspace_before_starting_jobs():
    cases = {"cases": [dict(id="fixture", split="train")]}
    config = dict(edit_study=True, learning_offline=True)
    job = dict(kind="teach", id="lesson", case="fixture")

    def check(teacher, **overrides):
        study = {"jobs": [dict(job, teacher=teacher)]}
        plan._validate_jobs(study, cases, config=dict(config, **overrides))

    inline = dict(provider="scripted", actions=[dict(action="test", code="pass")])
    check(inline)
    with pytest.raises(ValueError):
        check(inline, edit_study=False)
    with pytest.raises(ValueError):
        check(dict(provider="scripted", actions=[dict(action="test", strategy="method.py")]))
    with pytest.raises(ValueError, match="scripted teaching only"):
        check(dict(provider="openai"))


def test_named_output_rejects_aliases_and_unregistered_artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr(design, "ROOT", tmp_path.resolve())
    monkeypatch.setattr(design, "preflight", lambda: dict(config={}))
    root = design.output("repeat-1")
    root.mkdir(parents=True)
    evidence = root / "report.json"
    evidence.write_text("preserve")
    with pytest.raises(ValueError, match="Expected new output"):
        runner.run("repeat-1")
    assert evidence.read_text() == "preserve" and not (root / "LOCK").exists()
    design.output("alias").symlink_to(root)
    with pytest.raises(ValueError, match="alias"):
        runner.run("alias")
    with pytest.raises(ValueError, match="study name"):
        runner.run("x/../../outside")


def test_fresh_matched_starts_and_lesson_separation():
    jobs = design.jobs()
    assert [j["kind"] for j in jobs] == ["teach"] * 6 + ["sft"] + ["evaluate"] * 18
    trials = jobs[7:]
    assert {j["case"] for j in jobs[:6]}.isdisjoint(j["case"] for j in trials)
    triplets = [trials[i : i + 3] for i in range(0, 18, 3)]
    assert {tuple(j["arm"] for j in group) for group in triplets} == set(permutations(design.ARMS))
    for group in triplets:
        assert len({(j["case"], j["seed"]) for j in group}) == 1
    for case in design.inputs.CASE_IDS:
        assert len({j["seed"] for j in trials if j["case"] == case}) == 2
    assert len({j["seed"] for j in trials}) == 6


def test_workspace_comparison_holds_investigator_fixed_and_rotates_order():
    original = dict(gen.read(overnight.COLD_CONFIG), learning_offline=True, repair_assignment=True)
    cfg = design.config(original)
    variants = design.workspaces(cfg)
    assert cfg == variants["six"]
    assert "edit_probe" not in variants["current"] and "edit_tests" not in variants["current"]
    assert variants["inspect"] == dict(variants["current"], edit_probe=True)
    assert variants["six"] == dict(variants["inspect"], edit_tests=6)
    assert [edit_program.limit(c) for c in variants.values()] == [4, 4, 6]
    assert team_tools(config=variants["inspect"]) == team_tools(config=variants["six"])
    trials = design.workspace_jobs()
    assert len(trials) == 18 and all(j["kind"] == "evaluate" for j in trials)
    assert {j["seed"] for j in trials}.isdisjoint(j["seed"] for j in design.jobs() if "seed" in j)
    groups = [trials[i : i + 3] for i in range(0, 18, 3)]
    assert {tuple(j["arm"] for j in group) for group in groups} == set(permutations(variants))
    assert all(len({(j["case"], j["seed"]) for j in group}) == 1 for group in groups)
    for name in design.inputs.CASE_IDS:
        assert len({j["seed"] for j in trials if j["case"] == name}) == 2


def _row(turn, length=4):
    tokens = [248058] + [1] * (length - 3) + [248059, 248046]
    return dict(turn=turn, tokens=tokens, mask=[True] * length)


def test_weight_per_case_and_complete_native_targets():
    groups = [[_row(0), _row(1, 16)], [_row(0)]]
    assert [r["weight"] for r in data._balance(groups)] == pytest.approx([1 / 6, 1 / 3, 1 / 2])
    groups[0][0]["mask"][0] = False
    with pytest.raises(ValueError, match="complete direct-mode"):
        data._balance(groups)


def test_mask_only_deliberate_mistake_and_verify_real_error(tmp_path, monkeypatch):
    job = next(j for j in design.jobs() if j.get("initial_error"))
    actions = job["teacher"]["actions"]
    path = tmp_path / "stderr"
    path.write_text(job["initial_error"])
    log = dict(path=str(path), sha256=gen.sha(path))
    tests = [
        dict(valid=False, execution=dict(status="execution_error", stderr=log)),
        *[dict(valid=True, validation=dict(empty=False), patch_sha256=h) for h in ("a", "b")],
    ]
    turns = [dict(actions=[a], observations=[{"valid": i != 0}]) for i, a in enumerate(actions)]
    record = dict(tests=tests, turns=turns)
    attempt = dict(grade=dict(success=True, test=2))
    monkeypatch.setattr(data, "_check_script", lambda *args: None)
    rows = [_row(i) for i in range(1, len(turns))]
    monkeypatch.setattr(data.batches, "supervised", lambda *_: (rows, []))
    assert data._admit(job, attempt, record, None) == (rows, "admitted")
    tests[1]["patch_sha256"] = "b"
    assert data._admit(job, attempt, record, None) == ([], "unusable_comparison")
    path.write_text("unrelated failure")
    log["sha256"] = gen.sha(path)
    with pytest.raises(ValueError, match="Unexpected error"):
        data._admit(job, attempt, record, None)


def test_single_submission_cannot_substitute_for_earlier_choice(monkeypatch):
    jobs = design.jobs()[:6]
    lessons = [(j, dict(grade_sha256="hash", grade=j["teacher"]["actions"][-1]), {}) for j in jobs]
    monkeypatch.setattr(data, "_admit", lambda *_: ([_row(0)], "admitted"))
    assert data.assemble(lessons, None)[1]["decisions"] == 6
    with pytest.raises(ValueError, match="Insufficient contrasting"):
        data.assemble([lessons[i] for i in (1, 2, 4, 5)], None)


def test_replication_is_separate_from_winning_against_both_controls(monkeypatch):
    trials = design.jobs()[7:]
    first, second, third = design.inputs.CASE_IDS
    controls = {
        c: dict(public_candidates=[dict(success=c != third)] * 5, arms=dict(blend=dict(success=c != third)))
        for c in (first, second, third)
    }
    results = {}
    for j in trials:
        passed = (
            j["arm"] in {"base", "mlp"} and j["case"] != third or (j["arm"] == "query" and j["seed"] < 640)
        )
        results[j["id"]] = dict(grade=dict(success=passed))
    monkeypatch.setattr(runner, "compare_attempts", lambda *args, **kwargs: {})
    report = runner._summary(trials, results, controls)
    assert report["candidates_for_development"] == ["base", "mlp"]
    assert report["against_frozen"] == dict(mlp=dict(wins=0, losses=0), query=dict(wins=1, losses=2))
    assert report["successes_where_selected_blend_failed"]["query"] == {third: [633]}
