import pytest

from learning_fixture import training_plan
from quiblet import investigator as gen
from quiblet.cases import digest, read_json
from quiblet.learning import study
from quiblet.learning.cases import get_case
from quiblet.learning.comparison import _require_endpoint, compare_controls


def test_controls_use_real_nonempty_patch_and_select_before_assessment(tmp_path):
    case = get_case(training_plan(tmp_path), "fixture")
    out = tmp_path / "controls"
    with pytest.raises(ValueError, match="distinct"):
        compare_controls(case, out, [0.5, 0.5])
    report = compare_controls(case, out, [0.5])
    assert report["selection_sha256"] == digest(out / "selection.json")
    assert read_json(out / "candidate-0/public.json")["patch"]["empty"] is False
    result = report["results"]
    assert result["unchanged"]["unchanged"] and not result["rollback"]["unchanged"]
    assert result["unchanged"]["reward"] == result["rollback"]["reward"] == 0.0
    assert result["unchanged"]["families"]["R"] == result["rollback"]["families"]["G"] == 0.0
    assert result["unchanged"]["families"]["G"] == result["rollback"]["families"]["R"] == 1.0
    assert result["unchanged"]["objective"]["R"] == result["rollback"]["objective"]["G"] == 0.0
    assert result["unchanged"]["objective"]["G"] == result["rollback"]["objective"]["R"] == 1.0
    assert result["blend"]["reference_fraction"] == 0.5
    assert read_json(out / "controls.json") == report


@pytest.mark.parametrize("change", [{"tokens": [2]}, {"finish": "length"}])
def test_generation_disagreement_invalidates_controls_even_when_grade_matches(change):
    original = {"tokens": [1], "answer": "", "finish": "stop", "grade": {"correct": False}}
    proposed = {**original, **change}
    with pytest.raises(ValueError, match="calibration"):
        _require_endpoint(
            {"generated_questions": 1, "answers": {"q": {"reference": original, "proposed": proposed}}},
            "reference",
        )


def _start(case, seed, success):
    return {
        "case_id": case,
        "arm_seed": seed,
        "split": "development",
        "kind": "natural",
        "actor": "student",
        "start_turn": 0,
        "assisted": False,
        "policy_sha256": "p",
        "case_sha256": case,
        "panel_sha256": case,
        "lineage": case,
        "family": case,
        "mechanism": case,
        "config_sha256": "cfg",
        "model_sha256": "model",
        "sources_sha256": "src",
        "max_turns": 5,
        "wall_seconds": 200,
        "first_prompt_sha256": case,
        "success": success,
        "submitted": success,
        "replayed": success,
        "status": "graded" if success else "failed",
        "families": {
            "R": 0.65,
            "G": 1.0,
            "D": 0.0,
            "recovered": 13,
            "retained": 12,
            "damaged": 0,
            "newly_wrong": 0,
        },
        "tests": 1,
        "turns": 5,
        "output_tokens": 15,
        "paid_eur": 0,
        "paid_usd": 0,
        "investigation_seconds": 70,
        "assessment_seconds": 12,
    }


def test_compare_unaided_starts_costs_and_failures():
    from quiblet.learning.evaluation import compare_attempts

    frozen = [_start("a", 1, False), _start("a", 2, False), _start("b", 1, False)]
    trained = [
        {**_start("a", 1, True), "policy_sha256": "q"},
        {**frozen[1], "policy_sha256": "q", "status": "infra_error"},
        {**frozen[2], "policy_sha256": "q"},
    ]

    def compare(other):
        return compare_attempts({"frozen": frozen, "rl": other}, baseline="frozen")["strata"]["natural"]

    report = compare(trained)
    assert report["arms"]["rl"]["statuses"] == {"graded": 1, "infra_error": 1, "failed": 1}
    assert report["arms"]["rl"]["success_rate"] == 1 / 3
    assert report["arms"]["rl"]["totals"]["investigation_seconds"] == 210
    assert report["arms"]["rl"]["graded_repair_means"]["R"] == 0.65
    assert report["arms"]["rl"]["graded_objective_means"]["R"] is None
    assert report["arms"]["frozen"]["graded_repair_means"]["R"] is None
    assert report["paired"]["rl"]["case_mean_difference"] == 0.25
    assert report["paired"]["rl"]["leave_one_group_out_range"] == [0.0, 0.5]
    targeted = {**trained[0]["families"], "R": 0.9, "recovered": 9}
    measured = compare([{**trained[0], "objective": targeted}, *trained[1:]])["arms"]["rl"]
    assert measured["graded_objective_means"]["R"] == 0.9
    assert measured["graded_repair_means"]["R"] == 0.65
    for replacement in (
        {"assisted": True},
        {"wall_seconds": 150},
        {"panel_sha256": "new"},
        {"arm_seed": 2},
        {"start_turn": 1},
        {"first_prompt_sha256": "different"},
    ):
        with pytest.raises(ValueError):
            compare([{**trained[0], **replacement}, *trained[1:]])
    with pytest.raises(ValueError, match="coverage"):
        compare(trained[:2])


def test_frozen_attempt_is_reused_once_at_full_cost_with_a_matched_opening(monkeypatch, tmp_path):
    runner = study.Study.__new__(study.Study)
    runner.base = {"sha256": "a"}
    runner.root = tmp_path
    runner.results = {"base": {"policy": runner.base}, "fit": {"policy": {"sha256": "b"}}}
    calls = []
    opening = "shared"

    def attempt(directory, case, seed, *, policy, split):
        assert split == "development"
        calls.append(policy["sha256"])
        session = directory / "session/session.json"
        session.parent.mkdir(parents=True, exist_ok=True)
        gen.write(session, {"policy": policy})
        record = dict(
            _start(case, seed, False),
            policy_sha256=policy["sha256"],
            first_prompt_sha256=opening,
            session_sha256=gen.sha(session),
            tests=0,
        )
        (directory / "grade").mkdir(exist_ok=True)
        gen.write(directory / "grade/assessment.json", record)
        return {"grade": record}

    monkeypatch.setattr(runner, "attempt", attempt)
    first = {"kind": "evaluate", "policies": ["base"], "case": "dev", "seed": 3}
    runner.results["early"] = runner.dispatch(first, tmp_path / "jobs/early")
    assert runner.results["early"]["comparison"] is None
    later = {**first, "policies": ["fit", "base"], "baseline": "early"}
    report = runner.dispatch(later, tmp_path / "jobs/later")
    assert report["baseline"] == "early"
    assert calls == ["a", "b"]
    assert not (tmp_path / "jobs/later/base").exists()
    assert report["comparison"]["strata"]["natural"]["arms"]["base"]["totals"]["investigation_seconds"] == 70
    opening = "different"
    with pytest.raises(ValueError, match="first_prompt_sha256"):
        runner.dispatch(later, tmp_path / "jobs/changed")
    gen.write(tmp_path / "jobs/early/base/session/session.json", {})
    with pytest.raises(ValueError, match="Frozen baseline"):
        runner.dispatch(later, tmp_path / "jobs/tampered")
    assert calls == ["a", "b", "b"]
