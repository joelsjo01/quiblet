import pytest

from learning_fixture import training_plan
from quiblet.cases import digest, read_json
from quiblet.learning.cases import get_case
from quiblet.learning.comparison import _require_endpoint, compare_controls


def test_controls_use_real_nonempty_patch_and_select_before_assessment(tmp_path):
    case = get_case(training_plan(tmp_path), "fixture")
    out = tmp_path / "controls"
    with pytest.raises(ValueError, match="distinct"):
        compare_controls(case, out, [0.5, 0.5])
    report = compare_controls(case, out, [.5])
    assert report["selection_sha256"] == digest(out / "selection.json")
    assert read_json(out / "candidate-0/public.json")["patch"]["empty"] is False
    result = report["results"]
    assert result["unchanged"]["unchanged"] and not result["rollback"]["unchanged"]
    assert result["unchanged"]["reward"] == result["rollback"]["reward"] == 0.
    assert result["unchanged"]["families"]["R"] == result["rollback"]["families"]["G"] == 0.
    assert result["unchanged"]["families"]["G"] == result["rollback"]["families"]["R"] == 1.
    assert result["unchanged"]["objective"]["R"] == result["rollback"]["objective"]["G"] == 0.
    assert result["unchanged"]["objective"]["G"] == result["rollback"]["objective"]["R"] == 1.
    assert result["blend"]["reference_fraction"] == .5
    assert read_json(out / "controls.json") == report


@pytest.mark.parametrize("change", [{"tokens": [2]}, {"finish": "length"}])
def test_generation_disagreement_invalidates_controls_even_when_grade_matches(change):
    original = {"tokens": [1], "answer": "", "finish": "stop", "grade": {"correct": False}}
    proposed = {**original, **change}
    with pytest.raises(ValueError, match="calibration"):
        _require_endpoint({"generated_questions": 1, "answers": {"q": {"reference": original,
                                                                       "proposed": proposed}}}, "reference")


def test_compare_unaided_starts_costs_and_failures():
    from quiblet.learning.evaluation import compare_attempts

    def start(case, seed, success):
        return {"case_id": case, "arm_seed": seed, "split": "development", "kind": "natural",
                "actor": "student", "start_turn": 0, "assisted": False, "policy_sha256": "p",
                "case_sha256": case, "panel_sha256": case, "lineage": case, "family": case, "mechanism": case,
                "config_sha256": "cfg", "model_sha256": "model", "sources_sha256": "src", "max_turns": 5,
                "wall_seconds": 200, "first_prompt_sha256": case, "success": success,
                "submitted": success, "replayed": success, "status": "graded" if success else "failed",
                "families": {"R": .65, "G": 1., "D": 0., "recovered": 13, "retained": 12, "damaged": 0, "newly_wrong": 0},
                "tests": 1, "turns": 5, "output_tokens": 15, "paid_eur": 0, "paid_usd": 0,
                "investigation_seconds": 70, "assessment_seconds": 12}
    frozen = [start("a", 1, False), start("a", 2, False), start("b", 1, False)]
    trained = [{**start("a", 1, True), "policy_sha256": "q"},
               {**frozen[1], "policy_sha256": "q", "status": "infra_error"},
               {**frozen[2], "policy_sha256": "q"}]

    def compare(other):
        return compare_attempts({"frozen": frozen, "rl": other}, baseline="frozen")["strata"]["natural"]
    report = compare(trained)
    assert report["arms"]["rl"]["statuses"] == {"graded": 1, "infra_error": 1, "failed": 1}
    assert report["arms"]["rl"]["success_rate"] == 1 / 3
    assert report["arms"]["rl"]["totals"]["investigation_seconds"] == 210
    assert report["arms"]["rl"]["graded_repair_means"]["R"] == .65
    assert report["arms"]["rl"]["graded_objective_means"]["R"] is None
    assert report["arms"]["frozen"]["graded_repair_means"]["R"] is None
    assert report["paired"]["rl"]["case_mean_difference"] == .25
    assert report["paired"]["rl"]["leave_one_group_out_range"] == [0., .5]
    targeted = {**trained[0]["families"], "R": .9, "recovered": 9}
    measured = compare([{**trained[0], "objective": targeted}, *trained[1:]])["arms"]["rl"]
    assert measured["graded_objective_means"]["R"] == .9
    assert measured["graded_repair_means"]["R"] == .65
    for replacement in ({"assisted": True}, {"wall_seconds": 150}, {"panel_sha256": "new"},
                        {"arm_seed": 2}, {"start_turn": 1}, {"first_prompt_sha256": "different"}):
        with pytest.raises(ValueError):
            compare([{**trained[0], **replacement}, *trained[1:]])
    with pytest.raises(ValueError, match="coverage"):
        compare(trained[:2])
