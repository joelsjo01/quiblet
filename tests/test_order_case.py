"""Both regressions must be real and both repairs must pass independently."""

import pytest

from quiblet.learning.assessment import endpoint_checks, score_outcomes
from tools import catalog_study, order_case as study


def _scores(missing=None, unfixed=None, broken=None):
    rows = []
    for task, count in study.questions.SIZES.items():
        for i in range(count):
            key = f"{task}-{i}"
            updated = task not in ("literal", "year") or task == missing or i < count // 4
            rows.append(
                dict(
                    id=key,
                    family=key,
                    behavior=task,
                    reference=task != "normalize",
                    updated=updated and task != broken,
                    proposed=updated if task == unfixed else True,
                )
            )
    return score_outcomes(rows, study.CONTRACT, max_stable_damage=catalog_study.STABLE_LIMIT)


def test_complete_repair_earns_full_reward():
    good = _scores()
    assert good["success"] and good["reward"] == 1


@pytest.mark.parametrize("task", ["literal", "year"])
def test_one_gain_requires_two_separate_losses_and_recoveries(task):
    absent = _scores(missing=task)
    assert endpoint_checks(absent["checks"])[task + "/regression"] == "fail"
    assert absent["reward"] is None
    partial = _scores(unfixed=task)
    assert partial["checks"][task + "/recovery"] == "fail"
    assert not partial["success"] and 0 < partial["reward"] < 0.5


@pytest.mark.parametrize("task", ["iso", "lookup"])
def test_guards_gate_before_control_selection(task):
    score = _scores(broken=task)
    assert endpoint_checks(score["checks"])[task + "/baseline_guard"] == "fail"
    assert score["reward"] is None
