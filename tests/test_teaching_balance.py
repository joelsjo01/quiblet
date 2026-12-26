"""Verify the learning weights and matched comparisons after rejection filtering."""

import math
from collections import Counter

import pytest

from tools.teaching.balance import balance, diagnostics


def _row(i, length=4):
    return dict(tokens=[248058, *([i] * (length - 3)), 248059, 248046], mask=[True] * length)


def _entry(k):
    return dict(family=k, lineage=k, mechanism=k)


def test_identical_groupings_discount_once_and_do_not_reward_repeated_support():
    entries = {i: _entry("shared" if i < 4 else "distinct") for i in range(5)}
    groups = {i: [_row(1), _row(2)] for i in entries}
    groups[0].append(_row(1))
    rows = balance(groups, entries)
    weights = [r["weight"] for r in rows]
    assert math.fsum(weights) == pytest.approx(1)
    assert weights[0] == weights[2] == pytest.approx(weights[1] / math.sqrt(2))
    assert sum(weights[:3]) == pytest.approx(sum(weights[3:5]))
    assert sum(weights[-2:]) == pytest.approx(1 / 3)
    assert "weight" not in groups[0][0]
    assert balance({}, {}) == []
    assert balance({0: [_row(1)]}, entries)[0]["weight"] == 1
    with pytest.raises(ValueError, match="complete direct-mode"):
        balance({0: [dict(_row(1), mask=[False] * 4)]}, entries)


@pytest.mark.parametrize("sizes", [[1, 200] + [10] * 7, [1] * 8 + [100]])
def test_caps_preserve_total_when_only_one_task_is_large(sizes):
    groups = {i: [dict(_row(j, 900 if j == 0 else 4), key=i) for j in range(n)] for i, n in enumerate(sizes)}
    rows = balance(groups, {i: _entry(i) for i in groups})
    totals = Counter()
    for r in rows:
        assert r["weight"] > 0
        totals[r["key"]] += r["weight"]
    assert len(rows) == sum(sizes) and sum(totals.values()) == pytest.approx(1)
    # When even all case and call allowances together sum to less than one,
    # the smallest common relaxation factor is the reciprocal of that sum.
    factor = 1 / min(1, sum(min(0.15, 0.03 * n) for n in sizes))
    assert max(totals.values()) <= 0.15 * factor + 1e-12
    assert max(r["weight"] for r in rows) <= 0.03 * factor + 1e-12
    assert totals[0] == pytest.approx(0.03 * factor)


def test_diagnostics_measure_winner_changes_actual_loss_and_exclude_rejections():
    entries = {name: _entry("shared") for name in "AB"}
    review, rows = {}, []
    for i, (case, methods, winner) in enumerate(
        [("A", "xy", 0), ("A", "zx", 0), ("B", "xy", 1), ("B", "z", 0)]
    ):
        review[i] = dict(case=case, methods=list(methods), selected=winner, turns=[0, 1], assessment=i)
        rows.extend(
            [
                dict(assessment=i, action="test", method=methods[winner], weight=0.15, scenario="open"),
                dict(assessment=i, action="finish", choice_fraction=1 / 25, weight=0.10, scenario="open"),
            ]
        )
    review[4] = dict(case="B", methods=["x", "z"], selected=0, status="rejected")
    report = diagnostics(rows, review, entries)
    assert report["edit_method_weight"] == {"x": 0.15, "y": 0.15, "z": 0.30}
    assert report["family_weight"]["shared"] == pytest.approx(1)
    assert report["action_weight"]["finish"] == pytest.approx(0.4)
    assert report["scenario_weight"]["open"] == pytest.approx(1)
    assert report["choice_token_weight"] == pytest.approx(0.016)
    assert report["multi_test_choice_token_weight"] == pytest.approx(0.012)
    assert report["multi_test_choice_token_weight_by_index"] == pytest.approx({"0": 0.008, "1": 0.004})
    assert report["relative_winners"] == [dict(case="A", method="x")]
    assert report["within_family_flips"] == [
        dict(family="shared", methods=["x", "y"], winners=[["A"], ["B"]])
    ]
    assert report["family_method_shortcut"] == dict(eligible=3, expected_correct=2, ties=0)
    # Equal selection rates give half credit per two-way choice. A standalone
    # finish never counts as a comparison.
    report = diagnostics(rows[0:2] + rows[4:], {k: v for k, v in review.items() if k != 1}, entries)
    assert report["family_method_shortcut"] == dict(eligible=2, expected_correct=1, ties=2)
    assert diagnostics([], {}, {})["effective_calls"] == 0


def test_execution_failure_is_not_a_measured_choice():
    review = {
        0: dict(
            case="a", methods=["error", "depth"], tests=[None, {}], assessment="a0", turns=[1, 2], selected=1
        )
    }
    finish = dict(assessment="a0", action="finish", weight=1, scenario="recovery", choice_fraction=1 / 25)
    report = diagnostics([finish], review, {"a": _entry("a")})
    assert report["multi_test_choice_token_weight"] == 0
    assert report["family_method_shortcut"]["eligible"] == 0
    review[0].update(methods=["student", "student"], tests=[{}, {}])
    report = diagnostics([finish], review, {"a": _entry("a")})
    assert report["multi_test_choice_token_weight"] == pytest.approx(1 / 25)
    assert report["family_method_shortcut"]["eligible"] == 0
    with pytest.raises(ValueError, match="choice tokens"):
        diagnostics([dict(finish, choice_fraction=0)], review, {"a": _entry("a")})
