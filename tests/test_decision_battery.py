"""Public-only diagnostic comparisons. No checkpoint or measured run required."""

from collections import Counter

import pytest

from quiblet_fixtures.decisions import build, trial
from tools import decision_battery as battery


def test_comparison_inputs_only_include_summed_public_counts():
    prompts, labels, omitted = build(
        low=trial(7, 0.5, True),
        high=trial(8, 0.8, True),
        failed=trial(10, 0.9, False, damage=1),
        uncertain=trial(4, 0.3, False, status="inconclusive"),
    )
    assert not omitted and len(prompts) == len(labels) == 12
    assert Counter(row["group"] for row in labels.values()) == {
        "one_pass": 8,
        "both_pass": 2,
        "neither_passes": 2,
    }
    for key, view in prompts.items():
        assert len(key) == 64 and set(view) == {"A", "B"}
        for summary in view.values():
            assert set(summary) == {"recovered", "gains_kept", "stable_broken"}
            assert all(len(counts) == 2 and counts[1] == 10 for counts in summary.values())
        row = labels[key]
        first, second = row["programs"]
        (other,) = [k for k, item in labels.items() if item["programs"] == [second, first]]
        assert prompts[other] == {"A": view["B"], "B": view["A"]}
        assert labels[other]["pair"] == row["pair"]
        expected = "high" if "high" in row["programs"] else "low" if "low" in row["programs"] else None
        assert row["target"] == ("continue" if not expected else "A" if expected == first else "B")
    baselines = battery.analyze(prompts, labels, omitted)["baselines"]
    assert baselines["guarded_majority"]["pairs_correct_both_orders"] == 6
    assert baselines["always_first"]["pairs_correct_both_orders"] == 0
    assert baselines["always_continue"]["correct"] == 2
    assert baselines["host_raw_total"]["correct"] < 12


def test_ties_and_unobservable_conflicts_are_omitted_both_ways():
    prompts, labels, omitted = build(a=trial(7, 0.6, True), b=trial(8, 0.6, True))
    assert not prompts and not labels and [r["reason"] for r in omitted] == ["tied_passes"]
    prompts, labels, omitted = build(a=trial(8, 0.8, True), b=trial(8, 0.2, False))
    assert not prompts and not labels and len(omitted) == 2
    assert all(r["reason"] == "conflicting_observations" for r in omitted)


@pytest.mark.parametrize(
    "changes",
    [
        {"total_recovered": 11},
        {"damaged": -1},
        {"status": "inconclusive"},
        {"stable": 9},
        {"utility": float("nan")},
        {"success": 1},
        {"total_retained": True},
    ],
)
def test_invalid_public_evidence_rejected(changes):
    with pytest.raises(ValueError):
        build(a=dict(trial(8, 0.8, True), **changes), b=trial(7, 0.7, True))


def test_scoring_requires_exact_coverage():
    _, labels, _ = build(a=trial(7, 0.6, True), b=trial(8, 0.7, True))
    with pytest.raises(ValueError):
        battery.score(labels, {})
    with pytest.raises(ValueError):
        battery.score(labels, {key: "skip" for key in labels})
