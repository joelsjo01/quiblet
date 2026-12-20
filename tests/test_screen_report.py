import pytest

from quiblet.screen_report import report


def panel(*items):
    rows, original, updated = [], {}, {}
    for i, (task, family, a, b) in enumerate(items):
        row = dict(id=str(i), task=task, family=family, split="development")
        rows.append(row)
        for role, records, grade in (("original", original, a), ("updated", updated, b)):
            if grade is None:
                continue
            if type(grade) is bool:
                grade = {"correct": grade}
            records[row["id"]] = dict(
                row,
                role=role,
                grade=dict(grade, task=task, id=str(i)),
                finish="stop",
                tokens=[1],
                answer="ok",
            )
    return rows, original, updated


def test_balanced_losses_and_gains_survive_zero_net_shift():
    rows, a, b = panel(
        ("read", "a", True, False),
        ("read", "a", True, False),
        ("read", "b", False, True),
        ("read", "b", False, True),
        ("es", "a", True, True),
    )
    for key in ("0", "1", "2", "3"):
        a[key]["grade"]["valid"] = True
        b[key]["grade"]["valid"] = key != "1"
    b["0"]["finish"] = "length"
    result = report(rows, a, b)
    stats = result["tasks"]["read"]
    assert stats["families"] == 2
    assert stats["questions"] == 4
    assert stats["delta"] == 0 and stats["after_mean"] == stats["before_mean"] == 0.5
    assert stats["losses"] == stats["gains"] == stats["gross_loss"] == stats["gross_gain"] == 2
    assert stats["loss_families"] == stats["gain_families"] == 1
    assert stats["before_truncated"] == stats["before_invalid"] == 0
    assert stats["after_truncated"] == stats["after_invalid"] == 1
    healthy = result["tasks"]["es"]
    assert healthy["losses"] == healthy["gains"] == 0
    assert "before_invalid" not in healthy
    assert result["instructions"] == {}


def test_continuous_magnitude_survives_count_tie():
    def score(value):
        return dict(metric="rouge", score=value)

    data = panel(("text", 0, score(0.85), score(0.25)), ("text", 1, score(0.3), score(0.5)))
    result = report(*data)["tasks"]["text"]
    assert result["metric"] == "rouge" and result["losses"] == result["gains"] == 1
    assert result["gross_loss"] == pytest.approx(0.6) and result["gross_gain"] == pytest.approx(0.2)
    assert result["delta"] == pytest.approx(-0.2)


def test_new_repetitions_and_truncations_are_visible_even_on_unchanged_scores():
    rows, a, b = panel(("text", 0, False, False), ("text", 1, True, True))
    b["0"].update(tokens=[4, 9] * 33, finish="length")
    a["1"]["tokens"] = b["1"]["tokens"] = [5] * 65
    result = report(rows, a, b)["tasks"]["text"]
    assert result["delta"] == 0
    assert result["new_symptoms"] == {
        k: [{"id": "0", "same_score": True}] for k in ("hit_cap", "repeated_tail")
    }


def test_strict_rules_collapse_repeats_pool_tasks_and_expose_masked_changes():
    def rules(*strict):
        return dict(
            correct=all(strict),
            instruction_ids=["length", "case", "length"],
            strict_instructions=list(strict),
        )

    before, after = rules(True, False, True), rules(True, False, False)
    result = report(*panel(("ifeval", "a", before, after), ("other", "b", after, before)))
    assert result["tasks"]["ifeval"]["losses"] == 0
    length = result["instructions"]["length"]
    assert length["questions"] == 2
    assert length["hidden_losses"] == length["losses"] == 1
    assert length["hidden_gains"] == length["gains"] == 1
    assert result["instructions"]["case"]["hidden_losses"] == 0
    swap = report(*panel(("ifeval", "a", rules(True, True, False), rules(False, True, True))))
    length = swap["instructions"]["length"]
    assert length["losses"] == length["gains"] == 0
    assert length["occurrence_losses"] == length["hidden_losses"] == 1
    assert length["occurrence_gains"] == length["hidden_gains"] == 1
    with pytest.raises(ValueError, match="strict instructions"):
        report(*panel(("ifeval", "a", before, dict(after, instruction_ids=["length", "case"]))))


@pytest.mark.parametrize(
    "bad",
    [
        dict(score=0.4, metric="other"),
        True,
        dict(score=1.1, metric="m"),
        dict(score=float("nan"), metric="m"),
        dict(correct=1),
    ],
)
def test_mixed_or_invalid_metrics_fail(bad):
    with pytest.raises(ValueError):
        report(*panel(("text", "a", dict(score=0.2, metric="m"), bad)))


def test_incomplete_or_non_development_pairs_are_rejected():
    rows, a, b = panel(("es", "a", True, True), ("fr", "a", None, None))
    with pytest.raises(ValueError, match="paired"):
        report(rows, a, b)
    with pytest.raises(ValueError, match="paired"):
        report(rows[:1], a, {})
    with pytest.raises(ValueError, match="development"):
        report([dict(rows[0], split="heldout")], a, b)
