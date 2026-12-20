"""Public feature boundaries for selecting among already matched training lessons."""

import pytest

from quiblet.cases import digest, write_json
from quiblet.learning.assessment import score_outcomes
from tools import content_grade, diversity_features as features, expansion_cases


def _score(good, correct, *, damage=0, status="graded", utility=0.5):
    return dict(success=good, total_correct=correct, damaged=damage, utility=utility, status=status)


def test_require_all_blends_actually_failed_and_measure_either_shown_damage():
    worse = _score(False, 92, damage=4)
    chosen = _score(True, 87)
    uncertain = _score(False, 90, status="inconclusive")
    metrics = features._comparison([worse, chosen], 1, [worse, uncertain])
    assert metrics == dict(
        has_choice=True,
        both_pass=False,
        lower_total=True,
        shows_damage=True,
        selected=1,
        blend_fails=False,
        public_utility=0.5,
    )
    assert features._comparison([chosen, _score(True, 83)], 0, [worse])["both_pass"]
    single = features._comparison([chosen], 0, [worse])
    assert (
        single["blend_fails"]
        and not single["lower_total"]
        and not single["both_pass"]
        and not single["has_choice"]
    )
    for selection in (0, 3, True):
        with pytest.raises(ValueError):
            features._comparison([worse, chosen], selection, [worse])


def test_historical_features_ignore_independent_scores_and_normalize_blends():
    pair = dict(case_sha256="hash", selected=0)
    shown = dict(_score(True, 85), reference_fraction=0.25)
    other = dict(_score(False, 88), reference_fraction=None)
    old = dict(
        pair,
        public_trials={"blend_0_25.py": shown, "test.py": other},
        shown=["blend_0_25.py", "test.py"],
        teacher={"utility": 1.0},
        blend={"success": False},
    )
    expected = features._old(old, pair)
    assert expected["winner"] == "blend" and expected["public_utility"] == 0.5 and not expected["blend_fails"]
    assert features._old(dict(old, teacher={}, blend={}), pair) == expected
    with pytest.raises(ValueError):
        features._old(old, dict(pair, case_sha256="different"))


def test_only_count_stopped_valid_public_regression_losses():
    good = dict(grade=dict(valid=True, correct=True), finish="stop")
    valid_wrong = dict(grade=dict(valid=True, correct=False), finish="stop")
    invalid = dict(grade=dict(valid=False, correct=False), finish="stop")
    capped = dict(valid_wrong, finish="length")
    public = {
        i: ({"task": "regression"}, good, after)
        for i, after in enumerate((good, valid_wrong, invalid, capped))
    }
    public["guard"] = ({"task": "guard"}, good, valid_wrong)
    public["gain"] = ({"task": "gain"}, good, valid_wrong)
    public["not_lost"] = ({"task": "regression"}, invalid, valid_wrong)
    assert features._losses(public, expansion_cases.contract("gain", "regression", "guard")) == dict(
        lost=3, valid_wrong=1
    )


def test_rescore_public_proposals_and_detect_changed_grades_or_endpoints(tmp_path):
    panel = dict(contract=expansion_cases.contract("gain", "loss", "guard"), max_stable_damage=0.05)
    answers, public, records = {}, {}, []
    for task, before, after in (("loss", True, False), ("gain", False, True), ("guard", True, True)):
        q = dict(task=task, expected={"number": 351})
        ref = dict(grade={"correct": before}, family=task)
        updated = dict(grade={"correct": after}, family=task)
        public[task] = q, ref, updated
        proposed = dict(
            id=task,
            split="development",
            role="repaired",
            finish="stop",
            answer="351",
            grade=dict(id=task, task=task, valid=True, correct=True),
        )
        answers[task] = dict(reference=ref, updated=updated, proposed=proposed)
        records.append(
            dict(
                id=task,
                family=task,
                behavior=task,
                critical=False,
                reference=before,
                updated=after,
                proposed=True,
            )
        )
    path = tmp_path / "public.json"
    raw = dict(patch=dict(sha256="p"), answers=answers)
    write_json(path, raw)
    trial = dict(
        patch_sha256="p",
        public_sha256=digest(path),
        reference_fraction=None,
        outcome=score_outcomes(records, **panel),
    )
    assert features._trial(path, trial, public, panel, content_grade)["total_correct"] == 3
    with pytest.raises(ValueError, match="outcome disagrees"):
        features._trial(path, dict(trial, outcome={}), public, panel, content_grade)
    raw["answers"]["loss"]["proposed"]["answer"] = "350"
    write_json(path, raw)
    with pytest.raises(ValueError, match="Changed historical file"):
        features._trial(path, trial, public, panel, content_grade)
    with pytest.raises(ValueError, match="Changed public answers"):
        features._trial(path, dict(trial, public_sha256=digest(path)), public, panel, content_grade)
