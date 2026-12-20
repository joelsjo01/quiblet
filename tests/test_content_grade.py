"""Semantic acceptance is bounded by the entire answer and declared task."""

import pytest

from tools.content_grade import grade

MULTIPLY = {"equation": [39, "*", 9], "result": 351}


@pytest.mark.parametrize(
    "answer",
    [
        "351",
        "Answer:351.",
        "+0351",
        "39 × 9 = 351",
        "39 x 9 = 351",
        "39*9=351",
        "The result is 351",
    ],
)
def test_arithmetic_accepts_equivalent_integer_spellings(answer):
    assert grade(MULTIPLY, answer) == {"valid": True, "correct": True}


@pytest.mark.parametrize(
    "answer",
    [
        "39 × 10 = 351",
        "39 + 9 = 351",
        "I think it is 351",
        "Answer is351",
        "352 or 351",
        "351; no, 352",
        "it is351",
        "39×9=351=0",
        "0351.5",
        "351\n352",
        "not 351",
        "3 51",
    ],
)
def test_arithmetic_rejects_bad_operands_prefixes_and_contaminated_answers(answer):
    assert grade(MULTIPLY, answer) == {"valid": False, "correct": False}


def test_wrong_answers_stay_distinct_from_invalid_outputs():
    assert grade(MULTIPLY, "39×9=352") == {"valid": True, "correct": False}
    assert grade({"number": -5}, "−05")["correct"]
    assert grade({"equation": [4, "-", 9], "result": -5}, "4−9=−5")["correct"]
    with pytest.raises(ValueError):
        grade(dict(MULTIPLY, result=350), "350")
    choice = {"choice": "yes", "options": ["yes", "no"]}
    assert grade(choice, "no") == {"valid": True, "correct": False}
    assert grade(choice, "The answer is **yes**.")["correct"]
    for bad in ["it'syes", "yes or no", "not yes", "the answer isyes", "never"]:
        assert not grade(choice, bad)["valid"]
    for bad in [["Yes", "yes"], ["yes", ""], "yes", ["yes", True]]:
        with pytest.raises(ValueError):
            grade(dict(choice, options=bad), "yes")


def test_semantic_grading_preserves_types_order_and_complete_evidence():
    assert grade({"pair": ["Tokyo", "Rome"]}, "Tokyo and Rome.")["correct"]
    assert not grade({"pair": ["Tokyo", "Rome"]}, "Rome, Tokyo.")["correct"]
    pair = {"pair": ["Paris", "Berlin"]}
    assert grade(pair, "- Paris, Berlin.")["correct"]
    for bad in [
        "- - Paris, Berlin",
        "-Paris, Berlin",
        "- Paris, Berlin\n- Paris, Berlin",
        "- Paris, Berlin and Rome",
        "- Berlin, Paris",
        "- Paris, Berlin (cities)",
    ]:
        assert not grade(pair, bad)["correct"]
    expected = {"fenced_json": {"v": 1}}
    assert grade(expected, '```json\n{"v":1}\n```')["correct"]
    for value in ('{"v":true}', '{"v":"1"}', '{"v":1,"v":1}', '{"v":1}{"v":1}', '{"v":1.0}'):
        assert not grade(expected, value)["correct"]
