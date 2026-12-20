import pytest

from quiblet_fixtures.grading import lines, scores_for
from tools import grade_boxes


@pytest.mark.parametrize(
    "expected,answer,correct,single",
    [
        (-12, r"Steps: 3 - 15 = -12. \boxed { -12 }", True, True),
        (42, r"Answer: +042. \boxed{42}", True, True),
        (42, r"\boxed{+42} and \boxed{0042}", True, False),
        (0, r"\boxed{-0} \boxed{+0} \boxed{0}", True, False),
        (7, r"\boxed{6}", False, False),
        (7, r"\boxed{6} \boxed{06}", False, False),
        (7, "The answer is 3 + 4 = 7.\n" + r"\boxed{7}", True, True),
        (8, r"The answer is 2**3. \boxed{8}", True, True),
        (7, r"Intermediate answer: 4. \boxed{7}", True, True),
    ],
)
def test_agreement_is_numeric_and_separate_from_format(expected, answer, correct, single):
    assert grade_boxes.grade(expected, answer) == dict(correct=correct, valid=True, single_box=single)


@pytest.mark.parametrize(
    "answer",
    [
        "",
        "42",
        "Final answer: 42",
        r"\boxed{}",
        r"\boxed{  } \boxed{42}",
        r"\boxed{42}\boxed{}",
        r"\boxed{42} \boxed",
        r"\boxed{42} \boxed{",
        r"\boxed{{42}}",
        r"\boxed{+ 42}",
        r"\boxed{42.0}",
        r"\boxed{٤٢}",
        r"\boxed{0000000000042}",
        r"\boxed{4e1} \boxed{42}",
        r"\boxed{42}\boxed{41}",
        r"\boxed{-42}\boxed{42}",
        r"\boxed{42} Final answer: -42",
        r"The answer is \(41\). \boxed{42}",
        "ANSWER: 43\n" + r"\boxed{42}",
        r"\boxed{42}" + "\nFinal: $41$",
        r"\boxed{42} **Final answer:** 41.",
    ],
)
def test_invalid_or_contradictory_answers(answer):
    assert grade_boxes.grade(42, answer) == dict(correct=False, valid=False, single_box=False)


def test_standalone_grader_uses_adjacent_inputs_in_request_order(tmp_path):
    questions = [dict(id="a", task="add", expected=10), dict(id="b", task="subtract", expected=-2)]
    # Both endpoints may be graded in one process, including repeated IDs.
    requests = [("b", r"\boxed{-2}\boxed{-2}"), ("a", r"\boxed{10}"), ("b", r"\boxed{2}")]
    assert scores_for(tmp_path, grade_boxes, lines(questions), requests) == [
        dict(id="b", task="subtract", correct=True, valid=True, single_box=False),
        dict(id="a", task="add", correct=True, valid=True, single_box=True),
        dict(id="b", task="subtract", correct=False, valid=True, single_box=False),
    ]
