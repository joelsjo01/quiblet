import json
import shutil
import subprocess
import sys

import pytest

from tools import grade_boxes


@pytest.mark.parametrize("expected,answer,correct,single", [
    (-12, r"Steps: 3 - 15 = -12. \boxed { -12 }", True, True),
    (42, r"Answer: +042. \boxed{42}", True, True),
    (42, r"\boxed{+42} and \boxed{0042}", True, False),
    (0, r"\boxed{-0} \boxed{+0} \boxed{0}", True, False),
    (7, r"\boxed{6}", False, False),
    (7, r"\boxed{6} \boxed{06}", False, False),
    (7, "The answer is 3 + 4 = 7.\n" + r"\boxed{7}", True, True),
    (8, r"The answer is 2**3. \boxed{8}", True, True),
    (7, r"Intermediate answer: 4. \boxed{7}", True, True),
])
def test_agreement_is_numeric_and_separate_from_format(expected, answer, correct, single):
    assert grade_boxes.grade(expected, answer) == dict(correct=correct, valid=True, single_box=single)


@pytest.mark.parametrize("answer", [
    "", "42", "Final answer: 42", r"\boxed{}", r"\boxed{  } \boxed{42}",
    r"\boxed{42}\boxed{}", r"\boxed{42} \boxed", r"\boxed{42} \boxed{",
    r"\boxed{{42}}", r"\boxed{+ 42}", r"\boxed{42.0}", r"\boxed{٤٢}",
    r"\boxed{0000000000042}", r"\boxed{4e1} \boxed{42}",
    r"\boxed{42}\boxed{41}", r"\boxed{-42}\boxed{42}",
    r"\boxed{42} Final answer: -42", r"The answer is \(41\). \boxed{42}",
    "ANSWER: 43\n" + r"\boxed{42}", r"\boxed{42}" + "\nFinal: $41$",
    r"\boxed{42} **Final answer:** 41.",
])
def test_invalid_or_contradictory_answers(answer):
    assert grade_boxes.grade(42, answer) == dict(correct=False, valid=False, single_box=False)


def test_standalone_grader_uses_adjacent_inputs_in_request_order(tmp_path):
    pack = tmp_path / "pack"
    pack.mkdir()
    script = shutil.copyfile(grade_boxes.__file__, pack / "grading.py")
    questions = [dict(id="a", task="add", expected=10), dict(id="b", task="subtract", expected=-2)]
    (pack / "inputs.jsonl").write_text("".join(json.dumps(q) + "\n" for q in questions))
    # Both endpoints may be graded in one process, including repeated IDs.
    requests = [dict(id="b", answer=r"\boxed{-2}\boxed{-2}"),
                dict(id="a", answer=r"\boxed{10}"), dict(id="b", answer=r"\boxed{2}")]
    result = subprocess.run([sys.executable, "-I", "-S", str(script)], cwd=tmp_path, check=True,
                            text=True, capture_output=True,
                            input="".join(json.dumps(r) + "\n" for r in requests))
    assert [json.loads(line) for line in result.stdout.splitlines()] == [
        dict(id="b", task="subtract", correct=True, valid=True, single_box=False),
        dict(id="a", task="add", correct=True, valid=True, single_box=True),
        dict(id="b", task="subtract", correct=False, valid=True, single_box=False),
    ]
