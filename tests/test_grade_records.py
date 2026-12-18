"""The packed grader and the original JSON checker must agree on READ answers."""
import json
import shutil
import subprocess
import sys

import pytest

from quiblet.causal_answers import correct
from tools import grade_records, repair_actions


READ = {"action": "READ", "path": "a/b.py", "offset": 1, "limit": 40}
QUOTED = {**READ, "offset": "1", "limit": "40"}


@pytest.mark.parametrize("answer,valid", [
    (json.dumps(READ), True),
    (json.dumps(QUOTED), True),
    (json.dumps({**READ, "offset": "01"}), True),
    (json.dumps({**READ, "path": "other.py"}), True),
    (json.dumps({**READ, "action": "WRITE"}), True),
    (r' {"limit":4e1, "offset":1.0, "path":"a\/b.py", "action":"READ"} ', True),
    (r'{"limit":40,"offset":1,"path":"a/b.py","action":"READ","o\u0066fset":1}', False),
    (json.dumps({**READ, "extra": 0}), False),
    ('{"path":"a/b.py"}', False),
    (json.dumps([READ]), False),
    (json.dumps({**READ, "path": ["a/b.py"]}), False),
    (json.dumps(READ) + "\nExplanation", False),
    ("Answer: " + json.dumps(READ), False),
])
def test_read_record_contract(answer, valid):
    for expected in (READ, QUOTED):
        assert grade_records.grade(expected, answer) == {
            "valid": valid, "correct": correct({"kind": "json", "answer": expected}, answer)}


@pytest.mark.parametrize("offset", [
    "true", "false", "null", "NaN", "Infinity", "-Infinity", '"١"', '"1.0"', '"1e0"',
    "1.00000000000000000000000000000001", "1e-500", "1e999999999999999999999999",
])
def test_invalid_integer_never_rounds_to_a_correct_answer(offset):
    answer = json.dumps(READ).replace('"offset": 1', '"offset": ' + offset)
    assert grade_records.grade(READ, answer) == {"valid": False, "correct": False}
    assert not correct({"kind": "json", "answer": READ}, answer)


def test_large_integers_remain_exact_in_scientific_notation():
    number = 10**80 + 1
    expected = {**READ, "limit": number}
    for value in (number, number + 1):
        answer = json.dumps(READ).replace('"limit": 40', f'"limit": {value}0e-1')
        assert grade_records.grade(expected, answer) == {"valid": True, "correct": value == number}
        assert correct({"kind": "json", "answer": expected}, answer) == (value == number)


@pytest.mark.parametrize("target", [True, 999, 2027, {}, {**READ, "offset": False},
                                    {**READ, "action": "WRITE"}, {**READ, "path": 0}])
def test_invalid_targets_are_configuration_errors(target):
    with pytest.raises(ValueError):
        grade_records.grade(target, "{}")


def test_original_public_repair_and_copy_examples():
    for row in repair_actions.paired_tasks({"fit": 4})["fit"]:
        check = row["check"]
        expected = check["answer"]
        answer = row["prompt"].splitlines()[-1]
        assert grade_records.grade(expected, answer)["correct"] == correct(check, answer)
        assert grade_records.grade(expected, json.dumps(expected)) == {"valid": True, "correct": True}
        convert = int if row["behavior"] == "record_copy" else str
        changed = dict(expected, offset=convert(expected["offset"]), limit=convert(expected["limit"]))
        assert grade_records.grade(expected, json.dumps(changed)) == {"valid": True, "correct": False}


def test_standalone_grader_uses_adjacent_catalog_and_preserves_order(tmp_path):
    folder = tmp_path / "pack"
    folder.mkdir()
    script = shutil.copyfile(grade_records.__file__, folder / "grading.py")
    cases = {"path": {"path": "a/b.py"}, "year": 1996, "repair": READ, "copy": QUOTED}
    (folder / "inputs.jsonl").write_text("".join(
        json.dumps(dict(id=k, task=k, expected=v)) + "\n" for k, v in cases.items()))
    items = [("repair", json.dumps(READ)), ("year", "1996\n"), ("path", '{"path":"a/b.py"}'),
             ("copy", json.dumps(READ)), ("repair", json.dumps(QUOTED)), ("copy", json.dumps(QUOTED)),
             ("path", r'{"path":"a/b.py","p\u0061th":"a/b.py"}'), ("year", "１９９６"),
             ("path", '{"path":"a.b"}'), ("year", "1997")]
    run = subprocess.run([sys.executable, "-I", "-S", str(script)], input="".join(
        json.dumps(dict(id=k, answer=v)) + "\n" for k, v in items), cwd=tmp_path,
        check=True, text=True, capture_output=True)
    scores = [json.loads(line) for line in run.stdout.splitlines()]
    assert [(s["id"], s["task"]) for s in scores] == [(k, k) for k, _ in items]
    assert [s["valid"] for s in scores] == [True] * 6 + [False, False, True, True]
    assert [s["correct"] for s in scores] == [True, True, True, False, False, True] + [False] * 4
