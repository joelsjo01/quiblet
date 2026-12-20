"""The packed grader and the original JSON checker must agree on READ answers."""

import json

import pytest

from quiblet.causal_answers import correct
from quiblet_fixtures.grading import lines, scores_for
from tools import grade_records, repair_actions

READ = {"action": "READ", "path": "a/b.py", "offset": 1, "limit": 40}
QUOTED = {**READ, "offset": "1", "limit": "40"}


@pytest.mark.parametrize(
    "answer,valid",
    [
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
    ],
)
def test_read_record_contract(answer, valid):
    for expected in (READ, QUOTED):
        assert grade_records.grade(expected, answer) == {
            "valid": valid,
            "correct": correct({"kind": "json", "answer": expected}, answer),
        }


@pytest.mark.parametrize(
    "offset",
    [
        "true",
        "false",
        "null",
        "NaN",
        "Infinity",
        "-Infinity",
        '"١"',
        '"1.0"',
        '"1e0"',
        "1.00000000000000000000000000000001",
        "1e-500",
        "1e999999999999999999999999",
    ],
)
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


@pytest.mark.parametrize(
    "target",
    [True, 999, 2027, {}, {**READ, "offset": False}, {**READ, "action": "WRITE"}, {**READ, "path": 0}],
)
def test_invalid_targets_are_configuration_errors(target):
    with pytest.raises(ValueError):
        grade_records.grade(target, "{}")


def test_repair_and_copy_prompts_keep_distinct_number_types():
    prompt, target = repair_actions.copy_task(READ)
    assert target == QUOTED
    assert grade_records.grade(target, prompt.splitlines()[-1])["correct"]
    broken = repair_actions.repair_prompt(READ).splitlines()[-1]
    assert not grade_records.grade(READ, broken)["valid"]


def test_standalone_grader_uses_adjacent_catalog_and_preserves_order(tmp_path):
    cases = {"path": {"path": "a/b.py"}, "year": 1996, "repair": READ, "copy": QUOTED}
    catalog = lines(dict(id=k, task=k, expected=v) for k, v in cases.items())
    items = [
        ("repair", json.dumps(READ)),
        ("year", "1996\n"),
        ("path", '{"path":"a/b.py"}'),
        ("copy", json.dumps(READ)),
        ("repair", json.dumps(QUOTED)),
        ("copy", json.dumps(QUOTED)),
        ("path", r'{"path":"a/b.py","p\u0061th":"a/b.py"}'),
        ("year", "１９９６"),
        ("path", '{"path":"a.b"}'),
        ("year", "1997"),
    ]
    scores = scores_for(tmp_path, grade_records, catalog, items)
    assert [(s["id"], s["task"]) for s in scores] == [(k, k) for k, _ in items]
    assert [s["valid"] for s in scores] == [True] * 6 + [False, False, True, True]
    assert [s["correct"] for s in scores] == [True, True, True, False, False, True] + [False] * 4
