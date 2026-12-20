"""Check strict trace records and the two arithmetic response formats."""

import json

import pytest

from quiblet_fixtures.grading import lines, run_grader, scores_for
from tools import grade_trace

TRACE = {"path": "app/a.py", "line": 1, "category": "missing_key"}
QUOTED = dict(TRACE, line="1")
ADD = {"a": 32, "op": "+", "b": 7}
SUBTRACT = {"a": 26, "op": "-", "b": 6}


@pytest.mark.parametrize(
    "target,answer,correct",
    [
        (ADD, "39", True),
        (ADD, "\n32+7 =\t39 ", True),
        (ADD, "32 + 7 = 40", False),
        (SUBTRACT, "20", True),
        (SUBTRACT, "26 - 6 = 20", True),
        (SUBTRACT, "26 - 6 = 10", False),
        (dict(SUBTRACT, a=2), "2-6=-4", True),
        (dict(SUBTRACT, a=6), "0", True),
        (ADD, "039", False),
        (ADD, "-39", False),
    ],
)
def test_result_or_completed_equation(target, answer, correct):
    assert grade_trace.grade(target, answer) == dict(valid=True, correct=correct)


@pytest.mark.parametrize(
    "answer",
    [
        "7 + 32 = 39",
        "40 - 1 = 39",
        "32 - 7 = 39",
        "32 + 7",
        "32 + 7 == 39",
        "Answer: 39",
        "39\n39",
        "32 + 7 =\n39",
        "39.",
        "39.0",
        "3.9e1",
        "+39",
        "３９",
        '{"value":39}',
        "",
        None,
        39,
    ],
)
def test_wrong_equation_or_unrequested_format(answer):
    assert grade_trace.grade(ADD, answer) == dict(valid=False, correct=False)


@pytest.mark.parametrize(
    "answer,expected",
    [
        (r' {"category":"missing_key","line":1,"path":"app\/a.py"} ', TRACE),
        (json.dumps(QUOTED), QUOTED),
        (json.dumps(dict(QUOTED, line="01")), None),
        (json.dumps(dict(TRACE, category="other")), None),
        (json.dumps(dict(TRACE, path="a.py")), None),
    ],
)
def test_line_type_and_all_fields_must_match(answer, expected):
    for target in (TRACE, QUOTED):
        assert grade_trace.grade(target, answer) == dict(valid=True, correct=target == expected)


@pytest.mark.parametrize(
    "line",
    [
        "0",
        "-1",
        "true",
        "1.0",
        "1e0",
        "NaN",
        "Infinity",
        "null",
        "[]",
        "{}",
        '"١"',
        '"1.0"',
        '""',
    ],
)
def test_invalid_line_cannot_coerce_to_one(line):
    answer = json.dumps(TRACE).replace('"line": 1', '"line": ' + line)
    assert grade_trace.grade(TRACE, answer) == dict(valid=False, correct=False)


@pytest.mark.parametrize(
    "answer",
    [
        r'{"path":"app/a.py","line":7,"l\u0069ne":1,"category":"missing_key"}',
        json.dumps([TRACE]),
        json.dumps(dict(TRACE, severity="error")),
        json.dumps(dict(TRACE, path="")),
        json.dumps(dict(TRACE, category=3)),
        json.dumps(TRACE) + "\nExplanation",
        '{"value":1}',
        '{"line":1}',
        pytest.param("[" * 10000 + "]" * 10000, id="deep-nesting"),
        "",
        None,
    ],
)
def test_bad_structure_or_duplicate_keys(answer):
    assert grade_trace.grade(TRACE, answer) == dict(valid=False, correct=False)


@pytest.mark.parametrize("value", ['"1"', "1.0", "true", "NaN", "null", "1e0", "1.00000000000000001"])
def test_table_answers_require_exact_json_integer(value):
    assert grade_trace.grade({"value": 1}, '{"value":' + value + "}") == dict(valid=False, correct=False)


@pytest.mark.parametrize(
    "expected",
    [
        dict(ADD, op="*"),
        dict(ADD, b=True),
        dict(ADD, a="32"),
        dict(ADD, result=39),
        dict(TRACE, line=False),
        dict(TRACE, severity="error"),
        {"value": True},
        None,
    ],
)
def test_bad_target_is_a_configuration_error(expected):
    with pytest.raises(ValueError):
        grade_trace.grade(expected, "{}")


def test_standalone_grader_uses_adjacent_catalog_and_preserves_request_order(tmp_path):
    catalog = [
        dict(id="a", task="locate", expected=TRACE),
        dict(id="b", task="add", expected=ADD),
        dict(id="c", task="table", expected={"value": 0}),
    ]
    items = [("b", "32 + 7 = 39"), ("a", json.dumps(QUOTED)), ("c", '{"value":0}'), ("c", '{"value":false}')]
    assert scores_for(tmp_path, grade_trace, lines(catalog), items) == [
        dict(id="b", task="add", valid=True, correct=True),
        dict(id="a", task="locate", valid=True, correct=False),
        dict(id="c", task="table", valid=True, correct=True),
        dict(id="c", task="table", valid=False, correct=False),
    ]


@pytest.mark.parametrize(
    "count,request_line",
    [
        (2, '{"id":"a","answer":"39"}'),
        (1, '{"id":"a","answer":"1","answer":"39"}'),
        (1, '{"id":"unknown","answer":"39"}'),
    ],
)
def test_standalone_grader_fails_closed_on_ambiguous_or_unknown_input(tmp_path, count, request_line):
    catalog = lines([dict(id="a", task="add", expected=ADD)] * count)
    run = run_grader(tmp_path, grade_trace, catalog, request_line + "\n")
    assert run.returncode != 0 and not run.stdout
