"""Order prices stay exact, integer fields stay typed and only lookups allow a fence."""
from decimal import Decimal
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from tools import grade_orders


ORDER = {"customer": "Anna Lind", "city": "Malmö", "quantity": 1, "unit_price": 19.9, "date": "2026-03-07"}
RAW = json.dumps(ORDER)
LOOKUP = {"value": 1}
FENCED = '```json\n{"value":1}\n```'
GOOD = {"valid": True, "correct": True}
WRONG = {"valid": True, "correct": False}
INVALID = {"valid": False, "correct": False}


def test_order_checks_values_not_key_order_or_whitespace():
    answer = json.dumps(dict(reversed(ORDER.items())), ensure_ascii=False, indent=2)
    assert grade_orders.grade(ORDER, " \n" + answer + "\t") == GOOD
    for key, value in (("city", "Malmo"), ("date", "2026-3-7"), ("customer", "anna lind"),
                       ("unit_price", 20), ("quantity", 2)):
        assert grade_orders.grade(ORDER, json.dumps({**ORDER, key: value})) == WRONG


@pytest.mark.parametrize("price,score", [
    ("19.9000", GOOD), ("199e-1", GOOD), ("19.900000000000000000000000001", WRONG),
    ("1e-500", WRONG), ("1e99999999999999999999999", INVALID), ('"19.9"', INVALID),
    ("NaN", INVALID), ("Infinity", INVALID), ("-Infinity", INVALID), ("true", INVALID),
])
def test_order_price_is_exact_finite_json_number(price, score):
    assert grade_orders.grade(ORDER, RAW.replace("19.9", price)) == score


def test_order_price_compares_integer_and_decimal_without_binary_float_rounding():
    expected = {**ORDER, "unit_price": 9007199254740993}
    assert grade_orders.grade(expected, RAW.replace("19.9", "9007199254740993.0")) == GOOD
    assert grade_orders.grade(expected, RAW.replace("19.9", "9007199254740992.0")) == WRONG
    assert grade_orders.grade({**ORDER, "unit_price": 1}, RAW.replace("19.9", "true")) == INVALID


@pytest.mark.parametrize("number", ["true", "false", '"1"', "1.0", "1e0", "null", "NaN", "[1]"])
def test_integer_fields_require_json_integer_syntax(number):
    assert grade_orders.grade(ORDER, RAW.replace('"quantity": 1', '"quantity": ' + number)) == INVALID
    assert grade_orders.grade(LOOKUP, '{"value":' + number + '}') == INVALID


@pytest.mark.parametrize("answer", [
    "```json\n" + RAW + "\n```", "Output: " + RAW, RAW + "\nDone", RAW + RAW,
    json.dumps([ORDER]), json.dumps({**ORDER, "extra": 0}), json.dumps({**ORDER, "date": 20260307}),
    json.dumps({k: v for k, v in ORDER.items() if k != "city"}), json.dumps(LOOKUP),
    RAW[:-1] + r', "quanti\u0074y":1}', RAW + " " * 10000, "[" * 1500 + "]" * 1500,
])
def test_order_rejects_bad_schema_wrappers_and_duplicate_fields(answer):
    assert grade_orders.grade(ORDER, answer) == INVALID


@pytest.mark.parametrize("answer,score", [
    ('{"value": 1}', GOOD), ('{"value": -1}', WRONG), (FENCED, GOOD),
    ("\n" + FENCED.replace("\n", "\r\n") + " \n", GOOD), (FENCED.replace(":1", ":2"), WRONG),
    (FENCED.replace("json", ""), INVALID), (FENCED.replace("json", "JSON"), INVALID),
    (FENCED.replace("\n", "", 1), INVALID), (FENCED.replace("}\n", "}"), INVALID),
    (FENCED + "\n" + FENCED, INVALID), ("Result\n" + FENCED, INVALID), (FENCED + " trailing", INVALID),
    ('{"value":1,"value":1}', INVALID), ('{"value":1,"units":"days"}', INVALID),
    ("1", INVALID), ("null", INVALID), (RAW, INVALID), (None, INVALID),
])
def test_lookup_requires_one_integer_object(answer, score):
    assert grade_orders.grade(LOOKUP, answer) == score


@pytest.mark.parametrize("answer,score", [
    (" 1996\n", GOOD), ("1997", WRONG), ("１９９６", INVALID), ('{"value":1996}', INVALID),
    ("The year is 1996", INVALID), ("1996" + " " * 10000, INVALID),
])
def test_year_is_four_ascii_digits(answer, score):
    assert grade_orders.grade(1996, answer) == score


@pytest.mark.parametrize("target", [
    999, 2027, True, {}, {"value": True}, {"value": 1.0}, {"value": 1, "extra": 0},
    {**ORDER, "quantity": False}, {**ORDER, "unit_price": float("inf")}, {**ORDER, "unit_price": Decimal("NaN")},
])
def test_invalid_target_is_a_configuration_error(target):
    with pytest.raises(ValueError):
        grade_orders.grade(target, "{}")


def test_standalone_grader_uses_adjacent_catalog_and_preserves_exact_prices(tmp_path):
    pack = tmp_path / "pack"
    pack.mkdir()
    script = shutil.copyfile(grade_orders.__file__, pack / "grading.py")
    exact = RAW.replace("19.9", "19.9000000000000000000000000001")
    rows = [dict(id="o", task="order", expected=ORDER), dict(id="l", task="lookup", expected=LOOKUP),
            dict(id="y", task="year", expected=1996)]
    (pack / "inputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows).replace(
        "19.9", "19.9000000000000000000000000001"))
    requests = [("l", FENCED), ("o", RAW), ("o", exact), ("y", "1996"), ("l", RAW)]
    result = subprocess.run([sys.executable, "-I", "-S", str(script)], input="".join(
        json.dumps(dict(id=key, answer=answer)) + "\n" for key, answer in requests), cwd=tmp_path,
        check=True, text=True, capture_output=True)
    by_id = {r["id"]: r["task"] for r in rows}
    assert [json.loads(line) for line in result.stdout.splitlines()] == [
        dict(id=k, task=by_id[k], **score)
        for (k, _), score in zip(requests, [GOOD, WRONG, GOOD, GOOD, INVALID], strict=True)]


def test_standalone_rejects_duplicate_nested_catalog_keys(tmp_path):
    script = Path(shutil.copyfile(grade_orders.__file__, tmp_path / "grading.py"))
    (tmp_path / "inputs.jsonl").write_text('{"id":"a","task":"lookup","expected":{"value":1,"value":1}}\n')
    result = subprocess.run([sys.executable, "-I", "-S", str(script)], input="", cwd=tmp_path,
                            text=True, capture_output=True)
    assert result.returncode != 0 and "Duplicate JSON key" in result.stderr
