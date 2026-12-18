"""Standalone order, table lookup and year grader. The host checks completion."""
from decimal import Decimal
import json
from pathlib import Path
import re
import sys


_ORDER = {"customer", "city", "quantity", "unit_price", "date"}
_FENCE = re.compile(r"```json[ \t]*\r?\n(.*)\r?\n```", re.DOTALL)
_MAX_CHARS = 4096


def _object(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return value


def _bad_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def _load(text):
    # Keep JSON integers distinct from fractions, exponents and booleans.
    return json.loads(text, object_pairs_hook=_object, parse_constant=_bad_constant, parse_float=Decimal)


def _record(value):
    if not isinstance(value, dict):
        return None
    if value.keys() == {"value"} and type(value["value"]) is int:
        return value
    if (value.keys() != _ORDER or type(value["quantity"]) is not int
            or not all(isinstance(value[k], str) for k in ("customer", "city", "date"))
            or type(value["unit_price"]) not in (int, float, Decimal)):
        return None
    price = Decimal(str(value["unit_price"]))
    if not price.is_finite():
        return None
    return {**value, "unit_price": price}


def grade(expected, answer):
    year = type(expected) is int
    if year:
        if not 1000 <= expected <= 2026:
            raise ValueError("Expected a four-digit year in the study range")
    else:
        expected = _record(expected)
        if expected is None:
            raise ValueError("Expected an order or integer lookup")
    if not isinstance(answer, str) or len(answer) > _MAX_CHARS:
        return {"valid": False, "correct": False}
    if year:
        text = answer.strip()
        return {"valid": bool(re.fullmatch(r"[0-9]{4}", text)), "correct": text == str(expected)}
    if "value" in expected and (fence := _FENCE.fullmatch(answer.strip(" \t\r\n"))):
        answer = fence[1]
    try:
        value = _record(_load(answer))
    except (ArithmeticError, ValueError, RecursionError):
        value = None
    valid = value is not None and value.keys() == expected.keys()
    return {"valid": valid, "correct": valid and value == expected}


def main():
    questions = {}
    with Path(__file__).with_name("inputs.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = _load(line)
            if row["id"] in questions:
                raise ValueError("Duplicate question ID")
            questions[row["id"]] = row["task"], row["expected"]
    for line in sys.stdin:
        request = _load(line)
        key = request["id"]
        task, expected = questions[key]
        print(json.dumps({"id": key, "task": task, **grade(expected, request["answer"])}))


if __name__ == "__main__":
    main()
