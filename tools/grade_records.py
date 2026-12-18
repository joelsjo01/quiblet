"""Standalone grader for path records, READ calls and year lookups.

The catalog host separately requires an observed stop token.
"""
from decimal import Decimal
import json
from pathlib import Path
import re
import sys


def _object(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return value


def _bad_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def _integer_field(value):
    # Treat a number and its quoted digits as two valid but distinct representations.
    return (type(value) is int or isinstance(value, Decimal) and value == value.to_integral_value()
            or isinstance(value, str) and re.fullmatch(r"[0-9]+", value) is not None)


def _record(value):
    if not isinstance(value, dict) or not isinstance(value.get("path"), str):
        return False
    return set(value) == {"path"} or (
        set(value) == {"action", "path", "offset", "limit"} and isinstance(value["action"], str)
        and _integer_field(value["offset"]) and _integer_field(value["limit"]))


def grade(expected, answer):
    if type(expected) is int:
        if not 1000 <= expected <= 2026:
            raise ValueError("Expected a four-digit year in the study range")
        value = answer.strip()
        return {"valid": bool(re.fullmatch(r"[0-9]{4}", value)), "correct": value == str(expected)}
    if not _record(expected) or expected.get("action", "READ") != "READ":
        raise ValueError("Expected a path or READ record")
    try:
        value = json.loads(answer, object_pairs_hook=_object, parse_constant=_bad_constant,
                           parse_int=Decimal, parse_float=Decimal)
        valid = _record(value) and value.keys() == expected.keys()
    except (ArithmeticError, ValueError, RecursionError):
        return {"valid": False, "correct": False}
    # After validation only strings and exact numbers remain. In particular,
    # Python's True == 1 cannot confer credit on a JSON boolean.
    return {"valid": valid, "correct": valid and value == expected}


def main():
    questions = {}
    with Path(__file__).with_name("inputs.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line, object_pairs_hook=_object, parse_constant=_bad_constant)
            if row["id"] in questions:
                raise ValueError("Duplicate question ID")
            questions[row["id"]] = row["task"], row["expected"]
    for line in sys.stdin:
        request = json.loads(line, object_pairs_hook=_object, parse_constant=_bad_constant)
        key = request["id"]
        task, expected = questions[key]
        print(json.dumps({"id": key, "task": task, **grade(expected, request["answer"])}))


if __name__ == "__main__":
    main()
