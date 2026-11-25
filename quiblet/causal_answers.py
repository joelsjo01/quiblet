"""Answer contracts for Quiblet's labeled checkpoint cases, shared with their public lab."""

from decimal import Decimal
from fractions import Fraction
import json
import re


_FINAL = re.compile(r"(?:final\s+)?answer:\s*(.*)", re.IGNORECASE)
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d{1,3})?"
_RATIO = re.compile(rf"({_NUMBER})(?:\s*/\s*({_NUMBER}))?")
_LATEX_FRAC = re.compile(r"\\(?:d?frac)\{([^{}]+)\}\{([^{}]+)\}")


def _number(value):
    value = value.strip().strip("$").strip().replace("−", "-")
    if value.startswith(r"\boxed{") and value.endswith("}"):
        value = value[7:-1].strip()
    if fraction := _LATEX_FRAC.fullmatch(value):
        value = "/".join(fraction.groups())
    match = _RATIO.fullmatch(value)
    if not match or len(value) > 128:
        raise ValueError("Expected a numeric answer")
    return Fraction(match[1]) / (Fraction(match[2]) if match[2] is not None else 1)


def _numeric_answer(text, check):
    lines = [line.strip().strip("*").strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return False

    def parse(line):
        value = match[1].strip().strip("*").strip() if (match := _FINAL.fullmatch(line)) else line
        if check.get("units"):
            unit = next((u for u in sorted(check["units"], key=len, reverse=True) if value.endswith(" " + u)), None)
            if unit is None:
                raise ValueError("Missing accepted unit")
            value = value[:-len(unit)].strip()
        return _number(value)

    expected = _number(check["answer"])
    final = parse(lines[-1])
    tolerance = max(_number(check.get("absolute_tolerance", "0")),
                    abs(expected) * _number(check.get("relative_tolerance", "0")))
    return abs(final - expected) <= tolerance and all(
        parse(line) == final for line in lines[:-1] if _FINAL.fullmatch(line))


def _json(text):
    def object_pairs(pairs):
        value = dict(pairs)
        if len(value) != len(pairs):
            raise ValueError("Duplicate JSON key")
        return value

    def bad(value):
        raise ValueError(f"Invalid JSON constant: {value}")

    return json.loads(text, parse_float=Decimal, parse_constant=bad, object_pairs_hook=object_pairs)


def _same_json(a, b):
    if type(b) in (int, Decimal):
        return type(a) in (int, Decimal) and a == b
    if type(a) != type(b):
        return False
    if isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_json(a[key], value) for key, value in b.items())
    if isinstance(b, list):
        return len(a) == len(b) and all(_same_json(x, y) for x, y in zip(a, b))
    return a == b


def validate(check):
    kind = check.get("kind")
    fields = set(check) - {"kind"}
    if kind == "exact" and fields == {"answers"}:
        answers = check["answers"]
        if isinstance(answers, list) and answers and all(isinstance(a, str) and a.strip() for a in answers):
            return
    if kind == "number" and {"answer"} <= fields <= {"answer", "units", "absolute_tolerance", "relative_tolerance"}:
        units = check.get("units", [])
        if (isinstance(units, list) and all(isinstance(u, str) and u and u.strip() == u for u in units)
                and all(_number(check.get(k, "0")) >= 0 for k in ("absolute_tolerance", "relative_tolerance"))):
            _number(check["answer"])
            return
    if kind == "json":
        if fields == {"answer_json"} and isinstance(check["answer_json"], str):
            _json(check["answer_json"])
            return
        if fields == {"answer"}:
            json.dumps(check["answer"], allow_nan=False)
            return
    raise ValueError("Causal case checks support exact, number and JSON answers; use Inspect tasks for general benchmarks")


def correct(check, text):
    try:
        if check["kind"] == "exact":
            return text.strip() in check["answers"]
        if check["kind"] == "number":
            return _numeric_answer(text, check)
        if check["kind"] == "json":
            expected = check["answer_json"] if "answer_json" in check else json.dumps(check["answer"])
            return _same_json(_json(text), _json(expected))
    except (ArithmeticError, ValueError, RecursionError):
        return False
    raise ValueError("Unknown causal answer contract")
