"""Standalone strict grader for typed records and short text in the expansion."""
import json
from pathlib import Path
import re
import sys


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Repeated key")
    return result


def _reject(value):
    raise ValueError(value)


def _same(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def grade(expected, answer):
    text = answer.strip() if isinstance(answer, str) else ""
    if isinstance(expected, str):
        return dict(valid=bool(text), correct=text == expected)
    if isinstance(expected, list):
        if not expected or any(not isinstance(s, str) or not s for s in expected):
            raise ValueError("Expected complete alternative strings")
        return dict(valid=bool(text), correct=text in expected)
    if set(expected) == {"fenced_json"}:
        expected = expected["fenced_json"]
        match = re.fullmatch(r"```json[ \t]*\r?\n(.+?)\r?\n```", text, flags=re.DOTALL)
        if match:
            text = match[1]
    if set(expected) == {"equation", "result"}:
        a, op, b = expected["equation"]
        result = a + b if op == "+" else a - b
        if op not in ("+", "-") or result != expected["result"]:
            raise ValueError("Bad reference equation")
        match = re.fullmatch(rf"(?:{a}[ \t]*{re.escape(op)}[ \t]*{b}[ \t]*=[ \t]*)?(-?[0-9]+)", text)
        return dict(valid=bool(match), correct=bool(match and match[1] == str(result)))
    if set(expected) == {"name", "arguments"}:
        match = re.fullmatch(r"<tool_call>\s*(.*?)\s*</tool_call>", text, flags=re.DOTALL)
        if match:
            text = match[1]
    try:
        value = json.loads(text, object_pairs_hook=_unique, parse_constant=_reject)
        return dict(valid=isinstance(value, dict), correct=_same(expected, value))
    except (ValueError, RecursionError):
        return dict(valid=False, correct=False)


def main():
    questions = {}
    for line in Path(__file__).with_name("inputs.jsonl").read_text().splitlines():
        row = json.loads(line, object_pairs_hook=_unique, parse_constant=_reject)
        if row["id"] in questions:
            raise ValueError("Repeated input ID")
        questions[row["id"]] = row["task"], row["expected"]
    for line in sys.stdin:
        request = json.loads(line)
        key = request["id"]
        task, expected = questions[key]
        print(json.dumps({"id": key, "task": task, **grade(expected, request["answer"])}))


if __name__ == "__main__":
    main()
