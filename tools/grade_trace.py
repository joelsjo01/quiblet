"""Exact traceback JSON and arithmetic grading. Stop tokens are checked by the host."""
import json
from pathlib import Path
import re
import sys


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Repeated key")
    return result


def _record(obj):
    if not isinstance(obj, dict):
        return False
    if obj.keys() == {"value"}:
        return type(obj["value"]) is int
    return (obj.keys() == {"path", "line", "category"} and
            all(isinstance(obj[k], str) and obj[k] for k in ("path", "category")) and
            (type(obj["line"]) is int and obj["line"] > 0 or
             isinstance(obj["line"], str) and bool(re.fullmatch(r"[0-9]+", obj["line"]))))


def grade(expected, answer):
    text = answer.strip() if isinstance(answer, str) else ""
    if isinstance(expected, dict) and expected.keys() == {"a", "op", "b"}:
        a, op, b = expected["a"], expected["op"], expected["b"]
        if type(a) is not int or type(b) is not int or op not in ("+", "-"):
            raise ValueError("Invalid arithmetic question")
        result = a + b if op == "+" else a - b
        match = re.fullmatch(rf"(?:{a}[ \t]*{re.escape(op)}[ \t]*{b}[ \t]*=[ \t]*)?(-?[0-9]+)", text)
        return {"valid": bool(match), "correct": bool(match and match[1] == str(result))}
    if not _record(expected):
        raise ValueError("Invalid reference record")
    try:
        obj = json.loads(text, object_pairs_hook=_unique)
    except (ValueError, RecursionError):
        obj = None
    valid = _record(obj) and obj.keys() == expected.keys()
    return {"valid": valid, "correct": valid and obj == expected}


def main():
    questions = {}
    with Path(__file__).with_name("inputs.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line, object_pairs_hook=_unique)
            if row["id"] in questions:
                raise ValueError("Duplicate question ID")
            questions[row["id"]] = row["task"], row["expected"]
    for line in sys.stdin:
        request = json.loads(line, object_pairs_hook=_unique)
        key = request["id"]
        task, expected = questions[key]
        print(json.dumps({"id": key, "task": task, **grade(expected, request["answer"])}))


if __name__ == "__main__":
    main()
