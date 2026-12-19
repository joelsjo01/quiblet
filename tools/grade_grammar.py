"""Standalone exact sentence grader. The host also requires a stop token."""
import json
from pathlib import Path
import sys


def grade(expected, answer):
    if not isinstance(expected, str) or not expected or expected != expected.strip():
        raise ValueError("Expected a nonempty sentence without surrounding whitespace")
    valid = isinstance(answer, str) and bool(answer.strip())
    return {"valid": valid, "correct": valid and answer.strip() == expected}


def main():
    questions = {}
    with Path(__file__).with_name("inputs.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["id"] in questions:
                raise ValueError("Duplicate question ID")
            questions[row["id"]] = row["task"], row["expected"]
    for line in sys.stdin:
        request = json.loads(line)
        key = request["id"]
        task, expected = questions[key]
        print(json.dumps({"id": key, "task": task, **grade(expected, request["answer"])}))


if __name__ == "__main__":
    main()
