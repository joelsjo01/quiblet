"""Standalone output checker for path contracts and integer lookups.

The catalog host separately requires an observed stop token.
"""
import json
from pathlib import Path
import re
import sys


def grade(expected, answer):
    if type(expected) is int:
        if not 1000 <= expected <= 2026:
            raise ValueError("Expected a four-digit year in the study range")
        value = answer.strip()
        return {"valid": bool(re.fullmatch(r"[0-9]{4}", value)), "correct": value == str(expected)}
    if not isinstance(expected, dict) or set(expected) != {"path"} or not isinstance(expected["path"], str):
        raise ValueError("Expected one string-valued path")
    # Keep keys in pairs until we have ruled out duplicates, including escaped keys.
    try:
        pairs = json.loads(answer, object_pairs_hook=tuple)
    except (ValueError, RecursionError):
        pairs = None
    valid = (isinstance(pairs, tuple) and len(pairs) == 1 and pairs[0][0] == "path"
             and isinstance(pairs[0][1], str))
    return {"valid": valid, "correct": valid and pairs[0][1] == expected["path"]}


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
