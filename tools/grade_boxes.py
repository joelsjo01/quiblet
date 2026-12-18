"""Standalone integer-box grader. The host checks generation completion."""
import json
from pathlib import Path
import re
import sys


_INTEGER = r"[+-]?[0-9]{1,12}"
_BOX = re.compile(r"\\boxed\s*\{\s*(" + _INTEGER + r")\s*\}")
# Only explicit answer declarations can contradict the boxes. Do not infer
# a result from a calculation, a trailing number or ordinary prose.
_DECLARATION = re.compile(
    r"(?:\bfinal\s+answer\b|\bthe\s+answer\b|(?:^|[.!;}])\s*(?:answer|final)\b)"
    r"\s*(?:is\b(?:\s*[:=])?|[:=])\s*(?:(?:\$|\\\()\s*)?(" + _INTEGER + r")"
    r"(?:[ \t]*(?:\$|\\\)))?[ \t]*(?=$|[.!;](?:\s|$)|\\boxed)",
    re.IGNORECASE | re.MULTILINE,
)


def grade(expected: int, answer: str) -> dict[str, bool]:
    """Score one numerical claim and separately track strict single-box success."""
    if type(expected) is not int or not isinstance(answer, str):
        raise ValueError("Expected an integer target and a text response")
    boxes = _BOX.findall(answer)
    values = {int(value) for value in boxes}
    values.update(int(value) for value in _DECLARATION.findall(answer.replace("**", " ")))
    valid = len(boxes) == answer.count(r"\boxed") > 0 and len(values) == 1
    correct = valid and expected in values
    return {"correct": correct, "valid": valid, "single_box": correct and len(boxes) == 1}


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
