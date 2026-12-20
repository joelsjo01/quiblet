"""Public arithmetic discovery. Keep each unordered pair out of all later panels."""

import json
import random
import re
from collections import defaultdict

PUBLISHED = {"train": 7998, "validation": 999, "test": 999}
# Seven toy examples exercised the worker before registration.
SMOKE = {(4, 13), (10, 13), (4, 31), (18, 27), (8, 12), (4, 7), (1, 11)}
SEED = 20261218
COUNT = 128
TASKS = ("multiply", "subtract", "add", "small_product")
FORMATS = ("boxed", "direct")
_INTEGER = re.compile(r"[+-]?[0-9]{1,12}")
_BOX = re.compile(r"\\boxed\s*\{([^{}]*)\}")


def exclusions(directory):
    seen = set()
    for split, size in PUBLISHED.items():
        data = (directory / f"{split}.jsonl").read_text().splitlines()
        if len(data) != size:
            raise ValueError(f"Unexpected {split} size")
        for line in data:
            row = json.loads(line)
            a, b = row["a"], row["b"]
            if (
                not all(type(n) is int and 100 <= n <= 999 for n in (a, b))
                or row["answer"] != a * b
                or (a, b) in seen
            ):
                raise ValueError("Invalid source operand pair")
            seen.add((a, b))
    return {tuple(sorted(pair)) for pair in seen} | SMOKE


def questions(excluded):
    """Two output contracts per family. Use independent operands across operations."""
    used = set(excluded)
    rng = random.Random(SEED)
    for task in TASKS:
        bounds = (10, 100) if task == "small_product" else (100, 1000)
        for i in range(COUNT):
            while True:
                a, b = rng.sample(range(*bounds), 2)
                family = tuple(sorted((a, b)))
                if family not in used:
                    used.add(family)
                    break
            if task == "subtract":
                a, b = family if i % 2 else family[::-1]
                operator, result = "-", a - b
            elif task == "add":
                operator, result = "+", a + b
            else:
                operator, result = "*", a * b
            key = f"{family[0]}-{family[1]}"
            for style in FORMATS:
                yield {
                    "id": key + "/" + style,
                    "family": key,
                    "task": task,
                    "style": style,
                    "expression": f"{a} {operator} {b}",
                    "expected": result,
                    "pack": "arithmetic",
                    "split": "development",
                }


def messages(row):
    if row["style"] == "boxed":
        system = r"Calculate the requested result. Put the final integer inside one \boxed{}."
        request = r"Put your final answer inside \boxed{}."
    else:
        system = "Calculate the requested result. Return only the final integer."
        request = "Return only the integer, without explanation."
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"What is {row['expression']}? {request}"},
    ]


def grade(row, record):
    """Primary score requires a completed answer obeying the requested output format."""
    text = record["answer"].strip()
    bodies = _BOX.findall(text)
    boxes = [body.strip() for body in bodies if body.strip()]
    plain = int(text) if _INTEGER.fullmatch(text) else None
    last = int(boxes[-1]) if boxes and _INTEGER.fullmatch(boxes[-1]) else None
    single = last if text.count(r"\boxed") == len(bodies) == 1 else None
    answer = single if row["style"] == "boxed" else plain
    finished = record["finish"] == "stop"
    return {
        "correct": finished and answer == row["expected"],
        "invalid": finished and answer is None,
        "truncated": not finished,
        "either_format": finished and row["expected"] in (plain, single),
        "last_box_matches": last == row["expected"],
    }


def summarize(pairs):
    groups = defaultdict(list)
    for row, original, updated in pairs:
        groups[(row["task"], row["style"])].append((original, updated))
    results = {}
    for (task, style), grades in groups.items():
        values = {}
        for key in ("correct", "either_format", "last_box_matches"):
            values[key] = {
                "original": sum(a[key] for a, _ in grades),
                "updated": sum(b[key] for _, b in grades),
                "gains": sum(not a[key] and b[key] for a, b in grades),
                "losses": sum(a[key] and not b[key] for a, b in grades),
            }
        # Partition each direction by what happened in the unsuccessful arm.
        # A wrong number after a valid answer is different from failing to end.
        for label, direction in (("loss_reasons", grades), ("gain_reasons", [(b, a) for a, b in grades])):
            changes = [b for a, b in direction if a["correct"] and not b["correct"]]
            values[label] = _failures(changes)
        results[f"{task}/{style}"] = {
            "families": len(grades),
            **values,
            "original_errors": _failures([a for a, _ in grades if not a["correct"]]),
            "updated_errors": _failures([b for _, b in grades if not b["correct"]]),
        }
    return results


def _failures(grades):
    invalid = sum(r["invalid"] for r in grades)
    truncated = sum(r["truncated"] for r in grades)
    return {
        "invalid_format": invalid,
        "truncated": truncated,
        "wrong_integer": len(grades) - invalid - truncated,
    }
