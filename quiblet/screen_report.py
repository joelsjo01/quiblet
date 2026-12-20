"""Descriptive paired scores on complete development families. No qualification tests."""

from collections import defaultdict
from math import fsum


def _validate_instructions(record):
    grade = record["grade"]
    names = grade.get("instruction_ids", [])
    checks = grade.get("strict_instructions", [])
    raw_pass = grade.get("correct")
    if "strict_pass_before_cap" in record:
        if (
            record["strict_pass_before_cap"] is not True
            or record["finish"] != "length"
            or raw_pass is not False
            or not names
        ):
            raise ValueError("Invalid strict instruction override")
        raw_pass = True
    if (
        not isinstance(names, list)
        or not isinstance(checks, list)
        or len(names) != len(checks)
        or any(not isinstance(key, str) or not key for key in names)
        or any(type(x) is not bool for x in checks)
        or (names and raw_pass is not all(checks))
        or (record["task"] in {"ifeval", "ifeval_length_extra"} and not names)
    ):
        raise ValueError("Invalid paired strict instructions")


def grade_score(row, record, role):
    grade = record["grade"]
    if (
        any(record.get(k) != row[k] for k in ("id", "task", "family", "split"))
        or any(grade.get(k) != row[k] for k in ("id", "task"))
        or record.get("role") != role
        or record.get("finish") not in ("stop", "length")
        or type(grade.get("valid", True)) is not bool
    ):
        raise ValueError("Mismatched or incomplete observation")
    _validate_instructions(record)
    if "correct" in grade:
        if type(grade["correct"]) is not bool or "score" in grade or "metric" in grade:
            raise ValueError("Invalid binary grade")
        return "accuracy", int(grade["correct"])
    score, metric = grade.get("score"), grade.get("metric")
    if (
        type(score) not in (int, float)
        or not 0 <= score <= 1
        or not isinstance(metric, str)
        or not metric.strip()
    ):
        raise ValueError("Invalid bounded metric")
    return metric, score


def _changes(pairs):
    n = len(pairs)
    shifts = [b - a for a, b in pairs]
    return dict(
        questions=n,
        before_mean=fsum(a for a, _ in pairs) / n,
        after_mean=fsum(b for _, b in pairs) / n,
        delta=fsum(shifts) / n,
        losses=sum(d < 0 for d in shifts),
        gains=sum(d > 0 for d in shifts),
        gross_loss=fsum(-d for d in shifts if d < 0),
        gross_gain=fsum(d for d in shifts if d > 0),
    )


def _instructions(groups, a, b):
    names = a.get("instruction_ids", [])
    if b.get("instruction_ids", []) != names:
        raise ValueError("Invalid paired strict instructions")
    for name in dict.fromkeys(names):
        # A prompt can request two bounds of the same kind. Keep matched
        # occurrences so that swapping which bound fails is still visible.
        pairs = [
            (a["strict_instructions"][i], b["strict_instructions"][i])
            for i, key in enumerate(names)
            if key == name
        ]
        groups[name].append((pairs, a["correct"] == b["correct"]))


def _rule_summary(outcomes):
    results = _changes([(all(x for x, _ in pairs), all(y for _, y in pairs)) for pairs, _ in outcomes])
    for label, direction in (("losses", -1), ("gains", 1)):
        counts = [(sum(y - x == direction for x, y in pairs), same) for pairs, same in outcomes]
        results["occurrence_" + label] = sum(count for count, _ in counts)
        results["prompts_with_" + label] = sum(count > 0 for count, _ in counts)
        results["hidden_" + label] = sum(count > 0 and same for count, same in counts)
    return results


def _symptoms(record):
    """Cheap behavioral leads, independent of whether the task grader noticed."""
    tokens = record["tokens"]
    repeated = any(len(tokens) >= 64 + k and tokens[-64:] == tokens[-64 - k : -k] for k in range(1, 17))
    return {
        "hit_cap": record["finish"] == "length",
        "blank": not record["answer"].strip(),
        "repeated_tail": repeated,
        "invalid": record["grade"].get("valid") is False,
    }


def report(rows, original, updated):
    """Compare every question, retaining changes that cancel within task means."""
    keys = {r["id"] for r in rows}
    if (
        not rows
        or len(keys) != len(rows)
        or any(r["split"] != "development" for r in rows)
        or original.keys() != keys
        or updated.keys() != keys
    ):
        raise ValueError("Expected complete paired observations from a unique development panel")
    panels = defaultdict(list)
    for row in rows:
        panels[row["task"]].append(row)

    tasks, groups = {}, defaultdict(list)
    for task, panel in panels.items():
        pairs, formats = [], set()
        new_symptoms = defaultdict(list)
        for row in panel:
            a, b = original[row["id"]], updated[row["id"]]
            left, x = grade_score(row, a, "original")
            right, y = grade_score(row, b, "updated")
            formats.update(
                (metric, "correct" in g, "valid" in g)
                for metric, g in ((left, a["grade"]), (right, b["grade"]))
            )
            pairs.append((x, y))
            _instructions(groups, a["grade"], b["grade"])
            before = _symptoms(a)
            for name, flag in _symptoms(b).items():
                if flag and not before[name]:
                    new_symptoms[name].append({"id": row["id"], "same_score": x == y})
        if len(formats) != 1:
            raise ValueError("Inconsistent metric or grading fields within task")
        metric, _, valid = formats.pop()
        result = dict(
            _changes(pairs),
            metric=metric,
            new_symptoms=dict(new_symptoms),
            families=len({r["family"] for r in panel}),
        )
        result["loss_families"] = len({r["family"] for r, (x, y) in zip(panel, pairs, strict=True) if x > y})
        result["gain_families"] = len({r["family"] for r, (x, y) in zip(panel, pairs, strict=True) if x < y})
        for label, records in (("before", original), ("after", updated)):
            result[label + "_truncated"] = sum(records[r["id"]]["finish"] == "length" for r in panel)
            if valid:
                result[label + "_invalid"] = sum(not records[r["id"]]["grade"]["valid"] for r in panel)
        tasks[task] = result

    instructions = {name: _rule_summary(outcomes) for name, outcomes in groups.items()}
    return {"tasks": tasks, "instructions": instructions}
