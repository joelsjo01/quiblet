"""Inspect saved answers on a prepared case's two public splits, without loading a model."""

import hashlib
import json
import math
from pathlib import Path

from .causal_answers import correct

MAX_PAGE_ROWS = 8
VIEWS = ("summary", "all", "gains", "losses", "failures", "fixes", "newly_wrong")


def score_rows(bundle, split="fit", *, candidate_answers=None, candidate_grades=None):
    """Join complete public questions to their answers. A candidate covers exactly its measured IDs."""
    if split not in ("fit", "verify"):
        raise ValueError("Choose a public split: fit or verify")
    bundle = Path(bundle)
    info = json.loads((bundle / "case.json").read_bytes())
    manifest = info["files"]

    def read_public(name):
        data = (bundle / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != manifest.get(name):
            raise ValueError(f"Public benchmark input differs from its manifest: {name}")
        return json.loads(data)

    questions = read_public(f"{split}.json")
    indexed = {row["id"]: row for row in questions}
    if not questions or len(indexed) != len(questions):
        raise ValueError(f"Expected unique public questions on {split}")
    answers, grades = {}, {}
    report = "development-benchmark.json"
    if report in manifest:
        baseline = read_public(report)
        saved = baseline.get("answers", {}).get(split)
        if saved is not None:
            for role in ("reference", "updated"):
                values = saved.get(role)
                if (
                    not isinstance(values, dict)
                    or values.keys() != indexed.keys()
                    or not all(isinstance(a, str) for a in values.values())
                ):
                    raise ValueError(f"Saved {role} answers must cover every public {split} ID")
                answers[role] = values
                if info.get("screen_benchmark"):
                    values = baseline["grades"][split][role]
                    if values.keys() != indexed.keys():
                        raise ValueError("Catalog grades must cover every public question")
                    grades[role] = values
    if candidate_answers is not None:
        if (
            not isinstance(candidate_answers, dict)
            or not candidate_answers
            or not candidate_answers.keys() <= indexed.keys()
            or not all(isinstance(a, str) for a in candidate_answers.values())
        ):
            raise ValueError(f"Candidate answers need text for measured public {split} IDs")
        answers["candidate"] = candidate_answers
        questions = [indexed[key] for key in candidate_answers]
        if info.get("screen_benchmark"):
            if not isinstance(candidate_grades, dict) or candidate_grades.keys() != candidate_answers.keys():
                raise ValueError("Catalog answers require their matching frozen grader results")
            grades["candidate"] = candidate_grades

    result = []
    for question in questions:
        row = dict(question)
        for role, values in answers.items():
            answer = values[row["id"]]
            row[role + "_answer"] = answer
            if role in grades:
                grade = grades[role][row["id"]]
                if grade.get("id") != row["id"] or grade.get("task") != row["behavior"]:
                    raise ValueError("Catalog grade identifies a different question or task")
                if type(grade.get("correct")) is bool and "score" not in grade:
                    if "metric" in row:
                        raise ValueError("Catalog grade type differs between checkpoints")
                    row[role + "_correct"] = grade["correct"]
                elif (
                    "correct" not in grade
                    and type(grade.get("score")) in (int, float)
                    and math.isfinite(grade["score"])
                    and isinstance(grade.get("metric"), str)
                    and grade["metric"] == row.get("metric", grade["metric"])
                    and "reference_correct" not in row
                ):
                    row["metric"] = grade["metric"]
                    row[role + "_score"] = grade["score"]
                else:
                    raise ValueError("Invalid or inconsistent catalog score")
                row[role + "_grade"] = grade
            else:
                row[role + "_correct"] = correct(row["check"], answer)
        result.append(row)
    return result


def _outcomes(row):
    """Each flag is both a row filter and an item counted in the summary."""
    counts = {
        key: row[key] for key in ("reference_correct", "updated_correct", "candidate_correct") if key in row
    }
    if "updated_correct" in row:
        before, after = row["reference_correct"], row["updated_correct"]
        counts.update(gains=not before and after, losses=before and not after, failures=not after)
    if "candidate_correct" in row:
        candidate = row["candidate_correct"]
        counts["failures"] = not candidate
        if "updated_correct" in row:
            counts.update(
                fixes=not after and candidate,
                newly_wrong=after and not candidate,
                recovered=counts["losses"] and candidate,
                gains_kept=counts["gains"] and candidate,
            )
    return counts


def _counts(rows):
    counts = {"questions": len(rows)}
    for row in rows:
        for name, flag in _outcomes(row).items():
            counts[name] = counts.get(name, 0) + flag
    numeric = [r for r in rows if "metric" in r]
    if numeric:
        counts["binary_questions"] = len(rows) - len(numeric)
        counts["continuous_metrics"] = {}
        for metric in sorted({r["metric"] for r in numeric}):
            group = [r for r in numeric if r["metric"] == metric]
            scores = {"questions": len(group)}
            for role in ("reference", "updated", "candidate"):
                key = role + "_score"
                if key in group[0]:
                    scores[role + "_mean"] = sum(r[key] for r in group) / len(group)
            counts["continuous_metrics"][metric] = scores
    return counts


def screen_summary(rows):
    return {
        "totals": _counts(rows),
        "by_behavior": {
            name: _counts([r for r in rows if r["behavior"] == name])
            for name in sorted({r["behavior"] for r in rows})
        },
    }


def _page_length(text, budget):
    """Allow for JSON escaping while keeping character offsets in the original text."""
    low, high = 0, min(len(text), budget)
    if len(json.dumps(text[:high])) <= budget:
        return high
    while low < high:
        middle = (low + high + 1) // 2
        if len(json.dumps(text[:middle])) <= budget:
            low = middle
        else:
            high = middle - 1
    return low


def _preview(value, budget):
    """Fit a public value in a serialized tool response, including escaped characters."""
    if len(json.dumps(value)) <= budget:
        return value, False
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return text[: _page_length(text, budget - 6)] + "…", True


def _example(row, number, *, detail):
    view, clipped = {}, []
    budget = 1200 if detail else 150
    fields = ["id", "behavior", "prompt", "check"]
    if detail:
        fields.extend(key for key in ("tools", "family", "source", "critical") if key in row)
    for role in ("reference", "updated", "candidate"):
        if role + "_answer" in row:
            fields.extend((role + "_answer", role + ("_score" if "metric" in row else "_correct")))
            if detail and role + "_grade" in row:
                fields.append(role + "_grade")
        elif role + "_correct" in row:
            fields.append(role + "_correct")
    if "metric" in row:
        fields.append("metric")
    for key in fields:
        view[key], truncated = _preview(row[key], budget)
        if truncated:
            clipped.append(key)
    if clipped:
        view["truncated_fields"] = clipped
    if "id" in clipped:
        view["row"] = number
    return view


def score_view(
    rows, *, split, view="summary", behavior=None, id=None, row=None, field=None, offset=0, limit=4
):
    """Compact scores or answer previews. Full values are in score_rows."""
    if split not in ("fit", "verify") or view not in VIEWS:
        raise ValueError(f"Choose fit or verify and a view from {', '.join(VIEWS)}")
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= MAX_PAGE_ROWS:
        raise ValueError(f"offset must be nonnegative and limit between 1 and {MAX_PAGE_ROWS}")
    if not rows:
        raise ValueError("There are no measured questions in these results")
    if row is not None and (type(row) is not int or not 0 <= row < len(rows) or id is not None):
        raise ValueError("Choose either an id or a valid zero-based row number in this result")
    if field is not None and (not isinstance(field, str) or (id is None and row is None)):
        raise ValueError("Choose an id or row to read one complete field")
    numbered = list(enumerate(rows))
    if behavior is not None:
        numbered = [(i, item) for i, item in numbered if item["behavior"] == behavior]
        if not numbered:
            raise ValueError(
                "No questions with that behavior in this result. Use summary to see its behaviors."
            )
    response = {"split": split, "baseline_available": "updated_answer" in rows[0]}
    measured = "candidate_answer" in rows[0] or "candidate_correct" in rows[0]
    if measured:
        response["failures_for"] = "candidate"
    elif response["baseline_available"]:
        response["failures_for"] = "updated"
    if view not in ("summary", "all"):
        if view in ("fixes", "newly_wrong") and not (response["baseline_available"] and measured):
            raise ValueError(f"{view} needs saved baseline answers and a measured candidate on this split")
        if not response["baseline_available"] and (view != "failures" or not measured):
            raise ValueError(f"No saved baseline answers for {view} on this split")
        if any("metric" in item for _, item in numbered):
            response["filter_scope"] = (
                "Correct/incorrect transitions apply to binary grades. Use all or summary for continuous metrics."
            )
        numbered = [(i, item) for i, item in numbered if _outcomes(item).get(view, False)]
    if id is not None or row is not None:
        match = next(((i, item) for i, item in numbered if i == row or item["id"] == id), None)
        if match is None:
            raise ValueError("No such question in this public result with the selected filters")
        number, item = match
        if field is not None:
            if field not in item:
                raise ValueError(f"Available fields: {', '.join(item)}")
            value = item[field]
            text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            end = offset + _page_length(text[offset : offset + 8000], 8000)
            return {
                **response,
                "row": number,
                "field": field,
                "offset": offset,
                "text": text[offset:end],
                "characters": len(text),
                "next_offset": end if end < len(text) else None,
            }
        if offset:
            raise ValueError("Choose a field to page through one question")
        return {**response, "example": _example(item, number, detail=True)}
    if view == "summary":
        groups = {}
        for _, item in numbered:
            groups.setdefault(item["behavior"], []).append(item)
        names = sorted(groups)
        page = names[offset : offset + limit]
        labels = [_preview(name, 240) for name in page]
        shortened = any(clipped for _, clipped in labels)
        by_behavior = {}
        for index, (name, (label, _)) in enumerate(zip(page, labels, strict=True), start=offset):
            # Number shortened labels so long names with a common prefix stay distinct.
            by_behavior[f"{index + 1}. {label}" if shortened else label] = _counts(groups[name])
        return {
            **response,
            "totals": _counts([item for _, item in numbered]),
            "by_behavior": by_behavior,
            "next_offset": offset + limit if offset + limit < len(names) else None,
        }
    return {
        **response,
        "view": view,
        "matching": len(numbered),
        "examples": [_example(item, i, detail=False) for i, item in numbered[offset : offset + limit]],
        "next_offset": offset + limit if offset + limit < len(numbered) else None,
    }


def scores(bundle, split="fit", *, candidate_answers=None, **query):
    return score_view(score_rows(bundle, split, candidate_answers=candidate_answers), split=split, **query)
