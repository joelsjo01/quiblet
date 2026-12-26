"""Bind full native actions to freshly replayed local lessons."""

import math
from collections import Counter
from pathlib import Path

from quiblet import investigator as gen
from quiblet.cases import verified_bytes
from quiblet.learning import batches
from quiblet.learning.teacher import native_answer
from quiblet.supervision import fingerprint


def lesson_actions(teacher):
    """A rejected finish may fall through to an unlabelled emergency stop."""
    actions = teacher["actions"]
    if len(actions) >= 2 and actions[-2]["action"] == "finish" and actions[-1] == {"action": "stop"}:
        return actions[:-1]
    return actions


def _check_script(record, teacher):
    actions = lesson_actions(teacher)
    for i, (row, call, action) in enumerate(
        zip(record["turns"], record["generations"], actions, strict=True)
    ):
        protocol = gen.read(row["protocol"])
        receipt = call["teacher"]
        if (
            row["turn"] != i
            or receipt["provider"] != "scripted"
            or receipt["index"] != i
            or receipt["script_sha256"] != fingerprint(teacher)
            or receipt["request_sha256"] != fingerprint(protocol)
            or call["final_response"] != native_answer(action, protocol["tools"])
            or protocol["config"]["enable_thinking"]
            or not protocol["config"]["edit_study"]
        ):
            raise ValueError("Changed teacher or decision context")


def _admit(job, result, record, model):
    grade = result["grade"]
    if not grade["success"]:
        return [], "independent_check_failed"
    # supervised() already audits the full session and independently re-scores
    # the grade. Do it once before reading any paths from the lesson.
    rows, _ = batches.supervised([result], model)
    _check_script(record, job["teacher"])
    if grade["test"] != lesson_actions(job["teacher"])[-1]["test"]:
        raise ValueError("Submitted the wrong teaching snapshot")
    tests = record["tests"]
    start = int(job["initial_error"] is not None)
    if start:
        failure = tests[0]["execution"]
        log = failure["stderr"]
        if (
            0 not in job["exclude"]
            or tests[0]["valid"]
            or failure["status"] != "execution_error"
            or job["initial_error"].encode() not in verified_bytes(Path(log["path"]), log["sha256"])
        ):
            raise ValueError("Unexpected error in scripted recovery")
    # Every other scripted test must produce a distinct measured patch.
    expected = sum(a["action"] == "test" for a in job["teacher"]["actions"])
    if (
        len(tests) != expected
        or not all(t["valid"] and not t["validation"]["empty"] for t in tests[start:])
        or len({t["patch_sha256"] for t in tests[start:]}) != expected - start
        or not all(batches._usable(t) for t in record["turns"][start:])
    ):
        return [], "unusable_comparison"
    if [r["turn"] for r in rows] != list(range(start, len(record["turns"]))):
        raise ValueError("Incomplete decision record")
    return [r for r in rows if r["turn"] not in job["exclude"]], "admitted"


def _balance(groups, *, discount_repeats=False):
    # Between equal-action averaging (large mass on closing tags of short
    # calls) and equal-token averaging (long scripts dominate a whole case).
    items = []
    for group in groups:
        # A long script can solve several distinct situations on the same
        # case. Let its total mass grow with the square root of that count.
        repeats = Counter(tuple(r["tokens"]) for r in group) if discount_repeats else None
        weights = [
            math.sqrt(len(r["tokens"]) / (repeats[tuple(r["tokens"])] if repeats else 1)) for r in group
        ]
        mass = sum(weights)
        for row, weight in zip(group, weights, strict=True):
            ids = row["tokens"]
            if (
                ids[0] != 248058
                or ids[-2:] != [248059, 248046]
                or ids.count(248058) != 1
                or row["mask"] != [True] * len(ids)
            ):
                raise ValueError("Expected complete direct-mode tool calls including EOS")
            items.append(dict(row, weight=weight / mass / len(groups)))
    return items


def assemble(lessons, model):
    groups, review, choices = [], {}, set()
    for j, attempt, record in lessons:
        rows, status = _admit(j, attempt, record, model)
        review[j["case"]] = dict(
            status=status, assessment=attempt["grade_sha256"], turns=[r["turn"] for r in rows]
        )
        if rows:
            groups.append(rows)
            count = sum(a["action"] == "test" for a in j["teacher"]["actions"])
            if count - int(j["initial_error"] is not None) > 1:
                choices.add("latest" if attempt["grade"]["test"] == count - 1 else "earlier")
    if len(groups) < 4 or choices != {"earlier", "latest"}:
        raise ValueError(f"Insufficient contrasting verified lessons: {review}")
    items = _balance(groups)
    return items, dict(
        cases=review,
        decisions=len(items),
        tokens=sum(len(i["tokens"]) for i in items),
        items_sha256=fingerprint(items),
    )
