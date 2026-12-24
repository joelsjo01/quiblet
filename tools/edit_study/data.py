"""Bind full native actions to freshly replayed local lessons."""

import math
from pathlib import Path

from quiblet import investigator as gen
from quiblet.cases import verified_bytes
from quiblet.learning import batches
from quiblet.learning.teacher import native_answer
from quiblet.supervision import fingerprint


def _check_script(record, teacher):
    actions = teacher["actions"]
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


def _admit(job, result, model):
    record, grade = batches.admitted(result)
    if (
        grade["case_id"] != job["case"]
        or grade["status"] == "infra_error"
        or not grade["assisted"]
        or grade["eligible_for_rl"]
        or record["learning"]["start_turn"] != 0
        or grade["paid_usd"]
        or grade["paid_eur"]
    ):
        raise ValueError("Unregistered teaching attempt")
    if not grade["success"]:
        return [], "independent_check_failed"
    _check_script(record, job["teacher"])
    if grade["test"] != job["teacher"]["actions"][-1]["test"]:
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
    rows, _ = batches.supervised([result], model)
    if [r["turn"] for r in rows] != list(range(start, len(record["turns"]))):
        raise ValueError("Incomplete decision record")
    return [r for r in rows if r["turn"] not in job["exclude"]], "admitted"


def _balance(groups):
    # Between equal-action averaging (large mass on closing tags of short
    # calls) and equal-token averaging (long scripts dominate a whole case).
    items = []
    for group in groups:
        mass = sum(math.sqrt(len(r["tokens"])) for r in group)
        for row in group:
            ids = row["tokens"]
            if (
                ids[0] != 248058
                or ids[-2:] != [248059, 248046]
                or ids.count(248058) != 1
                or row["mask"] != [True] * len(ids)
            ):
                raise ValueError("Expected complete direct-mode tool calls including EOS")
            items.append(dict(row, weight=math.sqrt(len(ids)) / mass / len(groups)))
    return items


def assemble(jobs, results, model):
    groups, review, choices = [], {}, set()
    for j in jobs:
        attempt = results[j["id"]]
        rows, status = _admit(j, attempt, model)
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
