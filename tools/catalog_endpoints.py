"""Independently regrade measured pairs and compare their predeclared endpoint criteria."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from quiblet import checkpoint_screen as io, screen_selection
from quiblet.cases import read_json
from quiblet.learning.assessment import endpoint_checks, score_outcomes
from quiblet.supervision import fingerprint
from tools.catalog_study import STABLE_LIMIT


def records(session, prompt_hash, grade_answer):
    manifest, rows = screen_selection._frozen_inputs(session)
    if fingerprint({r["id"]: r["tokens"] for r in rows}) != prompt_hash:
        raise ValueError("Measured token inputs changed")
    (spec,) = manifest["profile"]["packs"].values()
    pack = Path(spec["path"])
    questions_by_id = {
        q["id"]: q for line in (pack / "inputs.jsonl").read_text().splitlines() if (q := json.loads(line))
    }
    for row in rows:
        if row["split"] != "development":
            continue
        question = questions_by_id[row["id"]]
        if row["task"] != question["task"]:
            raise ValueError("Measured task changed")
        records = []
        for role in ("original", "updated"):
            record = read_json(io.answerfile(session, role, row))
            grade = grade_answer(question["expected"], record["answer"])
            if record["finish"] != "stop":
                grade["correct"] = False
                if "single_box" in grade:
                    grade["single_box"] = False
            if fingerprint(record["grade"]) != fingerprint(
                dict(id=row["id"], task=question["task"], **grade)
            ):
                raise ValueError("Endpoint grade changed")
            records.append(record)
        yield question, *records


def endpoint_score(pairs, sizes, rules):
    outcomes = [
        dict(
            id=row["id"],
            family=row["family"],
            behavior=row["task"],
            reference=original["grade"]["correct"],
            updated=updated["grade"]["correct"],
            proposed=updated["grade"]["correct"],
        )
        for row, original, updated in pairs
    ]
    if Counter(r["behavior"] for r in outcomes) != sizes or len({o["family"] for o in outcomes}) != len(
        outcomes
    ):
        raise ValueError("Unexpected measured family counts")
    score = score_outcomes(outcomes, rules, max_stable_damage=STABLE_LIMIT)
    checks = endpoint_checks(score["checks"])
    details = {}
    for task, behavior in score["behaviors"].items():
        details[task] = {k: behavior["families"][k] for k in ("n", "reference", "updated", "lost", "gains")}
        details[task]["criteria"] = {k: v for k, v in behavior["criteria"].items() if f"{task}/{k}" in checks}
    return checks, details


def status(checks):
    values = set(checks.values())
    if "fail" in values:
        return "fail"
    return "pass" if values == {"pass"} else "inconclusive"


def summarize(records, sizes, rules, group):
    pairs = list(records)
    checks, details = endpoint_score(pairs, sizes, rules)
    diagnostics = defaultdict(Counter)
    for row, original, updated in pairs:
        task = row["task"]
        counts = diagnostics[task + "/" + group(row)]
        counts["n"] += 1
        for role, record in (("original", original), ("updated", updated)):
            grade = record["grade"]
            reason = (
                "truncated"
                if record["finish"] != "stop"
                else "correct"
                if grade["correct"]
                else "invalid"
                if not grade["valid"]
                else "wrong_value"
            )
            counts[f"{role}_{reason}"] += 1
    return {"status": status(checks), "checks": checks, "details": details, "diagnostics": diagnostics}
