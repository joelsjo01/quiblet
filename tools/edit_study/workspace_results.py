"""Compare matched workspaces after the runner has audited every attempt."""

import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from quiblet import continuity
from quiblet.cases import verified_bytes
from quiblet.learning.assessment import endpoint_checks

ARMS = ("current", "inspect", "six")


def _public_tests(record):
    """Keep test IDs and both visible splits, even for an unsubmitted alternative."""
    for turn in record["turns"]:
        observation = continuity._test_result(turn)
        if not observation:
            continue
        index = observation["test"]
        row = dict(test=index, turn=turn["turn"] + 1, valid=observation["valid"])
        if row["valid"]:
            test = record["tests"][index]
            row["patch"] = None if test["validation"]["empty"] else test["patch_sha256"]
            for split, scores in observation["development"]["scores"].items():
                row[split] = continuity._test_counts(scores["totals"])
        yield row


def _trial(result):
    grade = result["grade"]
    path = Path(result["directory"]) / "session.json"
    record = json.loads(verified_bytes(path, grade["session_sha256"]))
    public = list(_public_tests(record))
    changed = [r for r in public if r.get("patch")]
    patches = {r["patch"] for r in changed}
    selected = grade.get("test")
    probes = record["commands"]  # python is the only command tool in the edit workspace.
    checks = grade.get("checks", {})
    failures = {k: v for k, v in checks.items() if v != "pass"}
    # Recovery alone can fail on an otherwise safe edit. A stop has no measured outcome.
    endpoints = endpoint_checks(checks)
    preservation_failed = grade["status"] == "graded" and any(
        v == "fail" and not k.endswith("/recovery") and k not in endpoints for k, v in failures.items()
    )
    costs = dict(
        elapsed_seconds=result["elapsed_seconds"],
        investigation_seconds=grade["investigation_seconds"],
        assessment_seconds=grade["assessment_seconds"],
        generation_seconds=sum(g.get("total_seconds", 0) for g in record["generations"]),
        probe_seconds=sum(p["wall_seconds"] for p in probes),
        test_seconds=sum(t["wall_seconds"] for t in record["tests"]),
        output_tokens=grade["output_tokens"],
    )
    counts = dict(
        starts=1,
        turns=grade["turns"],
        action_errors=sum(
            o.get("type") == "action_error" for t in record["turns"] for o in t["observations"]
        ),
        probes=len(probes),
        probe_errors=sum(p["status"] != "ok" for p in probes),
        tests=len(public),
        invalid_tests=sum(not r["valid"] for r in public),
        empty_tests=sum(r["valid"] and r["patch"] is None for r in public),
        changed_tests=len(changed),
        distinct_changed_patches=len(patches),
        tests_beyond_four=max(0, len(public) - 4),
        new_patches_beyond_four=len(patches - {r["patch"] for r in changed if r["test"] < 4}),
        submitted_beyond_four=selected is not None and selected >= 4,
        submissions=grade["submitted"],
        submitted_changes=grade["replayed"] and not grade["unchanged"],
        voluntary_stops=grade["termination"] == "model_stop",
        failed_attempts=grade["status"] == "failed",
        inconclusive=grade["status"] == "inconclusive",
        preservation_failures=preservation_failed,
    )
    return dict(
        success=grade["success"],
        status=grade["status"],
        termination=grade["termination"],
        selected=selected,
        objective=grade.get("objective"),
        unmet_checks=failures,
        public=public,
        counts=counts,
        costs=costs,
    )


def summarize(jobs, results, controls):
    """Use every scheduled start in the denominator, including stops and inconclusive grades."""
    trials, openings = {}, {}
    starts = defaultdict(dict)
    totals = {arm: Counter() for arm in ARMS}
    fixed = set()
    for job in jobs:
        key, arm, case, seed = (job[k] for k in ("id", "arm", "case", "seed"))
        row = results[key]
        grade = row["grade"]
        opening = grade["first_prompt_sha256"]
        if (
            arm not in totals
            or key in trials
            or arm in starts[case, seed]
            or (case, seed) != (grade["case_id"], grade["arm_seed"])
            or grade["status"] not in ("failed", "graded", "inconclusive")
            or grade["assisted"]
            or grade["actor"] != "student"
            or grade["split"] != "train"
            or grade["start_turn"] != 0
            or openings.setdefault((arm, case), opening) != opening
        ):
            raise ValueError("Invalid or repeated workspace trial")
        fixed.add((grade["policy_sha256"], grade["max_turns"], grade["wall_seconds"]))
        trial = _trial(row)
        trials[key] = dict(case=case, arm=arm, seed=seed, **trial)
        starts[case, seed][arm] = trial["success"]
        totals[arm].update(trial["counts"])
        totals[arm].update(trial["costs"])
    if (
        len(fixed) != 1
        or Counter(case for case, _ in starts) != {case: 2 for case in controls}
        or any(outcomes.keys() != set(ARMS) for outcomes in starts.values())
    ):
        raise ValueError("Expected matched workspaces, checkpoint, cases, seeds and time budgets")
    paired = {}
    for baseline, candidate in combinations(ARMS, 2):
        deltas = [s[candidate] - s[baseline] for s in starts.values()]
        paired[f"{candidate}_vs_{baseline}"] = dict(
            wins=deltas.count(1), losses=deltas.count(-1), ties=deltas.count(0)
        )
    return dict(
        successes={arm: sum(s[arm] for s in starts.values()) for arm in ARMS},
        paired=paired,
        by_case={
            case: dict(
                controls=control["arms"],
                starts=[dict(seed=seed, **s) for (name, seed), s in starts.items() if name == case],
            )
            for case, control in controls.items()
        },
        totals={arm: dict(total) for arm, total in totals.items()},
        trials=trials,
        scope=(
            "Matched starts on familiar training cases. Public counts describe all questions. "
            "Independent checks decide success. Distinct changed patch hashes are counted per start. "
            "Generation, probes and tests are included in investigation time. Elapsed time includes pauses."
        ),
    )
