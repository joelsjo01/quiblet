"""Reconstruct the original demonstrations and label only verified teacher recoveries."""

import json
from collections import Counter, defaultdict
from math import sqrt

from quiblet import investigator as gen, research_investigator as flow
from quiblet.cases import verified_bytes
from quiblet.learning import batches
from quiblet.supervision import fingerprint
from tools.paired_sft import examples, pilot


def originals():
    manifest = json.loads(verified_bytes(pilot.INPUTS / "manifest.json", pilot.MANIFEST))
    jobs = pilot._inputs(manifest)
    examples.verify_examples(pilot.COLLECTION / "selected", jobs)
    rows = jobs["clean"]["items"]
    if len(rows) != 74 or len({r["case"] for r in rows}) != 12:
        raise ValueError("Incomplete original demonstrations")
    return rows


def _balanced(rows):
    # Split half the objective equally among cases. Within a case, identical
    # responses in n different contexts get sqrt(n) times a singleton's mass.
    counts = Counter((r["case"], tuple(r["tokens"])) for r in rows)
    shares = [1 / sqrt(counts[r["case"], tuple(r["tokens"])]) for r in rows]
    totals = defaultdict(float)
    for row, share in zip(rows, shares, strict=True):
        totals[row["case"]] += share
    return [
        dict(row, weight=0.5 * share / totals[row["case"]] / len(totals))
        for row, share in zip(rows, shares, strict=True)
    ]


def _expected_action(action, protocol):
    # The runtime fills omitted defaults (e.g. remember.evidence).
    arguments = dict(action)
    name = arguments.pop("action")
    return flow.validate_native_action(name, arguments, tools=gen.read(protocol)["tools"])


def _staged_context(lesson, suffix):
    """Check that the public evidence behind a constructed correction actually occurred."""
    observations = [t["observations"][0] for t in suffix]
    if lesson == "fix-import":
        failed = observations[1]
        stderr = failed.get("execution", {}).get("stderr", {}).get("text", "")
        return failed.get("valid") is False and "NameError" in stderr and "torch" in stderr
    output = observations[0].get("stdout", {}).get("text", "")
    if lesson == "check-scorer":
        return observations[0].get("status") == "ok" and "direct equality: False host: True" in output
    if lesson == "convert-probe":
        return observations[0].get("status") == "ok" and "first numeric box only, out of 10 each:" in output
    if lesson == "keep-earlier":
        return observations[3].get("valid") is True
    return True


def _suffix(job, attempt, model):
    record, grade = batches.admitted(attempt)
    start = job["turn"]
    suffix = record["turns"][start:]
    if (
        grade["case_id"] != job["case"]
        or record["learning"]["start_turn"] != start
        or not grade["assisted"]
        or grade["eligible_for_rl"]
        or grade["paid_usd"]
        or grade["paid_eur"]
        or grade["status"] == "infra_error"
    ):
        raise ValueError("Unexpected lesson provenance")
    if not grade["success"]:
        return []
    if (
        any(
            t["actions"] != [_expected_action(a, t["protocol"])]
            for t, a in zip(suffix, job["actions"], strict=True)
        )
        or grade["test"] != job["actions"][-1]["test"]
    ):
        raise ValueError("Unexpected teacher actions or selected repair")
    if not _staged_context(job["lesson"], suffix):
        return []
    rows, _ = batches.supervised([attempt], model)
    return _labels(job, rows)


def _labels(job, rows):
    # Offsets refer to recorded turns. Filtering a failed test must not shift them.
    allowed = {job["turn"] + i for i in range(len(job["actions"])) if i not in job["exclude"]}
    kept = [row for row in rows if row["turn"] in allowed]
    if {r["turn"] for r in kept} != allowed or len(kept) != len(allowed):
        raise ValueError(f"Unusable teacher action in {job['id']}")
    return kept


def assemble(clean, jobs, results, model):
    recovered, audit = [], {}
    for job in jobs:
        attempt = results[job["id"]]
        rows = _suffix(job, attempt, model)
        recovered.extend(rows)
        audit[job["id"]] = dict(
            lesson=job["lesson"],
            assessment=attempt["grade_sha256"],
            success=attempt["grade"]["success"],
            labelled_turns=[row["turn"] for row in rows],
        )
    covered = {j["case"] for j in jobs if audit[j["id"]]["labelled_turns"]}
    if len(covered) != 3 or len({r["case"] for r in recovered}) != 3:
        raise ValueError("Need independently verified corrections for all three cases")
    if not {r["case"] for r in recovered} <= {r["case"] for r in clean}:
        raise ValueError("Correction outside the original training cohort")
    items = _balanced(clean) + _balanced(recovered)
    if len({fingerprint([r["prompt"], r["tokens"]]) for r in items}) != len(items):
        raise ValueError("Repeated supervision on the same decision")
    manifest = dict(
        lessons=audit,
        original=len(clean),
        corrective=len(recovered),
        labelled_tokens=sum(sum(r["mask"]) for r in items),
        items_sha256=fingerprint(items),
    )
    return items, manifest
