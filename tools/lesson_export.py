"""Export matched clean and correction lessons from a completed local learning study."""

import argparse
import fcntl
import json
import tempfile
from pathlib import Path

from quiblet.cases import digest, read_json, write_json
from quiblet.learning import batches, branches, journal
from quiblet.research_investigator import public_development
from quiblet.supervision import fingerprint

ARMS = ("clean", "correction")


def _history(root):
    registration = read_json(root / "registration.json")
    plan = registration["plan"]
    ledger = root / "extensions.json"
    for extension in read_json(ledger) if ledger.exists() else []:
        if extension["previous"] != fingerprint(plan) or not extension["jobs"]:
            raise ValueError("Invalid study extension")
        plan = {**plan, "jobs": plan["jobs"] + extension["jobs"]}
    journal._verify_history(root, registration, plan["jobs"])
    study = read_json(root / "study.json")
    jobs = {j["id"]: j for j in plan["jobs"]}
    if (
        study["plan_sha256"] != fingerprint(plan)
        or len(jobs) != len(plan["jobs"])
        or study["results"].keys() != set(jobs) | {"base"}
    ):
        raise ValueError("Finish the entire registered study before exporting")
    return plan, jobs, study


def _lesson(root, jobs, study, name, case, correction):
    job = jobs[name]
    attempt = study["results"][name]
    grade = attempt.get("grade", {})
    if (
        job["kind"] != "teach"
        or job["case"] != case["id"]
        or ("prefix" in job) != correction
        or grade.get("case_id") != case["id"]
        or grade["case_sha256"] != fingerprint(case)
        or grade["panel_sha256"] != case["panel_sha256"]
        or grade["split"] != "train"
        or grade["status"] != "graded"
        or grade["success"] is not True
        or grade["replayed"] is not True
        or grade["submitted"] is not True
        or grade["assisted"] is not True
        or grade["actor"] != "teacher"
        or grade["eligible_for_rl"] is not False
    ):
        raise ValueError(f"{name} must be a successful, replayed training lesson in the requested arm")
    session = root / "jobs" / name / "attempt/session"
    if Path(attempt["directory"]) != session:
        raise ValueError("Lesson belongs to a different study")
    record = read_json(session / "session.json")
    start = grade["start_turn"]
    if correction:
        prefix = job["prefix"]
        source = jobs[prefix]
        snapshot = study["results"][prefix]["snapshot"]
        origin = {k: snapshot[k] for k in ("directory", "turns", "session_sha256")}
        opening = root / "jobs" / prefix / "attempt/session"
        if (
            source["kind"] != "prefix"
            or source["case"] != case["id"]
            or not start
            or not start == snapshot["turns"] == source["turns"]
            or snapshot["case_sha256"] != grade["case_sha256"]
            or Path(snapshot["directory"]) != opening
            or record.get("branch_origin") != origin
            or grade["state"] != fingerprint(snapshot)
            or any(
                snapshot.get(k) != v or k not in snapshot for k, v in branches.mutable_state(opening).items()
            )
            or record["generations"][:start] != read_json(opening / "session.json")["generations"]
            or any("teacher" in g for g in record["generations"][:start])
        ):
            raise ValueError("Correction does not follow the registered student prefix")
        previous = record["turns"][:start]
        if any(a["action"] == "test" for row in previous for a in row["actions"]):
            raise ValueError("These scripts assume the first teacher test has index zero")
        if previous[-1]["exchange"]["id"] not in record["turns"][start]["context"]["retained_exchange_ids"]:
            raise ValueError("First teacher decision lost the student's last exchange")
    elif start != 0 or "branch_origin" in record:
        raise ValueError("Expected an unbranched demonstration")
    if (
        not 0 <= start < grade["turns"] == len(record["turns"]) == len(record["generations"])
        or start != record["learning"]["start_turn"]
        or grade["state"] != record["learning"]["state"]
    ):
        raise ValueError("Changed lesson boundaries")
    return attempt, record


def _evidence(attempt, record):
    """Same calls must measure the same patches and select the same tested repair."""
    grade, selected = attempt["grade"], record["selection"]
    tests = record["tests"]
    index = selected["test"]
    if (
        type(index) is not int
        or not 0 <= index < len(tests)
        or grade["test"] != index
        or any(not t["valid"] for t in tests)
        or not grade["patch_sha256"] == selected["patch_sha256"] == tests[index]["patch_sha256"]
    ):
        raise ValueError("Inconsistent test selection")
    trials = [(t["strategy"], t["patch_sha256"], public_development(t["development"])) for t in tests]
    return fingerprint([index, trials, grade["checks"], grade["objective"]])


def _arm(lessons, model, tokenizer):
    rows, rejected = batches.supervised([attempt for attempt, _ in lessons], model)
    if rejected:
        raise ValueError("Rejected lesson")
    targets, receipts = [], []
    for attempt, record in sorted(lessons, key=lambda x: x[0]["grade"]["case_sha256"]):
        grade = attempt["grade"]
        case, start = grade["case_sha256"], grade["start_turn"]
        selected = [r for r in rows if r["case"] == case]
        if [r["turn"] for r in selected] != list(range(start, grade["turns"])):
            raise ValueError("Missing or repeated teacher decision, or student labels included")
        for row in selected:
            turn = row["turn"]
            action = record["generations"][turn]["final_response"]
            target = tokenizer.encode(action + "<|im_end|>", add_special_tokens=False)
            offset = len(row["tokens"]) - len(target)
            if (
                row["assessment"] != attempt["grade_sha256"]
                or row["generation"] != record["turns"][turn]["generation_sha256"]
                or row["weight"] != 1.0 / len(lessons) / len(selected)
                or offset <= 0
                or tokenizer.decode(row["tokens"][:offset], skip_special_tokens=False) != "\n</think>\n\n"
                or row["tokens"][offset:] != target
                or any(type(b) is not bool for b in row["mask"])
                or row["mask"] != [False] * offset + [True] * len(target)
            ):
                raise ValueError("Invalid teacher label boundary, attribution or weight")
            targets.append((case, row["tokens"], row["mask"], row["weight"]))
        receipts.append(
            dict(
                case=grade["case_id"],
                assessment=attempt["grade_sha256"],
                session=grade["session_sha256"],
                start_turn=start,
                decisions=len(selected),
                labels=sum(sum(r["mask"]) for r in selected),
            )
        )
    if len(targets) != len(rows):
        raise ValueError("Unexpected case in supervised batch")
    return rows, targets, receipts


def export(study, output, pairs):
    """Write the two input batches exactly as the supervised worker would receive them."""
    root = Path(study).resolve()
    if root.name == "study.json":
        root = root.parent
    output = Path(output).resolve()
    if output.exists() or output.is_relative_to(root):
        raise ValueError("Use a fresh output directory outside the study")
    with (root / "LOCK").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        plan, jobs, summary = _history(root)
        train = {c["id"]: c for c in plan["cases"]["cases"] if c["split"] == "train"}
        arms = {"clean": [], "correction": []}
        cases = {}
        for clean, correction in pairs:
            case = jobs.get(clean, {}).get("case")
            if case not in train or case in cases or correction not in jobs:
                raise ValueError("Specify one pair per distinct training case")
            cases[case] = dict(clean=clean, correction=correction)
            for arm, name in cases[case].items():
                arms[arm].append(_lesson(root, jobs, summary, name, train[case], arm == "correction"))
            evidence = {_evidence(*lessons[-1]) for lessons in arms.values()}
            if len(evidence) != 1:
                raise ValueError("Different patches or measured outcomes between arms")
            cases[case]["evidence_sha256"] = evidence.pop()
        if not cases:
            raise ValueError("Specify at least one pair")
        if {c[a] for c in cases.values() for a in arms} != {
            n for n, j in jobs.items() if j["kind"] == "teach"
        }:
            raise ValueError("Include every registered teaching job in the matched comparison")
        audit = dict(
            study_sha256=digest(root / "study.json"), plan_sha256=summary["plan_sha256"], pairs=cases
        )
        return publish(output, arms, plan["model"], audit)


def publish(output, arms, model, audit):
    """Publish both arms together only after comparing their exact supervised targets."""
    output.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = batches.tokenizer_for(model)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "lessons"
        stage.mkdir()
        for arm in ARMS:
            rows, targets, receipts = _arm(arms[arm], model, tokenizer)
            target_hash = fingerprint(targets)
            if audit.setdefault("targets_sha256", target_hash) != target_hash:
                raise ValueError("Supervised suffixes or weights differ between arms")
            path = stage / f"{arm}.jsonl"
            with path.open("x") as stream:
                for row in rows:
                    stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            audit[arm] = dict(
                sha256=digest(path),
                decisions=len(rows),
                lessons=receipts,
                prompt_tokens=sum(len(r["prompt"]) for r in rows),
                labels=sum(r["labels"] for r in receipts),
            )
        write_json(stage / "summary.json", audit)
        stage.rename(output)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pair", nargs=2, action="append", required=True, metavar=("CLEAN", "CORRECTION"))
    args = parser.parse_args()
    print(json.dumps(export(args.study, args.output, args.pair), indent=2))
