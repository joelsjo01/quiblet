"""Read-only, content-free progress from the local queue. No model or teacher access."""

import fcntl
import time
from collections import Counter
from pathlib import Path

from .. import investigator as gen


def _in_use(path):
    with path.open("rb") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def _attempts(folder, job):
    if job["kind"] in ("teach", "prefix"):
        yield folder / "attempt"
    elif job["kind"] == "rloo":
        for i in range(len(job["pairs"])):
            for j in range(2):
                yield folder / f"pair-{i:03d}-{j}"
    elif job["kind"] == "evaluate":
        for name in job["policies"]:
            yield folder / name


def _episode(record, totals):
    # A branch carries its parent's transcript. Charge the shared prefix once.
    start = record["learning"]["start_turn"]
    calls = record["generations"][start:]
    totals["investigation_seconds"] += record["wall_seconds"]
    totals["decisions"] += len(calls)
    for call in calls:
        receipt = call.get("teacher", {})
        totals["teacher_usd"] += receipt.get("paid_usd", 0)
        totals["teacher_eur"] += receipt.get("paid_eur", 0)
        totals["teacher_calls"] += int(bool(receipt))
        if receipt:
            continue
        totals["student_seconds"] += call.get("total_seconds", 0)
        totals["prompt_tokens"] += call.get("prompt_tokens", 0)
        totals["cached_tokens"] += call.get("prefix_cache", {}).get("cached_tokens", 0)
        totals["sampled_tokens"] += call.get("recorded_generation_tokens", 0)
        totals["repetitions"] += int(call.get("finish_reason") == "repetition")
        totals["mlx_peak_bytes"] = max(totals["mlx_peak_bytes"], call.get("mlx_peak_bytes", 0))


def status(root):
    root = Path(root)
    registration = gen.read(root / "registration.json")
    summary = root / "study.json"
    expected = len(gen.read(summary)["results"]) - 1 if summary.exists() else 0
    jobs = list(registration["plan"]["jobs"])
    if (root / "extensions.json").exists():
        for entry in gen.read(root / "extensions.json"):
            jobs.extend(entry["jobs"])
    totals = Counter()
    timeline = []
    for index, job in enumerate(jobs):
        path = root / "jobs" / job["id"]
        intent = path / "intent.json"
        if not intent.exists():
            if (path / "result.json").exists() or any(
                (root / "jobs" / later["id"]).exists() for later in jobs[index + 1 :]
            ):
                raise ValueError(f"Missing intent for {job['id']}")
            break
        row = {"id": job["id"], "kind": job["kind"]}
        for directory in _attempts(path, job):
            session = directory / "session/session.json"
            if session.exists():
                record = gen.read(session)
                if "learning" in record:
                    _episode(record, totals)
                    row["last_episode"] = {
                        "phase": record["phase"],
                        "turns": len(record["turns"]),
                        "termination": record.get("termination"),
                    }
            receipt = directory / "grade/assessment.json"
            if receipt.exists():
                grade = gen.read(receipt)
                totals["assessment_seconds"] += grade["assessment_seconds"]
                totals["assessed"] += 1
                totals["infrastructure_errors"] += int(grade["status"] == "infra_error")
        done = path / "result.json"
        if done.exists():
            result = gen.read(done)["result"]
            row["elapsed_seconds"] = result["elapsed_seconds"]
            if "skipped" in result:
                row["skipped"] = result["skipped"]
            if "pairs" in result:
                row["pairs"] = len(result["pairs"])
                row["different_rewards"] = sum(bool(p["advantage"]) for p in result["pairs"])
                row["excluded"] = len(result["excluded"])
                for key in ("min_informative_cases", "informative_cases", "informative_states"):
                    if key in result:
                        row[key] = result[key]
            if "history" in result:
                row["steps"] = len(result["history"])
                totals["update_worker_seconds"] += result["worker_seconds"]
                totals["mlx_peak_bytes"] = max(totals["mlx_peak_bytes"], result["mlx_peak_bytes"])
        else:
            row["uncommitted_seconds"] = time.time() - gen.read(intent)["started"]
        timeline.append(row)
    completed = sum("elapsed_seconds" in row for row in timeline)
    if expected > completed:
        raise ValueError("Committed jobs missing from study history")
    totals["uncached_tokens"] = totals["prompt_tokens"] - totals["cached_tokens"]
    return {
        "running": _in_use(root / "LOCK"),
        "stop_requested": (root / "STOP").exists(),
        "pause_requested": (root / "PAUSE").exists(),
        "jobs": len(jobs),
        "completed": completed,
        "timeline": timeline,
        "totals": dict(totals),
        "scope": "Recorded attempts only. Elapsed job times include pauses. Use the teacher ledger for billing.",
    }
