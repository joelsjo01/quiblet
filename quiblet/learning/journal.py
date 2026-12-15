"""Immutable study registration and recoverable local job commits."""

from pathlib import Path
import time

from .. import investigator as gen
from ..supervision import fingerprint


_CHECKPOINT_FIELDS = {"mode", "policy", "parent", "job_sha256", "history", "optimizer", "features",
                      "parameters", "mlx_peak_bytes", "versions", "device", "preparation_seconds", "worker_seconds"}


def _receipts(directory):
    """Bind the small files used for recovery, including nested attempts."""
    patterns = ("intent.json", "session/session.json", "grade/assessment.json", "pause.json",
                "*/intent.json", "*/result.json", "*/session/session.json", "*/grade/assessment.json",
                "controls/selection.json", "controls/controls.json", "update/checkpoint.json")
    return {str(p.relative_to(directory)): gen.sha(p) for pattern in patterns for p in directory.glob(pattern)}


def _committed(directory, identity):
    saved = gen.read(directory / "result.json")
    if (saved["input"] != identity or saved["digest"] != fingerprint(saved["result"])
            or saved.get("receipts") != _receipts(directory)):
        raise ValueError(f"Different or altered job at {directory}")
    return saved["result"]


def completed(directory, identity, operation):
    """Reuse a sealed job on restart. Never reissue an uncertain side effect."""
    path = directory / "result.json"
    if path.exists():
        return _committed(directory, identity)
    directory.mkdir(exist_ok=True)
    intent = directory / "intent.json"
    if intent.exists() and gen.read(intent)["input"] != identity:
        raise ValueError("In-flight job identity changed")
    if not intent.exists():
        gen.write(intent, {"input": identity, "started": time.time()})
    result = dict(operation())
    result["elapsed_seconds"] = time.time() - gen.read(intent)["started"]
    gen.write(path, {"input": identity, "digest": fingerprint(result), "result": result,
                     "receipts": _receipts(directory)})
    return result


def prepare_local_retry(directory):
    """Only for pure local checks whose parent job has no committed result."""
    if directory.exists():
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("Unexpected local checker directory")
        directory.rename(directory.with_name(f"{directory.name}-uncommitted-{time.time_ns()}"))


def check_checkpoint(row):
    """Revalidate all artifacts required to continue from a committed update."""
    policy = row.get("policy", {})
    if not policy.get("adapter") or "alias" in row:
        return
    directory = Path(policy["adapter"]).parent
    state = row["optimizer"]
    saved = gen.read(directory / "checkpoint.json")
    if (saved.keys() != _CHECKPOINT_FIELDS or not saved["history"] or not saved["features"]
            or saved["mode"] not in ("sft", "rloo", "refit")
            or gen.sha(policy["adapter"]) != policy["sha256"]
            or gen.sha(state["file"]) != state["sha256"]
            or gen.sha(directory / "job.json") != row["job_sha256"]
            or any(k not in row or row[k] != v for k, v in saved.items())):
        raise ValueError("Saved optimizer, job or policy no longer matches the study")


def _verify_history(root, registration, jobs):
    """Check durable high-water marks before writing progress or starting new work."""
    identity = fingerprint(registration)
    names = [j["id"] for j in jobs]
    progress = root / "progress.json"
    done = gen.read(progress) if progress.exists() else None
    if progress.exists() and (not isinstance(done, dict) or done.get("identity") != identity
                              or not isinstance(done.get("completed"), list)
                              or done["completed"] != names[:len(done["completed"])]):
        raise ValueError("Inconsistent study progress")
    path = root / "study.json"
    summary = gen.read(path) if path.exists() else None
    if path.exists() and (not isinstance(summary, dict) or not isinstance(summary.get("results"), dict)
                          or not {"identity", "plan_sha256", "chain"} <= summary.keys()):
        raise ValueError("Incomplete study summary")
    count = len(summary["results"]) - 1 if summary else 0
    if summary and (count <= 0 or count > len(jobs) or summary["identity"] != identity
                    or summary["plan_sha256"] != fingerprint({**registration["plan"], "jobs": jobs[:count]})
                    or summary["results"].get("base") != {"policy": registration["base"]}):
        raise ValueError("Inconsistent study summary")
    required = max(count, len(done["completed"]) if done else 0)
    chain = identity
    for i, job in enumerate(jobs):
        folder = root / "jobs" / job["id"]
        if not (folder / "result.json").exists():
            if i < required or any((root / "jobs" / name).exists() for name in names[i+1:]):
                raise ValueError(f"Missing committed job at {folder}")
            break
        key = fingerprint([chain, job])
        result = _committed(folder, key)
        chain = fingerprint([key, result])
        if i < count and (summary["results"].get(job["id"]) != result
                          or i + 1 == count and chain != summary["chain"]):
            raise ValueError("Committed jobs differ from the study summary")


def register(root, pinned, *, extend=False):
    """Allow explicit append-only batches while keeping earlier job identities fixed."""
    path = root / "registration.json"
    if not path.exists():
        if extend:
            raise ValueError("An extension needs an existing completed study")
        gen.write(root / "config.json", pinned["plan"]["config"])
        gen.write(path, {**pinned, "epoch": int(time.time())})
    original = gen.read(path)
    plan = pinned["plan"]
    expected = {**pinned, "epoch": original["epoch"], "plan": {**plan, "jobs": original["plan"]["jobs"]}}
    if fingerprint(expected) != fingerprint(original):
        raise ValueError("This output belongs to a different study or source version")
    jobs = list(original["plan"]["jobs"])
    ledger = root / "extensions.json"
    entries = gen.read(ledger) if ledger.exists() else []
    for entry in entries:
        if entry["previous"] != fingerprint({**plan, "jobs": jobs}) or not entry["jobs"]:
            raise ValueError("Inconsistent study extension")
        jobs.extend(entry["jobs"])
    _verify_history(root, original, jobs)
    if fingerprint(plan["jobs"]) == fingerprint(jobs):
        return original
    if not extend or fingerprint(plan["jobs"][:len(jobs)]) != fingerprint(jobs):
        raise ValueError("Job list changed. Only explicit append-only extensions are supported")
    previous = fingerprint({**plan, "jobs": jobs})
    summary = root / "study.json"
    if not summary.exists() or gen.read(summary).get("plan_sha256") != previous:
        raise ValueError("Finish the registered jobs before extending the queue")
    for row in gen.read(summary)["results"].values():
        check_checkpoint(row)
    extra = plan["jobs"][len(jobs):]
    gen.write(ledger, [*entries, {"previous": previous, "jobs": extra, "epoch": int(time.time())}])
    return original
