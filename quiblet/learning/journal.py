"""Immutable study registration and recoverable local job commits."""

import fcntl
import math
import os
import stat
import time
from contextlib import contextmanager
from pathlib import Path

from .. import investigator as gen
from ..supervision import fingerprint

_CHECKPOINT_FIELDS = {
    "mode",
    "policy",
    "parent",
    "job_sha256",
    "history",
    "optimizer",
    "features",
    "parameters",
    "mlx_peak_bytes",
    "versions",
    "device",
    "preparation_seconds",
    "worker_seconds",
}


@contextmanager
def locked_output(root):
    """Own a study until its final publication, without waiting on other writers or FIFOs."""
    path = root / "LOCK"
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("Study lock must be a private regular file")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not os.path.samestat(info, path.lstat()):
            raise ValueError("Study lock changed during acquisition")
        yield
    finally:
        os.close(fd)


def check_initial_output(root, config):
    """Before registration only an identical config and interrupted atomic writes can exist."""
    for path in root.iterdir():
        if (
            path.is_symlink()
            or not path.is_file()
            or path.stat().st_nlink != 1
            or not (
                path.name in {"LOCK", "config.json.tmp", "registration.json.tmp", "config.json"}
                or path.match(".config.json.*.tmp")
                or path.match(".registration.json.*.tmp")
            )
            or (path.name == "config.json" and fingerprint(gen.read(path)) != fingerprint(config))
        ):
            raise ValueError("Expected new output or the original registered study")


def _receipts(directory):
    """Bind the small files used for recovery, including nested attempts."""
    patterns = (
        "intent.json",
        "session/session.json",
        "grade/assessment.json",
        "pause.json",
        "*/intent.json",
        "*/result.json",
        "*/session/session.json",
        "*/grade/assessment.json",
        "controls/selection.json",
        "controls/controls.json",
        "update/checkpoint.json",
    )
    return {
        str(p.relative_to(directory)): gen.sha(p) for pattern in patterns for p in directory.glob(pattern)
    }


def _committed(directory, identity):
    if directory.is_symlink() or (directory / "result.json").is_symlink():
        raise ValueError(f"Unexpected linked job at {directory}")
    saved = gen.read(directory / "result.json")
    if (
        saved["input"] != identity
        or saved["digest"] != fingerprint(saved["result"])
        or saved.get("receipts") != _receipts(directory)
    ):
        raise ValueError(f"Different or altered job at {directory}")
    return saved["result"]


def completed(directory, identity, operation):
    """Reuse a sealed job on restart. Never reissue an uncertain side effect."""
    path = directory / "result.json"
    intent = directory / "intent.json"
    if directory.is_symlink() or path.is_symlink() or intent.is_symlink():
        raise ValueError(f"Unexpected linked job at {directory}")
    if path.exists():
        return _committed(directory, identity)
    directory.mkdir(exist_ok=True)
    if not intent.exists():
        gen.write(intent, {"input": identity, "started": time.time()})
    before = gen.read(intent)
    if (
        before["input"] != identity
        or type(before["started"]) not in (int, float)
        or not math.isfinite(before["started"])
        or not 0 <= before["started"] <= time.time()
    ):
        raise ValueError("In-flight job identity or start time changed")
    result = dict(operation())
    if gen.read(intent) != before:
        raise ValueError("Job intent changed before commit")
    result["elapsed_seconds"] = time.time() - before["started"]
    gen.write(
        path,
        {
            "input": identity,
            "digest": fingerprint(result),
            "result": result,
            "receipts": _receipts(directory),
        },
    )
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
        if "mode" in row:
            raise ValueError("An optimizer update needs its own adapter")
        return
    directory = Path(policy["adapter"]).parent
    state = row["optimizer"]
    paths = (
        Path(policy["adapter"]),
        Path(state["file"]),
        directory / "job.json",
        directory / "checkpoint.json",
    )
    if (
        directory.is_symlink()
        or any(p.parent != directory or p.is_symlink() or not p.is_file() for p in paths)
        or len(set(paths)) != len(paths)
    ):
        raise ValueError("Missing or linked optimizer artifacts")
    saved = gen.read(directory / "checkpoint.json")
    if (
        saved.keys() != _CHECKPOINT_FIELDS
        or not saved["history"]
        or not saved["features"]
        or saved["mode"] not in ("sft", "rloo", "refit")
        or gen.sha(policy["adapter"]) != policy["sha256"]
        or gen.sha(state["file"]) != state["sha256"]
        or gen.sha(directory / "job.json") != row["job_sha256"]
        or any(k not in row or row[k] != v for k, v in saved.items())
    ):
        raise ValueError("Saved optimizer, job or policy no longer matches the study")


def _verify_history(root, registration, jobs):
    """Check durable high-water marks before writing progress or starting new work."""
    identity = fingerprint(registration)
    names = [j["id"] for j in jobs]
    progress = root / "progress.json"
    done = gen.read(progress) if progress.exists() else None
    if (root / "jobs").is_symlink():
        raise ValueError("Unexpected linked study jobs")
    if progress.exists() and (
        not isinstance(done, dict)
        or done.get("identity") != identity
        or not isinstance(done.get("completed"), list)
        or done["completed"] != names[: len(done["completed"])]
    ):
        raise ValueError("Inconsistent study progress")
    path = root / "study.json"
    summary = gen.read(path) if path.exists() else None
    if path.exists() and (
        not isinstance(summary, dict)
        or not isinstance(summary.get("results"), dict)
        or not {"identity", "plan_sha256", "chain"} <= summary.keys()
    ):
        raise ValueError("Incomplete study summary")
    count = len(summary["results"]) - 1 if summary else 0
    if summary and (
        count <= 0
        or count > len(jobs)
        or summary["identity"] != identity
        or summary["plan_sha256"] != fingerprint({**registration["plan"], "jobs": jobs[:count]})
        or summary["results"].get("base") != {"policy": registration["base"]}
    ):
        raise ValueError("Inconsistent study summary")
    if done:
        n = len(done["completed"])
        current = done.get("current")
        # A crash can leave progress one write behind a completed summary,
        # including just before an append-only extension.
        recorded = jobs[:count] if n < count else jobs[:n] if current is None else jobs
        if (
            "current" not in done
            or (current is None and (not summary or n != count))
            or (current is not None and (n == len(jobs) or current != names[n]))
            or done.get("plan_sha256") != fingerprint({**registration["plan"], "jobs": recorded})
        ):
            raise ValueError("Progress disagrees with the registered job order")
    required = max(count, len(done["completed"]) if done else 0)
    chain = identity
    for i, job in enumerate(jobs):
        folder = root / "jobs" / job["id"]
        if not (folder / "result.json").exists():
            if i < required or any((root / "jobs" / name).exists() for name in names[i + 1 :]):
                raise ValueError(f"Missing committed job at {folder}")
            break
        key = fingerprint([chain, job])
        result = _committed(folder, key)
        chain = fingerprint([key, result])
        if i < count and (
            summary["results"].get(job["id"]) != result or i + 1 == count and chain != summary["chain"]
        ):
            raise ValueError("Committed jobs differ from the study summary")


def register(root, pinned, *, extend=False):
    """Allow explicit append-only batches while keeping earlier job identities fixed."""
    path = root / "registration.json"
    plan = pinned["plan"]
    if any(p.is_symlink() for p in root.iterdir()):
        raise ValueError("Unexpected link in study output")
    for job in plan["jobs"]:
        folder = root / "jobs" / job["id"]
        if folder.is_symlink() or (folder / "update").is_symlink():
            raise ValueError("Unexpected linked study job")
    if not path.exists():
        if extend:
            raise ValueError("An extension needs an existing completed study")
        check_initial_output(root, plan["config"])
        if not (root / "config.json").exists():
            gen.write(root / "config.json", plan["config"])
        gen.write(path, {**pinned, "epoch": int(time.time())})
    original = gen.read(path)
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
    if not extend or fingerprint(plan["jobs"][: len(jobs)]) != fingerprint(jobs):
        raise ValueError("Job list changed. Only explicit append-only extensions are supported")
    previous = fingerprint({**plan, "jobs": jobs})
    summary = root / "study.json"
    if not summary.exists() or gen.read(summary).get("plan_sha256") != previous:
        raise ValueError("Finish the registered jobs before extending the queue")
    for row in gen.read(summary)["results"].values():
        check_checkpoint(row)
    extra = plan["jobs"][len(jobs) :]
    gen.write(ledger, [*entries, {"previous": previous, "jobs": extra, "epoch": int(time.time())}])
    return original
