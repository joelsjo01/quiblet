"""Run a local catalog census and stage a measured public case for the investigator."""

import argparse
import fcntl
import signal
import subprocess
import tempfile
import time
from contextlib import contextmanager, redirect_stdout
from pathlib import Path

from . import checkpoint_screen as screen, screen_engine, screen_protocol as protocol, screen_report
from .supervision import fingerprint

ROLES = ("original", "updated")


def require_stop(pack):
    value = pack.get("require_stop", False)
    if type(value) is not bool:
        raise ValueError("require_stop must be a boolean")
    return value


def check_completion(record, packs, *, fresh=False):
    """Return whether a fresh grade changed. Never repair a cached grade."""
    required = require_stop(packs[record["pack"]])
    if "strict_pass_before_cap" in record and (fresh or not required):
        raise ValueError("Unexpected strict instruction override")
    if not required:
        return False
    grade = record["grade"]
    if (
        type(grade.get("correct")) is not bool
        or "score" in grade
        or "metric" in grade
        or type(grade.get("single_box", False)) is not bool
        or record["finish"] not in ("stop", "length")
    ):
        raise ValueError("require_stop needs binary grades and a known finish reason")
    if record["finish"] == "stop" or not (grade["correct"] or grade.get("single_box")):
        return False
    if not fresh:
        raise ValueError("Cached grade credits a truncated answer")
    # The grader saw only the text. Keep its individual instruction checks
    # separate from the host's decision to withhold whole-answer credit.
    if grade["correct"] and "strict_instructions" in grade:
        record["strict_pass_before_cap"] = True
    grade["correct"] = False
    if "single_box" in grade:
        grade["single_box"] = False
    return True


def check_completions(folder, profile, roles, *, fresh=False):
    packs = profile["packs"]
    if not any(require_stop(pack) for pack in packs.values()):
        return
    for role in roles:
        for path in (folder / role).glob("*.json"):
            record = screen.read(path)
            if check_completion(record, packs, fresh=fresh):
                screen.save(path, record)


def grading_pass(session, profile, out, roles):
    # The frozen external grader sees decoded text only. Apply generation
    # constraints where the host also has the original finish reason.
    screen.grading_pass(session, profile, out, roles)
    check_completions(out, profile, roles, fresh=True)


def prepare(source, scratch, overrides):
    profile = screen.read(source / "profile.json")
    pinned = screen.read(source / "manifest.json") if (source / "manifest.json").exists() else None
    if pinned and pinned["profile"] != profile:
        raise ValueError("Frozen catalog profile changed")
    status = source / "status.json"
    completed = (
        pinned and status.is_file() and screen.read(status)["status"] in ("finished", "development_complete")
    )
    if "learning_split" in profile:
        if profile["learning_split"] not in ("train", "development") or profile.get("discovery"):
            raise ValueError("Conflicting or reserved panel role")
    elif not completed and profile.get("discovery") is not True:
        raise ValueError("Use a public catalog or mark a new public profile discovery=true")
    profile["models"].update({k: str(v.resolve()) for k, v in overrides.items() if v})
    for role in ROLES:
        protocol.check_checkpoint(screen.modeldir(profile, role))
    for spec in profile["packs"].values():
        require_stop(spec)
        spec["path"] = str((source / spec["path"]).resolve())
        if type(spec["max_tokens"]) is not int or spec["max_tokens"] <= 0:
            raise ValueError("Invalid generation cap")
    # Only the host sees the source catalog and full rendered metadata.
    rows = screen.freeze(scratch, profile)
    manifest = screen.read(scratch / "manifest.json")
    if pinned and any(manifest[k] != pinned[k] for k in ("sources", "runner_sha256")):
        raise ValueError("Frozen catalog sources changed")
    groups = protocol.cohorts(manifest, rows)
    if "learning_split" not in profile and not groups["heldout"]:
        raise ValueError("A public case requires reserved examples")
    manifest["protocol"] = protocol.protocol(manifest, rows)
    manifest["cohorts"] = {name: fingerprint(group) for name, group in groups.items()}
    screen.save(scratch / "profile.json", profile)
    screen.save(scratch / "manifest.json", manifest)
    return manifest, groups


def generate(scratch, cache, manifest, role, group, log):
    """Reuse an endpoint only when the entire ordered queue and execution contract match."""
    start = time.monotonic()
    if (
        role not in ROLES
        or not group
        or any(row["split"] != "development" for row in group)
        or fingerprint(group) not in {manifest["cohorts"][name] for name in ("fit", "verify")}
    ):
        raise ValueError("Expected one frozen public cohort")
    key = fingerprint(
        [
            manifest["protocol"],
            manifest["runner_sha256"],
            manifest["versions"],
            manifest["models"][role],
            role,
            manifest["stop_ids"],
            manifest["dtype"],
            manifest["sources"],
            manifest["profile"]["packs"],
            group,
        ]
    )
    path = cache / f"{key}.json"
    (scratch / role).mkdir(exist_ok=True)
    hit = path.is_file()
    if hit:
        record = screen.read(path)
        answers = record["answers"]
        if record["sha256"] != fingerprint([key, answers]):
            raise ValueError("Cached cohort changed")
    else:
        with redirect_stdout(log):
            screen_engine.worker(scratch, scratch, role, group)
        answers = [screen.read(screen.answerfile(scratch, role, r)) for r in group]
    for r, a in zip(group, answers, strict=True):
        protocol.validate_answer(a, r, role, manifest["profile"]["packs"], graded=False)
        if hit:
            screen.save(screen.answerfile(scratch, role, r), a)
    if not hit:
        screen.save(path, {"answers": answers, "sha256": fingerprint([key, answers])})
    return {
        "key": key,
        "cached": hit,
        "seconds": time.monotonic() - start,
        "questions": len(group),
        "generated": 0 if hit else len(group),
        "output_tokens": sum(len(a["tokens"]) for a in answers),
        "peak_gpu_bytes_at_generation": max(a["peak_gpu_bytes"] for a in answers),
    }


def summarize(folder, public, *, export):
    records = {
        role: {r["id"]: screen.read(screen.answerfile(folder, role, r)) for r in public} for role in ROLES
    }
    result = screen_report.report(public, **records)
    if export:
        screen.save(folder / "report.json", result)
    return result


def census(scratch, output, cache, manifest, groups, start):
    costs = {}
    cache.mkdir(parents=True, exist_ok=True)
    public = groups["fit"] + groups["verify"]
    with (output / "run.log").open("a") as log:
        for name in ("fit", "verify"):
            costs[name] = {}
            for role in ROLES:
                print(screen.now(), name, role, len(groups[name]), flush=True)
                costs[name][role] = generate(scratch, cache, manifest, role, groups[name], log)
    t = time.monotonic()
    grading_pass(scratch, manifest["profile"], scratch, ROLES)
    costs["grading_seconds"] = time.monotonic() - t
    manifest["endpoints"] = protocol.endpoint_hashes(scratch, public, manifest["profile"]["packs"])
    result = summarize(scratch, public, export="learning_split" not in manifest["profile"])
    screen.save(scratch / "manifest.json", manifest)
    screen.save(
        scratch / "status.json",
        {
            "status": "development_complete",
            "manifest_sha256": screen.digest(scratch / "manifest.json"),
            "scored": dict.fromkeys(ROLES, len(public)),
            "costs": costs,
            "elapsed_seconds": time.monotonic() - start,
        },
    )
    return result


def stage(session):
    destination = session.parent / "cases"
    subprocess.run(
        [str(screen.ROOT / ".venv/bin/python"), "-m", "quiblet.screen_case", str(session), str(destination)],
        cwd=screen.ROOT,
        stdout=subprocess.DEVNULL,
        check=True,
    )
    return destination


def run(source, store, overrides=None, *, seconds=None):
    start = time.monotonic()
    source, store = source.resolve(), store.resolve()
    if store == source or store.is_relative_to(source):
        raise ValueError("Use a separate output directory outside the catalog")
    store.mkdir(parents=True, exist_ok=True)
    with _budget(seconds), (store / ".lock").open("a") as lock, tempfile.TemporaryDirectory(dir=store) as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        scratch = Path(tmp)
        manifest, groups = prepare(source, scratch, overrides or {})
        independent = "learning_split" in manifest["profile"]
        output = store / fingerprint(manifest)
        output.mkdir(exist_ok=True)
        session = output / "screen"
        print(f"Host screen in {session}", flush=True)
        if session.exists():
            saved = screen.read(session / "manifest.json")
            if {k: v for k, v in saved.items() if k != "endpoints"} != manifest or any(
                screen.digest(session / f) != screen.digest(scratch / f)
                for f in ("rendered-inputs.json", "profile.json")
            ):
                raise ValueError("Completed screen differs from the frozen inputs")
            protocol.verify(session, saved, screen.read(scratch / "rendered-inputs.json"))
            check_completions(session, saved["profile"], ROLES)
            if not independent:
                result = summarize(session, groups["fit"] + groups["verify"], export=True)
        else:
            cache = (output if independent else store) / "cache"
            result = census(scratch, output, cache, manifest, groups, start)
            scratch.rename(session)
        if independent:
            print("Independent panel prepared. No public case or scores exported.")
        else:
            print("Task                     Questions   Losses   Gains      Change")
            for task, r in sorted(result["tasks"].items()):
                print(f"{task:26} {r['questions']:7} {r['losses']:8} {r['gains']:7} {r['delta']:+11.1%}")
            print("Exploratory cases root", stage(session))
        print(f"Completed in {time.monotonic() - start:.1f}s")
        return session


class BudgetExpired(BaseException):
    pass


def _expire(signum, frame):
    raise BudgetExpired("Screen time budget expired")


@contextmanager
def _budget(seconds):
    if seconds is None:
        yield
        return
    if seconds < 1:
        raise ValueError("Expected a positive time budget")
    previous = signal.signal(signal.SIGALRM, _expire)
    try:
        signal.alarm(seconds)
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def main():
    parser = argparse.ArgumentParser(prog="python -m quiblet screen", description=__doc__)
    parser.add_argument(
        "catalog", type=Path, help="Trusted local catalog with profile.json and grading packs"
    )
    parser.add_argument("store", type=Path, help="Host directory for cases and cache")
    parser.add_argument("--seconds", type=int, help="Request cancellation after this many seconds")
    for role in ROLES:
        parser.add_argument("--" + role, type=Path, help="Local checkpoint overriding the catalog default")
    args = parser.parse_args()
    if args.seconds is not None and args.seconds < 1:
        parser.error("--seconds must be positive")
    try:
        run(args.catalog, args.store, {r: getattr(args, r) for r in ROLES}, seconds=args.seconds)
    except BudgetExpired:
        parser.exit(124, "Time budget exhausted. Rerun with the same store to reuse finished cohorts.\n")


if __name__ == "__main__":
    main()
