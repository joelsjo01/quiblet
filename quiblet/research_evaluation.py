"""Freeze a research session's own choice and reuse it before independent CHECK.

Generated Python runs only through research_investigator.run_strategy's sandbox.
Checker subprocesses receive safetensors data, never submitted Python. These
already exposed development cases do not establish protected transfer.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time
import zipfile

from . import research_investigator as flow
from .cases import digest, read_json, write_json


CASE_NAMES = ("hatecheck", "m3-m4", "healthy")
ROOT = Path(__file__).resolve().parents[1]


def _usage():
    own = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return {"host_cpu_user_seconds": own.ru_utime, "host_cpu_system_seconds": own.ru_stime,
            "child_cpu_user_seconds": children.ru_utime, "child_cpu_system_seconds": children.ru_stime,
            "host_peak_rss_bytes_lifetime": own.ru_maxrss * (1 if sys.platform == "darwin" else 1024)}


def _cost_since(before, started):
    after = _usage()
    return {**{k: after[k] - before[k] for k in before if k != "host_peak_rss_bytes_lifetime"},
            "host_peak_rss_bytes_lifetime": after["host_peak_rss_bytes_lifetime"],
            "wall_seconds": time.monotonic() - started}


def _session(directory):
    directory = Path(directory).resolve()
    record = read_json(directory / "session.json")
    expected = {str(p.relative_to(ROOT)): digest(p) for p in sorted((ROOT / "quiblet").glob("*.py"))}
    if record["sources"] != expected:
        raise ValueError("Frozen session sources differ from current source")
    archive = directory / "source.zip"
    if digest(archive) != record["source_archive_sha256"]:
        raise ValueError("Session source archive changed")
    with zipfile.ZipFile(archive) as source:
        if len(source.namelist()) != len(set(source.namelist())) or set(source.namelist()) != set(expected) | {"config.json"}:
            raise ValueError("Unexpected source archive contents")
        for name, checksum in {**expected, "config.json": record["config_sha256"]}.items():
            if hashlib.sha256(source.read(name)).hexdigest() != checksum:
                raise ValueError("Frozen source/configuration differs: " + name)
        config = json.loads(source.read("config.json"))
    if record.get("action_protocol", "text") != config.get("action_protocol", "text"):
        raise ValueError("Session action protocol differs from frozen configuration")
    if config.get("action_protocol", "text") == "qwen3_coder":
        checksum = hashlib.sha256(json.dumps(flow.native_tools(), sort_keys=True, ensure_ascii=False,
            separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        if record.get("tools_sha256") != checksum:
            raise ValueError("Session native tool schemas differ")
    if digest(directory / "messages.json") != record["messages_sha256"]:
        raise ValueError("Session messages changed")
    case = Path(record["case_directory"])
    if flow.tree_identity(case / "bundle") != record["bundle_files"] or digest(case / "private.json") != record["private_sha256"]:
        raise ValueError("Primary session case changed")
    if record.get("continuation") is not None:
        flow.verify_continuation(record, directory)
        _inherited_costs(record)
    if record.get("phase") == "finished" and record.get("termination") == "model_finish":
        selection = record["selection"]
        if flow.select_test(record["tests"], selection["test"]) != selection:
            raise ValueError("Selection differs from exact tested strategy")
        test_path = directory / f"test-{selection['test']:03d}" / "test.json"
        if read_json(test_path) != record["tests"][selection["test"]]:
            raise ValueError("Selected test receipt changed")
        messages = read_json(directory / "messages.json")
        assistants = [(i, m) for i, m in enumerate(messages) if m["role"] == "assistant"]
        if not assistants or flow.finish_action(assistants[-1][1], record.get("action_protocol", "text")) != {"action": "finish", "test": selection["test"]}:
            raise ValueError("No matching model FINISH in frozen conversation")
        if record.get("continuation"):
            receipt = record["continuation"]
            first_new_message = (receipt["history_input_messages"] if receipt.get("version") == 2
                                 else receipt["history_prefix_messages"] + 1)
            if assistants[-1][0] < first_new_message:
                raise ValueError("FINISH must originate in the new source epoch")
    return record


def _inherited_costs(record):
    """Recompute inherited work from the immutable parent, never a fresh budget.

    Source/history/tree validation is performed by verify_continuation first.
    Each ledger contains only its own epoch. Never add a parent's cumulative
    receipt to that parent's own ledger, which would count older work twice.
    """
    def visit(child, seen):
        continuation = child.get("continuation")
        if continuation is None:
            return None, []
        directory = Path(continuation["parent_directory"]).resolve()
        if directory in seen:
            raise ValueError("Cyclic continuation ancestry")
        parent = read_json(directory / "session.json")
        if (parent.get("phase") != "stopped" or parent.get("termination") != "host_stop"
                or parent.get("tests") or parent.get("selection") is not None):
            raise ValueError("Continuation ancestor must be stopped and unsubmitted")
        _, earlier = visit(parent, seen | {directory})
        epochs = earlier + [(directory, parent)]
        version = continuation.get("version", 1)
        if version not in (1, 2) or (version == 1 and earlier):
            raise ValueError("Unsupported continuation receipt version or legacy chain")
        sources = [{"directory": str(path), "session_sha256": digest(path / "session.json"),
                    "counts": {key: len(row.get(key, [])) for key in ("generations", "commands", "research", "tests")}}
                   for path, row in epochs]
        if version == 2:
            if continuation["source_epochs"] != sources:
                raise ValueError("Inherited source epochs differ from preserved sessions")
            counts = {key: sum(source["counts"][key] for source in sources)
                      for key in ("generations", "commands", "research", "tests")}
            if continuation["parent_counts"] != counts:
                raise ValueError("Inherited indices differ from preserved epoch ledgers")
        cpu = ([{"directory": str(path), "session_sha256": digest(path / "session.json"),
                 "cpu": row.get("cpu")} for path, row in epochs]
               if version == 2 else parent.get("cpu"))
        generations = [g for _, row in epochs for g in row.get("generations", [])]
        commands = [c for _, row in epochs for c in row.get("commands", [])]
        expected = {"wall_seconds": sum(row["wall_seconds"] for _, row in epochs), "cpu": cpu,
                    "recorded_generation_tokens": sum(r.get("recorded_generation_tokens", 0) for r in generations),
                    "generation_wall_seconds_nested": sum(r.get("total_seconds", 0) for r in generations),
                    "development_worker_wall_seconds_nested": sum(r.get("wall_seconds", 0) for r in commands)}
        if continuation["inherited_costs"] != expected:
            raise ValueError("Inherited costs differ from the preserved parent sessions")
        return expected, epochs

    return visit(record, set())


def _case_identity(directory):
    from .research_case import _load_private
    directory = Path(directory).resolve()
    private, info = _load_private(directory / "private.json")
    if Path(private["bundle"]).resolve() != directory / "bundle":
        raise ValueError("Private provenance points to another bundle")
    return {"directory": str(directory), "private_sha256": digest(directory / "private.json"),
            "bundle_files": flow.tree_identity(directory / "bundle"), "case_id": info["case_id"],
            "healthy": info["healthy"], "case_group": info["case_group"],
            "model_sha256": {role: info["models"][role]["sha256"] for role in ("reference", "updated")},
            "preparation_seconds": private.get("preparation_seconds"),
            "shared_acquisition": info.get("shared_acquisition")}


def _case_contract(cases):
    if len({r["directory"] for r in cases.values()}) != len(CASE_NAMES):
        raise ValueError("Each declared case needs its own prepared directory")
    if any(cases[name]["healthy"] is not (name == "healthy") for name in CASE_NAMES):
        raise ValueError("Declared update/control roles differ from prepared cases")
    primary, update, healthy = (cases[name]["model_sha256"] for name in CASE_NAMES)
    if (primary["reference"] == primary["updated"] or update["reference"] != primary["updated"]
            or update["updated"] == update["reference"]
            or healthy["reference"] != primary["updated"] or healthy["updated"] != primary["updated"]):
        raise ValueError("Expected consecutive updates and the identical-checkpoint control")


def _copy_patch(bundle, original, destination, checksum):
    from .research_case import validate_patch
    original = Path(original)
    if original.is_symlink() or digest(original) != checksum:
        raise ValueError("Selected patch changed")
    identity = validate_patch(bundle, original)
    shutil.copyfile(original, destination)
    if digest(original) != checksum or digest(destination) != checksum:
        raise ValueError("Patch changed during freeze")
    if validate_patch(bundle, destination) != identity:
        raise ValueError("Copied patch differs")
    return {"patch": str(destination.resolve()), "patch_sha256": checksum, "validation": identity}


def freeze(session, cases, output):
    """Execute reuse and freeze all three outcomes, without loading CHECK rows.

    A stopped session is a recorded uncompleted investigation. A failed reuse is
    never replaced with an empty patch or another successful strategy.
    """
    started = time.monotonic()
    usage_before = _usage()
    output, session = Path(output).resolve(), Path(session).resolve()
    if set(cases) != set(CASE_NAMES):
        raise ValueError("Declare exactly hatecheck, m3-m4 and healthy before reuse")
    record = _session(session)
    identities = {name: _case_identity(cases[name]) for name in CASE_NAMES}
    _case_contract(identities)
    if identities["hatecheck"]["directory"] != str(Path(record["case_directory"]).resolve()):
        raise ValueError("Primary case must be the original hatecheck session")
    output.mkdir(parents=True, exist_ok=False)
    result = {"version": 1, "phase": "selecting", "session": str(session),
              "session_sha256": digest(session / "session.json"), "cases": identities,
              "selections": {}, "interpretation": "Development-only program reuse; no RL or protected transfer claim."}
    if record.get("continuation") is not None:
        result["continuation"] = record["continuation"]
        _, ancestors = _inherited_costs(record)
        result["interpretation"] += f" Continued investigation across {len(ancestors) + 1} source epochs; ancestor work and failures remain charged, not an independent fresh attempt."
    write_json(output / "freeze-attempt.json", result)
    try:
        finished = record.get("phase") == "finished" and record.get("termination") == "model_finish"
        if not finished:
            result["selections"] = {name: {"status": "not_submitted", "reason": record.get("termination", record.get("phase"))}
                                    for name in CASE_NAMES}
            result["session_completed"] = False
        else:
            selected = record["selection"]
            files = flow.snapshot(selected["snapshot"], output / "snapshot")
            if files != selected["files"]:
                raise ValueError("Selected snapshot changed")
            result.update(session_completed=True, snapshot=str(output / "snapshot"),
                          files=files, strategy=selected["strategy"], selected_test=selected["test"])
            for name in CASE_NAMES:
                row = {"status": "failed", "role": "primary" if name == "hatecheck" else "reuse"}
                result["selections"][name] = row
                directory = output / name
                directory.mkdir()
                try:
                    if name == "hatecheck":
                        run = selected
                    else:
                        run = flow.run_strategy(output / "snapshot", selected["strategy"],
                                                Path(identities[name]["directory"]) / "bundle", directory / "reuse",
                                                interpreter=record.get("execution_interpreter", str(ROOT / ".venv/bin/python")))
                        row["execution"] = run.get("execution")
                        write_json(directory / "reuse.json", run)
                    if not run.get("patch"):
                        raise ValueError(run.get("error", "Strategy produced no valid submission"))
                    row.update(_copy_patch(Path(identities[name]["directory"]) / "bundle", run["patch"],
                                           directory / "patch.safetensors", run["patch_sha256"]))
                    row["status"] = "selected"
                except Exception as error:
                    row["error"] = type(error).__name__ + ": " + str(error)
                write_json(output / "freeze-attempt.json", result)
                if flow.tree_identity(output / "snapshot") != files:
                    raise ValueError("Frozen reusable code changed during execution")
        if _session(session) != record or digest(session / "session.json") != result["session_sha256"]:
            raise ValueError("Session changed during selection")
        if {name: _case_identity(cases[name]) for name in CASE_NAMES} != identities:
            raise ValueError("Research case changed during selection")
        result.update(phase="frozen", **_cost_since(usage_before, started))
        write_json(output / "freeze.json", result)
        write_json(output / "freeze.receipt.json", {"freeze_sha256": digest(output / "freeze.json")})
        return result
    except BaseException as error:
        result.update(phase="failed", error=type(error).__name__ + ": " + str(error), **_cost_since(usage_before, started))
        write_json(output / "freeze-failure.json", result)
        raise


def verify_freeze(output):
    output = Path(output).resolve()
    frozen = read_json(output / "freeze.json")
    if digest(output / "freeze.json") != read_json(output / "freeze.receipt.json")["freeze_sha256"]:
        raise ValueError("Freeze manifest changed")
    if frozen.get("phase") != "frozen" or set(frozen["cases"]) != set(CASE_NAMES) or set(frozen["selections"]) != set(CASE_NAMES):
        raise ValueError("All case selections must be frozen before any CHECK")
    _case_contract(frozen["cases"])
    if digest(Path(frozen["session"]) / "session.json") != frozen["session_sha256"]:
        raise ValueError("Original session changed")
    session = _session(frozen["session"])
    if frozen.get("continuation") != session.get("continuation"):
        raise ValueError("Frozen continuation ancestry differs")
    for name in CASE_NAMES:
        if _case_identity(frozen["cases"][name]["directory"]) != frozen["cases"][name]:
            raise ValueError("Frozen case changed")
        row = frozen["selections"][name]
        if row["status"] not in ("selected", "failed", "not_submitted"):
            raise ValueError("Incomplete selection")
        if row["status"] == "selected":
            from .research_case import validate_patch
            patch = flow.relative_file(output, str(Path(row["patch"]).relative_to(output)))
            if digest(patch) != row["patch_sha256"] or validate_patch(Path(frozen["cases"][name]["directory"]) / "bundle", patch) != row["validation"]:
                raise ValueError("Frozen patch changed")
    if frozen["session_completed"]:
        if flow.tree_identity(frozen["snapshot"]) != frozen["files"]:
            raise ValueError("Frozen strategy snapshot changed")
        flow.relative_file(frozen["snapshot"], frozen["strategy"])
    elif any(row["status"] != "not_submitted" for row in frozen["selections"].values()):
        raise ValueError("Uncompleted session cannot submit a patch")
    return frozen


def _worker(output, name, stage):
    """Trusted entry point: never import or execute submitted strategy files."""
    from .research_case import check_patch
    started = time.monotonic()
    output = Path(output).resolve()
    try:
        frozen = verify_freeze(output)
        row = frozen["selections"][name]
        if row["status"] != "selected":
            raise ValueError("No valid frozen patch")
        return check_patch(Path(frozen["cases"][name]["directory"]) / "private.json", row["patch"],
                           output / name / f"{stage}.json",
                           replay_report=output / name / "check.json" if stage == "replay" else None)
    finally:
        usage = resource.getrusage(resource.RUSAGE_SELF)
        write_json(output / name / f"{stage}-worker-cost.json", {
            "wall_seconds": time.monotonic() - started, "cpu_user_seconds": usage.ru_utime,
            "cpu_system_seconds": usage.ru_stime,
            "peak_rss_bytes": usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024),
            "scope": "Trusted checker process lifetime CPU/RSS; wall begins at worker entry."})


def _run_checker(output, name, stage):
    output = Path(output).resolve()
    directory = output / name
    started = time.monotonic()
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    command = [sys.executable, "-m", "quiblet.research_evaluation", "_worker", "--output", str(output),
               "--case", name, "--stage", stage]
    result = {"status": "failed", "command": command}
    with (directory / f"{stage}.stdout.txt").open("xb") as stdout, (directory / f"{stage}.stderr.txt").open("xb") as stderr:
        try:
            process = subprocess.run(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                     env=dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"), check=False)
            result["returncode"] = process.returncode
            report = directory / f"{stage}.json"
            if process.returncode == 0 and report.is_file():
                value = read_json(report)
                if value.get("phase") != "complete" or (stage == "replay" and value.get("replay_exact") is not True):
                    raise ValueError("Checker did not complete exact requested stage")
                result.update(status="complete", report=str(report), report_sha256=digest(report))
            else:
                result["error"] = "Checker process failed; raw output and failure receipt retained"
        except BaseException as error:
            result["error"] = type(error).__name__ + ": " + str(error)
            if isinstance(error, (KeyboardInterrupt, SystemExit)):
                raise
        finally:
            after = resource.getrusage(resource.RUSAGE_CHILDREN)
            result.update(wall_seconds=time.monotonic() - started,
                          cpu_user_seconds=after.ru_utime - before.ru_utime,
                          cpu_system_seconds=after.ru_stime - before.ru_stime)
            cost = directory / f"{stage}-worker-cost.json"
            if cost.exists():
                result["worker_cost"] = read_json(cost)
            write_json(directory / f"{stage}-process.json", result)
    return result


def run_checks(output, *, replay=False):
    started, usage_before = time.monotonic(), _usage()
    output = Path(output).resolve()
    stage = "replay" if replay else "check"
    frozen = verify_freeze(output)
    manifest = output / f"{stage}-attempts.json"
    if manifest.exists():
        raise FileExistsError("Preserve previous check/replay attempts, including failures")
    prior = read_json(output / "check-attempts.json") if replay else None
    rows = {}
    write_json(manifest, {"phase": "running", "attempts": rows})
    try:
        for name in CASE_NAMES:
            verify_freeze(output)
            if frozen["selections"][name]["status"] != "selected":
                rows[name] = {"status": "not_checked", "reason": frozen["selections"][name]["status"]}
            elif replay and prior["attempts"][name]["status"] != "complete":
                rows[name] = {"status": "not_replayed", "reason": "Original CHECK failed"}
            else:
                rows[name] = _run_checker(output, name, stage)
            write_json(manifest, {"phase": "running", "attempts": rows})
        verify_freeze(output)
        result = {"phase": "complete", "attempts": rows, **_cost_since(usage_before, started)}
        write_json(manifest, result)
        return result
    except BaseException as error:
        write_json(manifest, {"phase": "failed", "attempts": rows,
                             "error": type(error).__name__ + ": " + str(error),
                             **_cost_since(usage_before, started)})
        raise


def summarize(output):
    output = Path(output).resolve()
    frozen = verify_freeze(output)
    session = read_json(Path(frozen["session"]) / "session.json")
    checks, replays = read_json(output / "check-attempts.json"), read_json(output / "replay-attempts.json")
    if any(r.get("phase") != "complete" or set(r["attempts"]) != set(CASE_NAMES) for r in (checks, replays)):
        raise ValueError("Check/replay stages did not cover every frozen outcome")
    commands = session.get("commands", []) + [t["execution"] for t in session.get("tests", []) if t.get("execution")]
    generations = session.get("generations", [])
    inherited, ancestors = _inherited_costs(session)
    old_generations = [g for _, ancestor in ancestors for g in ancestor.get("generations", [])]
    old_commands = [c for _, ancestor in ancestors for c in ancestor.get("commands", [])]
    reuse = [r["execution"] for r in frozen["selections"].values() if r.get("execution")]
    workers = [r for report in (checks, replays) for r in report["attempts"].values() if "wall_seconds" in r]
    costs = {"session_wall_seconds_inclusive": session.get("wall_seconds", 0) + (inherited["wall_seconds"] if inherited else 0),
             "generation_wall_seconds_nested": sum(r.get("total_seconds", 0) for r in old_generations + generations),
             "development_worker_wall_seconds_nested": sum(r.get("wall_seconds", 0) for r in old_commands + commands),
             "development_evaluation_wall_seconds_nested": sum(t.get("development", {}).get("wall_seconds", 0) for t in session.get("tests", [])),
             "freeze_and_reuse_wall_seconds_inclusive": frozen["wall_seconds"],
             "reuse_worker_wall_seconds_nested": sum(r.get("wall_seconds", 0) for r in reuse),
             "check_and_replay_wall_seconds": sum(r["wall_seconds"] for r in workers),
             "check_and_replay_stage_wall_seconds_inclusive": checks["wall_seconds"] + replays["wall_seconds"],
             "recorded_generation_tokens": sum(r.get("recorded_generation_tokens", 0) for r in old_generations + generations),
             "recorded_worker_cpu_seconds": sum(r.get("cpu_user_seconds", 0) + r.get("cpu_system_seconds", 0) for r in old_commands + commands + reuse + workers),
             "generation_peak_rss_bytes_observed": max([r.get("peak_process_rss_bytes", 0) for r in old_generations + generations], default=0),
             "execution_peak_rss_bytes_observed": max([r.get("peak_rss_bytes_observed", 0) for r in old_commands + commands + reuse], default=0),
             "checker_peak_rss_bytes": max([r.get("worker_cost", {}).get("peak_rss_bytes", 0) for r in workers], default=0),
             "completion_stage_cpu_seconds": sum(sum(r.get(k, 0) for k in ("host_cpu_user_seconds", "host_cpu_system_seconds", "child_cpu_user_seconds", "child_cpu_system_seconds")) for r in (frozen, checks, replays)),
             "accounting": "Nested times are not additional costs. CPU covers recorded execution/checker workers only; generation and unrecorded host CPU are unavailable, not zero. RSS maxima are not additive. No submitted forward counters are trusted. Preparation/acquisition remain separate case receipts."}
    if inherited is not None:
        costs.update(current_epoch_wall_seconds_inclusive=session["wall_seconds"], inherited_session_costs=inherited,
                     current_epoch_cpu=session.get("cpu"), source_epochs=len(ancestors) + 1)
        costs["accounting"] = "Every ancestor session and the new epoch are each counted once. Full-session CPU dictionaries are retained separately and overlap recorded worker CPU; do not add nested components again. Per-generation CPU is not separately attributed. RSS maxima are not additive. Parent failures and recorded generation tokens remain included. Preparation/acquisition and the offline engineering gaps between epochs remain separate; no submitted forward counters are trusted."
    costs["recorded_pipeline_wall_seconds"] = costs["session_wall_seconds_inclusive"] + costs["freeze_and_reuse_wall_seconds_inclusive"] + costs["check_and_replay_stage_wall_seconds_inclusive"]
    outcomes = {}
    for name in CASE_NAMES:
        checked, replayed = checks["attempts"][name], replays["attempts"][name]
        row = {"selection_status": frozen["selections"][name]["status"], "check_status": checked["status"], "replay_status": replayed["status"]}
        for stage, attempt in (("check", checked), ("replay", replayed)):
            if attempt["status"] != "complete":
                continue
            report = Path(attempt["report"])
            value = read_json(report)
            if (digest(report) != attempt["report_sha256"] or value.get("phase") != "complete"
                    or value.get("stage") != stage
                    or value.get("private_sha256") != frozen["cases"][name]["private_sha256"]
                    or value.get("patch") != frozen["selections"][name]["validation"]
                    or digest(report.with_suffix(".npz")) != value.get("raw_sha256")):
                raise ValueError("Checked report, raw arrays or submission identity changed")
            if stage == "check":
                row["score"] = value["score"]
            elif (value.get("replay_exact") is not True or checked["status"] != "complete"
                  or value.get("original_check_sha256") != checked["report_sha256"]):
                raise ValueError("Replay does not match original CHECK")
        outcomes[name] = row
    result = {"phase": "complete" if frozen["session_completed"] else "uncompleted",
              "freeze_sha256": digest(output / "freeze.json"), "case_denominator": len(CASE_NAMES),
              "outcomes": outcomes, "costs": costs,
              "case_preparation_and_shared_acquisition": frozen["cases"],
              "interpretation": frozen["interpretation"]}
    write_json(output / "summary.json", result)
    return result


def complete(session, cases, output):
    started, usage_before = time.monotonic(), _usage()
    freeze(session, cases, output)
    run_checks(output)
    run_checks(output, replay=True)
    result = summarize(output)
    result["completion_driver_cost"] = _cost_since(usage_before, started)
    result["costs"]["recorded_pipeline_wall_seconds"] = result["costs"]["session_wall_seconds_inclusive"] + result["completion_driver_cost"]["wall_seconds"]
    write_json(Path(output) / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("freeze", "complete"):
        p = sub.add_parser(name)
        p.add_argument("--session", required=True)
        p.add_argument("--cases", required=True, help="JSON object: case name to prepared case directory")
        p.add_argument("--output", required=True)
    for name in ("run-check", "replay", "summarize"):
        p = sub.add_parser(name)
        p.add_argument("--output", required=True)
    p = sub.add_parser("_worker")
    p.add_argument("--output", required=True)
    p.add_argument("--case", choices=CASE_NAMES, required=True)
    p.add_argument("--stage", choices=("check", "replay"), required=True)
    args = parser.parse_args()
    if args.command in ("freeze", "complete"):
        result = globals()[args.command](args.session, read_json(args.cases), args.output)
    elif args.command == "_worker":
        result = _worker(args.output, args.case, args.stage)
    elif args.command == "summarize":
        result = summarize(args.output)
    else:
        result = run_checks(args.output, replay=args.command == "replay")
    print(json.dumps({"phase": result.get("phase"), "output": args.output}))


if __name__ == "__main__":
    main()
