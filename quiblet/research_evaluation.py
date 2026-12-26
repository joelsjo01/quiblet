"""Freeze a research session's own choice and reuse it before independent CHECK.

Generated Python runs only through research_investigator.run_strategy's sandbox.
A separate process evaluates frozen safetensors data on held-back questions.
"""

import argparse
import json
import os
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import research_investigator as flow
from .cases import digest, publish_json, read_json, verified_json, write_json
from .causal_case import CASE_NAMES, SINGLE_CASE, check_patch, load_private
from .causal_evaluation import require_qualification
from .research_case import validate_patch
from .supervision import ControlledInterrupt, kill_process_group


def ordered_cases(cases):
    if set(cases) == {SINGLE_CASE}:
        return (SINGLE_CASE,)
    if set(cases) != set(CASE_NAMES):
        raise ValueError("Declare both the update and healthy cases")
    return CASE_NAMES


ROOT = Path(__file__).resolve().parents[1]


def _check_control(control):
    if control is not None:
        event = control.poll()
        if event is not None:
            raise ControlledInterrupt(event)


def _usage():
    own = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return {
        "host_cpu_user_seconds": own.ru_utime,
        "host_cpu_system_seconds": own.ru_stime,
        "child_cpu_user_seconds": children.ru_utime,
        "child_cpu_system_seconds": children.ru_stime,
        "host_peak_rss_bytes_lifetime": own.ru_maxrss * (1 if sys.platform == "darwin" else 1024),
    }


def _cost_since(before, started):
    after = _usage()
    return {
        **{k: after[k] - before[k] for k in before if k != "host_peak_rss_bytes_lifetime"},
        "host_peak_rss_bytes_lifetime": after["host_peak_rss_bytes_lifetime"],
        "wall_seconds": time.monotonic() - started,
    }


def _session(directory, *, control=None):
    from .team_audit import verify_session

    return verify_session(directory, control=control)


def _case_identity(directory):
    directory = Path(directory).resolve()
    path = directory / "private.json"
    private, info = load_private(path)
    if Path(private["bundle"]).resolve() != directory / "bundle":
        raise ValueError("Private provenance points to another bundle")
    return {
        "directory": str(directory),
        "private_sha256": digest(path),
        "bundle_files": {**info["files"], "case.json": private["bundle_sha256"]},
        "case_id": private["case_id"],
        "healthy": private["healthy"],
        "case_group": private["case_group"],
        "standalone_healthy": private.get("standalone_healthy", False),
        "model_sha256": private["models"],
        "preparation_seconds": private["preparation_seconds"],
        "shared_acquisition": private["sources"],
        "starting_evidence": "public_fit_comparison" if "fit_summary" in info else "unmeasured",
        "qualification_sha256": require_qualification(path, private),
    }


def _case_contract(cases):
    names = ordered_cases(cases)
    if names == (SINGLE_CASE,):
        case = cases[SINGLE_CASE]
        if (
            case["standalone_healthy"] is not True
            or case["healthy"] is not True
            or case["model_sha256"]["reference"] == case["model_sha256"]["updated"]
        ):
            raise ValueError("Expected a qualified standalone healthy update")
        return
    update_case, control = (cases[name] for name in names)
    update, healthy = update_case["model_sha256"], control["model_sha256"]
    if (
        update_case["directory"] == control["directory"]
        or update_case["healthy"] is not False
        or control["healthy"] is not True
        or update_case["standalone_healthy"]
        or control["standalone_healthy"]
        or update["reference"] == update["updated"]
        or healthy["reference"] != update["updated"]
        or update_case["starting_evidence"] != control["starting_evidence"]
        or update_case["case_group"] != control["case_group"]
        or update_case["shared_acquisition"]["examples_sha256"]
        != control["shared_acquisition"]["examples_sha256"]
    ):
        raise ValueError("Expected a distinct update and its declared healthy control")


def _copy_patch(bundle, original, destination, checksum):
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


def freeze(session, cases, output, *, control=None):
    """Execute reuse and freeze both outcomes, without loading CHECK rows.

    A stopped session is a recorded uncompleted investigation. A failed reuse is
    never replaced with an empty patch or another successful strategy.
    """
    started = time.monotonic()
    usage_before = _usage()
    output, session = Path(output).resolve(), Path(session).resolve()
    names = ordered_cases(cases)
    primary = names[0]
    record = _session(session, control=control)
    identities = {name: _case_identity(cases[name]) for name in names}
    _case_contract(identities)
    if identities[primary]["directory"] != str(Path(record["case_directory"]).resolve()):
        raise ValueError("Primary case must be the original session case")
    output.mkdir(parents=True, exist_ok=False)
    result = {
        "version": 1,
        "phase": "selecting",
        "session": str(session),
        "session_sha256": digest(session / "session.json"),
        "cases": identities,
        "selections": {},
        "interpretation": "Development-only program reuse; no RL or protected transfer claim.",
    }
    if control is not None:
        result["control"] = control.describe()
    write_json(output / "freeze-attempt.json", result)
    try:
        _check_control(control)
        finished = record.get("phase") == "finished" and record.get("termination") == "model_finish"
        if not finished:
            result["selections"] = {
                name: {"status": "not_submitted", "reason": record.get("termination", record.get("phase"))}
                for name in names
            }
            result["session_completed"] = False
        else:
            selected = record["selection"]
            files = flow.snapshot(selected["snapshot"], output / "snapshot")
            if files != selected["files"]:
                raise ValueError("Selected snapshot changed")
            result.update(
                session_completed=True,
                snapshot=str(output / "snapshot"),
                files=files,
                strategy=selected["strategy"],
                selected_test=selected["test"],
            )
            for name in names:
                _check_control(control)
                row = {"status": "failed", "role": "primary" if name == primary else "reuse"}
                result["selections"][name] = row
                directory = output / name
                directory.mkdir()
                try:
                    if name == primary:
                        run = selected
                    else:
                        run = flow.run_strategy(
                            output / "snapshot",
                            selected["strategy"],
                            Path(identities[name]["directory"]) / "bundle",
                            directory / "reuse",
                            interpreter=record.get("execution_interpreter", str(ROOT / ".venv/bin/python")),
                            **({"control": control} if control is not None else {}),
                        )
                        row["execution"] = run.get("execution")
                        write_json(directory / "reuse.json", run)
                        if run.get("execution", {}).get("supervision"):
                            raise ControlledInterrupt(run["execution"]["supervision"])
                    _check_control(control)
                    if not run.get("patch"):
                        raise ValueError(run.get("error", "Strategy produced no valid submission"))
                    row.update(
                        _copy_patch(
                            Path(identities[name]["directory"]) / "bundle",
                            run["patch"],
                            directory / "patch.safetensors",
                            run["patch_sha256"],
                        )
                    )
                    row["status"] = "selected"
                except ControlledInterrupt as error:
                    row.update(error=str(error), supervision=error.evidence)
                    raise
                except Exception as error:
                    row["error"] = type(error).__name__ + ": " + str(error)
                write_json(output / "freeze-attempt.json", result)
                if flow.tree_identity(output / "snapshot") != files:
                    raise ValueError("Frozen reusable code changed during execution")
        if (
            _session(session, control=control) != record
            or digest(session / "session.json") != result["session_sha256"]
        ):
            raise ValueError("Session changed during selection")
        if {name: _case_identity(cases[name]) for name in names} != identities:
            raise ValueError("Research case changed during selection")
        _check_control(control)
        result.update(phase="frozen", **_cost_since(usage_before, started))
        write_json(output / "freeze.json", result)
        write_json(output / "freeze.receipt.json", {"freeze_sha256": digest(output / "freeze.json")})
        return result
    except BaseException as error:
        result.update(
            phase="failed",
            error=type(error).__name__ + ": " + str(error),
            **_cost_since(usage_before, started),
        )
        if isinstance(error, ControlledInterrupt):
            result["supervision"] = error.evidence
        write_json(output / "freeze-failure.json", result)
        raise


def verify_freeze(output, *, control=None):
    output = Path(output).resolve()
    frozen = read_json(output / "freeze.json")
    if digest(output / "freeze.json") != read_json(output / "freeze.receipt.json")["freeze_sha256"]:
        raise ValueError("Freeze manifest changed")
    names = ordered_cases(frozen["cases"])
    if frozen.get("phase") != "frozen" or set(frozen["selections"]) != set(names):
        raise ValueError("All case selections must be frozen before any CHECK")
    _case_contract(frozen["cases"])
    if digest(Path(frozen["session"]) / "session.json") != frozen["session_sha256"]:
        raise ValueError("Original session changed")
    _session(frozen["session"], control=control)
    for name in names:
        if _case_identity(frozen["cases"][name]["directory"]) != frozen["cases"][name]:
            raise ValueError("Frozen case changed")
        row = frozen["selections"][name]
        if row["status"] not in ("selected", "failed", "not_submitted"):
            raise ValueError("Incomplete selection")
        if row["status"] == "selected":
            patch = flow.relative_file(output, str(Path(row["patch"]).relative_to(output)))
            if (
                digest(patch) != row["patch_sha256"]
                or validate_patch(Path(frozen["cases"][name]["directory"]) / "bundle", patch)
                != row["validation"]
            ):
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
    started = time.monotonic()
    output = Path(output).resolve()
    try:
        frozen = verify_freeze(output)
        row = frozen["selections"][name]
        if row["status"] != "selected":
            raise ValueError("No valid frozen patch")
        private = Path(frozen["cases"][name]["directory"]) / "private.json"
        return check_patch(
            private,
            row["patch"],
            output / name / f"{stage}.json",
            replay_report=output / name / "check.json" if stage == "replay" else None,
        )
    finally:
        usage = resource.getrusage(resource.RUSAGE_SELF)
        write_json(
            output / name / f"{stage}-worker-cost.json",
            {
                "wall_seconds": time.monotonic() - started,
                "cpu_user_seconds": usage.ru_utime,
                "cpu_system_seconds": usage.ru_stime,
                "peak_rss_bytes": usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024),
                "scope": "Trusted checker process lifetime CPU/RSS; wall begins at worker entry.",
            },
        )


def _run_checker(output, name, stage, *, control=None):
    output = Path(output).resolve()
    directory = output / name
    started = time.monotonic()
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    command = [
        sys.executable,
        "-m",
        "quiblet.research_evaluation",
        "_worker",
        "--output",
        str(output),
        "--case",
        name,
        "--stage",
        stage,
    ]
    result = {"status": "failed", "command": command}
    if control is not None:
        result["control"] = control.describe()
    process = None
    with (
        (directory / f"{stage}.stdout.txt").open("xb") as stdout,
        (directory / f"{stage}.stderr.txt").open("xb") as stderr,
    ):
        try:
            _check_control(control)
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=stdout,
                stderr=stderr,
                env=dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"),
                start_new_session=True,
            )
            while process.poll() is None:
                _check_control(control)
                try:
                    process.wait(timeout=0.05 if control is not None else None)
                except subprocess.TimeoutExpired:
                    continue
            _check_control(control)
            result["returncode"] = process.returncode
            report = directory / f"{stage}.json"
            if process.returncode == 0 and report.is_file():
                value = read_json(report)
                if value.get("phase") != "complete" or (
                    stage == "replay" and value.get("replay_exact") is not True
                ):
                    raise ValueError("Checker did not complete exact requested stage")
                result.update(status="complete", report=str(report), report_sha256=digest(report))
            else:
                result["error"] = "Checker process failed; raw output and failure receipt retained"
        except ControlledInterrupt as error:
            result.update(status="interrupted", error=str(error), supervision=error.evidence)
        except BaseException as error:
            result["error"] = type(error).__name__ + ": " + str(error)
            if isinstance(error, (KeyboardInterrupt, SystemExit)):
                raise
        finally:
            if process is not None:
                # Kill the whole private group, including any lingering children,
                # then reap the direct child before returning or propagating errors.
                kill_process_group(process)
                result["returncode"] = process.wait()
            after = resource.getrusage(resource.RUSAGE_CHILDREN)
            result.update(
                wall_seconds=time.monotonic() - started,
                cpu_user_seconds=after.ru_utime - before.ru_utime,
                cpu_system_seconds=after.ru_stime - before.ru_stime,
            )
            cost = directory / f"{stage}-worker-cost.json"
            if cost.exists():
                result["worker_cost"] = read_json(cost)
            write_json(directory / f"{stage}-process.json", result)
    return result


def _completed_stage(output, frozen, *, checks=None):
    """Authenticate completed checks before replay claims its single attempt."""
    stage = "check" if checks is None else "replay"
    report = read_json(output / f"{stage}-attempts.json")
    attempts = report.get("attempts")
    if (
        report.get("phase") != "complete"
        or not isinstance(attempts, dict)
        or attempts.keys() != frozen["cases"].keys()
    ):
        raise ValueError(f"Expected a completed {stage} stage covering every frozen outcome")
    scores = {}
    for name, attempt in attempts.items():
        selection = frozen["selections"][name]
        valid = ("complete", "failed")
        if selection["status"] != "selected":
            valid = ("not_checked",)
        elif checks and checks["attempts"][name]["status"] != "complete":
            valid = ("not_replayed",)
        if not isinstance(attempt, dict) or attempt.get("status") not in valid:
            raise ValueError(f"Expected a completed {stage} attempt for {name}")
        if attempt["status"] != "complete":
            continue
        path = output / name / f"{stage}.json"
        if attempt.get("report") != str(path):
            raise ValueError(f"Unexpected {stage} report for {name}")
        value = verified_json(path, attempt.get("report_sha256"))
        if (
            value.get("phase") != "complete"
            or value.get("stage") != stage
            or value.get("private_sha256") != frozen["cases"][name]["private_sha256"]
            or value.get("patch") != selection["validation"]
            or digest(path.with_suffix(".npz")) != value.get("raw_sha256")
        ):
            raise ValueError("Checked report, raw arrays or submission identity changed")
        if checks is None:
            scores[name] = value["score"]
        elif (
            value.get("replay_exact") is not True
            or value.get("original_check_sha256") != checks["attempts"][name]["report_sha256"]
        ):
            raise ValueError("Replay does not match original CHECK")
    return report, scores


def run_checks(output, *, replay=False, control=None):
    started, usage_before = time.monotonic(), _usage()
    output = Path(output).resolve()
    stage = "replay" if replay else "check"
    frozen = verify_freeze(output, control=control)
    names = ordered_cases(frozen["cases"])
    if replay:
        prior, _ = _completed_stage(output, frozen)
    manifest = output / f"{stage}-attempts.json"
    rows = {}
    # Claim the stage exactly once, after preflight and outside the failure handler.
    publish_json(manifest, {"phase": "running", "attempts": rows})
    try:
        for name in names:
            _check_control(control)
            if frozen["selections"][name]["status"] != "selected":
                rows[name] = {"status": "not_checked", "reason": frozen["selections"][name]["status"]}
            elif replay and prior["attempts"][name]["status"] != "complete":
                rows[name] = {"status": "not_replayed", "reason": "Original CHECK failed"}
            else:
                verify_freeze(output, control=control)
                rows[name] = _run_checker(
                    output, name, stage, **({"control": control} if control is not None else {})
                )
            write_json(manifest, {"phase": "running", "attempts": rows})
            if rows[name].get("supervision"):
                raise ControlledInterrupt(rows[name]["supervision"])
        # With no submitted patches this stage writes only fixed status rows.
        # No external worker has consumed evidence since the entry audit.
        if any(row["status"] == "selected" for row in frozen["selections"].values()):
            verify_freeze(output, control=control)
        _check_control(control)
        result = {"phase": "complete", "attempts": rows, **_cost_since(usage_before, started)}
        write_json(manifest, result)
        return result
    except BaseException as error:
        failed = {
            "phase": "failed",
            "attempts": rows,
            "error": type(error).__name__ + ": " + str(error),
            **_cost_since(usage_before, started),
        }
        if isinstance(error, ControlledInterrupt):
            failed["supervision"] = error.evidence
        write_json(manifest, failed)
        raise


def summarize(output, *, control=None):
    output = Path(output).resolve()
    frozen = verify_freeze(output, control=control)
    session = read_json(Path(frozen["session"]) / "session.json")
    names = ordered_cases(frozen["cases"])
    checks, scores = _completed_stage(output, frozen)
    replays, _ = _completed_stage(output, frozen, checks=checks)
    commands = session.get("commands", []) + [
        t["execution"] for t in session.get("tests", []) if t.get("execution")
    ]
    generations = session.get("generations", [])
    reuse = [r["execution"] for r in frozen["selections"].values() if r.get("execution")]
    workers = [r for report in (checks, replays) for r in report["attempts"].values() if "wall_seconds" in r]
    costs = {
        "session_wall_seconds_inclusive": session.get("wall_seconds", 0),
        "generation_wall_seconds_nested": sum(r.get("total_seconds", 0) for r in generations),
        "development_worker_wall_seconds_nested": sum(r.get("wall_seconds", 0) for r in commands),
        "development_evaluation_wall_seconds_nested": sum(
            t.get("development", {}).get("wall_seconds", 0) for t in session.get("tests", [])
        ),
        "freeze_and_reuse_wall_seconds_inclusive": frozen["wall_seconds"],
        "reuse_worker_wall_seconds_nested": sum(r.get("wall_seconds", 0) for r in reuse),
        "check_and_replay_wall_seconds": sum(r["wall_seconds"] for r in workers),
        "check_and_replay_stage_wall_seconds_inclusive": checks["wall_seconds"] + replays["wall_seconds"],
        "recorded_generation_tokens": sum(r.get("recorded_generation_tokens", 0) for r in generations),
        "recorded_worker_cpu_seconds": sum(
            r.get("cpu_user_seconds", 0) + r.get("cpu_system_seconds", 0) for r in commands + reuse + workers
        ),
        "generation_peak_rss_bytes_observed": max(
            [r.get("peak_process_rss_bytes", 0) for r in generations], default=0
        ),
        "execution_peak_rss_bytes_observed": max(
            [r.get("peak_rss_bytes_observed", 0) for r in commands + reuse], default=0
        ),
        "checker_peak_rss_bytes": max(
            [r.get("worker_cost", {}).get("peak_rss_bytes", 0) for r in workers], default=0
        ),
        "completion_stage_cpu_seconds": sum(
            sum(
                r.get(k, 0)
                for k in (
                    "host_cpu_user_seconds",
                    "host_cpu_system_seconds",
                    "child_cpu_user_seconds",
                    "child_cpu_system_seconds",
                )
            )
            for r in (frozen, checks, replays)
        ),
        "accounting": "Nested times are not additional costs. CPU covers recorded execution/checker workers only; generation and unrecorded host CPU are unavailable, not zero. RSS maxima are not additive. No submitted forward counters are trusted. Preparation/acquisition remain separate case receipts.",
    }
    benchmark_turns = [
        row
        for row in session.get("turns", [])
        if row["actions"] and row["actions"][0]["action"] == "benchmark"
    ]
    if benchmark_turns:
        benchmark_dir = Path(frozen["session"]) / "benchmarks"
        processes = [
            read_json(path)
            for row in benchmark_turns
            if (path := benchmark_dir / str(row["turn"]) / "result.process.json").is_file()
        ]
        measured = [row["observations"][0] for row in benchmark_turns if "result" in row["observations"][0]]
        costs["public_patch_benchmarks"] = {
            "requests": len(benchmark_turns),
            "worker_processes": len(processes),
            "completed": len(measured),
            "worker_wall_seconds_nested": sum(p["wall_seconds"] for p in processes),
            "peak_rss_bytes_observed": max(
                (p.get("peak_rss_bytes_observed", 0) for p in processes), default=0
            ),
            "newly_generated_questions_in_completed_requests": sum(
                m["generated_questions"] for m in measured
            ),
        }
    web_jobs = [entry for entry in session.get("research", []) if entry.get("retrieval_sha256")]
    if session.get("research_policy") == "open_workspace":
        records = [read_json(Path(entry["request"]).with_name("retrieval.json")) for entry in web_jobs]
        costs["public_web"] = {
            "research_actions": len(session["research"]),
            "completed_receipts": len(records),
            "http_attempts_in_completed_receipts": sum(len(row["attempts"]) for row in records),
            "recorded_response_bytes": sum(item["body_bytes"] for row in records for item in row["requests"]),
            "acquisition_wall_seconds_nested": sum(row["wall_seconds"] for row in records),
            "paid_usd": sum(row["paid_usd"] for row in records),
        }
    costs["recorded_pipeline_wall_seconds"] = (
        costs["session_wall_seconds_inclusive"]
        + costs["freeze_and_reuse_wall_seconds_inclusive"]
        + costs["check_and_replay_stage_wall_seconds_inclusive"]
    )
    outcomes = {}
    for name in names:
        checked, replayed = checks["attempts"][name], replays["attempts"][name]
        row = {
            "selection_status": frozen["selections"][name]["status"],
            "check_status": checked["status"],
            "replay_status": replayed["status"],
        }
        if name in scores:
            row["score"] = scores[name]
        outcomes[name] = row
    result = {
        "phase": "complete" if frozen["session_completed"] else "uncompleted",
        "freeze_sha256": digest(output / "freeze.json"),
        "case_denominator": len(names),
        "outcomes": outcomes,
        "costs": costs,
        "case_preparation_and_shared_acquisition": frozen["cases"],
        "interpretation": frozen["interpretation"],
    }
    write_json(output / "summary.json", result)
    return result


def complete(session, cases, output, *, control=None):
    started, usage_before = time.monotonic(), _usage()
    options = {"control": control} if control is not None else {}
    freeze(session, cases, output, **options)
    run_checks(output, **options)
    run_checks(output, replay=True, **options)
    _check_control(control)
    result = summarize(output, **options)
    result["completion_driver_cost"] = _cost_since(usage_before, started)
    result["costs"]["recorded_pipeline_wall_seconds"] = (
        result["costs"]["session_wall_seconds_inclusive"] + result["completion_driver_cost"]["wall_seconds"]
    )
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
    p.add_argument("--case", choices=(*CASE_NAMES, SINGLE_CASE), required=True)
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
