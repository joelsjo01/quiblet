"""Sequential, frozen-model harness comparisons on development cases only."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import tempfile
import time
from copy import deepcopy
from pathlib import Path

from . import harness_assessment, investigator as gen
from .harness_metrics import paired_report, trace_metrics
from .harness_plan import day_run, opening_pilot, resolve
from .learning import branches
from .learning.journal import completed, prepare_local_retry
from .learning.rollout import Episode
from .overnight import exclusive_run
from .supervision import ExecutionControl, fingerprint
from .team_audit import verify_session
from .team_investigator import _sources, atomic_write


class _Cancelled(InterruptedError):
    """A hard stop during an attempt cannot be resumed as a clean pause."""


class _Monitor(ExecutionControl):
    """Sample the host during decoding as well as target execution. Never control it."""

    def __init__(self, stop):
        super().__init__(stop_path=stop)
        self.next_sample = 0
        self.pressure = []

    def poll(self):
        event = super().poll()
        now = time.monotonic()
        if event is None and sys.platform == "darwin" and now >= self.next_sample:
            self.next_sample = now + 15
            try:
                raw = subprocess.check_output(
                    ["/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
                    stderr=subprocess.DEVNULL,
                    timeout=1,
                )
                self.pressure.append(int(raw))
            except (OSError, ValueError, subprocess.SubprocessError):
                self.next_sample = float("inf")  # Unsupported measurements remain missing.
        return event


class HarnessEpisode(Episode):
    """Use the audited tool loop with a frozen actor and separate case admission."""

    interpretation = (
        "Frozen development investigation. See assistance and assessment scope before comparison."
    )

    def require_case(self, *, resume, exploratory):
        entry = self.registered_case
        if (
            exploratory
            or self.config.get("learning_offline") is not True
            or Path(entry["directory"]).resolve() != self.case
        ):
            raise ValueError("Expected the registered offline harness case")
        self.scope, self.screen_qualification = harness_assessment.require_case(entry)
        if self.scope == "healthy" and self.config.get("repair_assignment"):
            raise ValueError("Use the neutral assignment for healthy controls")

    def at_turn_limit(self, meta):
        if meta["max_turns"] is not None:
            return super().at_turn_limit(meta)
        if (
            self.scope != "public"
            or meta["assisted"]
            or meta["start_turn"]
            or meta["actor"] != "student"
            or meta["capture"]
            or meta["policy"].get("adapter") is not None
            or meta["policy"]["sha256"] != self.record["model_manifest_sha256"]
            or "learning_max_turns" in self.config
            or meta["wall_seconds"] <= 0
            or meta["wall_seconds"] != self.config["supervision"]["wall_seconds"]
        ):
            raise ValueError("Time-only runs require a fresh frozen public start with a fixed budget")
        return False

    def context_time(self):
        # Setup is charged once and has its own real timer. No setup decision
        # consumes any of the time displayed to the eventual student branches.
        if self.meta["actor"] == "scripted":
            return self.meta["deadline"] - self.remaining
        return super().context_time()

    def after_turn(self):
        super().after_turn()
        turn = self.record["turns"][-1]
        if "python_sources" not in turn:
            turn["python_sources"] = {
                p.relative_to(self.workspace).as_posix(): gen.sha(p)
                for p in self.workspace.rglob("*.py")
                if p.relative_to(self.workspace).parts[0] != ".quiblet-benchmark"
                and p.is_file()
                and not p.is_symlink()
            }
        log = Path(turn["generation"]).with_name("tokens.jsonl")
        if log.is_file():
            with log.open("rb") as stream:
                first = stream.readline()
            if first.endswith(b"\n"):
                turn["first_token_seconds"] = json.loads(first)["seconds"]
        turn["elapsed_seconds"] = self.prior_wall + time.monotonic() - self.started


def _metadata(registration, case, seed, prefix=None, *, arm=None):
    plan = registration["plan"]
    model = registration["model_sha256"]
    state = prefix or {}
    return {
        "case_sha256": fingerprint(case),
        "split": "development",
        "actor": "student",
        "policy": {"adapter": None, "rank": 8, "sha256": model, "base": model},
        "state": fingerprint(state or {"case": case, "seed": seed, "start": 0}),
        "start_turn": state.get("turns", 0),
        "prefix_seed": state.get("prefix_seed"),
        "assisted": bool(state),
        "arm_seed": seed,
        "capture": False,
        "deadline": registration["epoch"] + plan["wall_seconds"],
        "max_turns": plan["arms"].get(arm, {}).get("max_turns", plan["max_turns"]),
        "wall_seconds": plan["wall_seconds"],
    }


def _config_file(root, name):
    return root / f"arm-{name}.json"


def _preview(root, registration):
    """Render the real initial context on throwaway clean workspaces, without inference."""
    plan = registration["plan"]
    results = {}
    for case in plan["cases"]:
        by_arm = {}
        for arm in plan["arms"]:
            with tempfile.TemporaryDirectory(dir=root) as scratch:
                team = HarnessEpisode(
                    _config_file(root, arm),
                    registration["model"],
                    case["directory"],
                    Path(scratch) / "session",
                    registered_case=case,
                )
                try:
                    team.meta = _metadata(registration, case, plan["seeds"][0], arm=arm)
                    team.record["deadline_unix_seconds"] = team.meta["deadline"]
                    team.initial_turn, team.remaining = 0, plan["wall_seconds"]
                    messages, projection = team.context("lead")
                    by_arm[arm] = {
                        "messages": fingerprint(messages),
                        "prompt": projection["prompt_tokens_sha256"],
                        "tokens": projection["projected_prompt_tokens"],
                    }
                finally:
                    team.lock.close()
        for a in by_arm:
            for b in by_arm:
                ca, cb = registration["configs"][a], registration["configs"][b]
                changed = ca["team"].get("opening") != cb["team"].get("opening") or ca.get(
                    "learning_max_turns"
                ) != cb.get("learning_max_turns")
                if (by_arm[a]["messages"] != by_arm[b]["messages"]) != changed:
                    raise ValueError("Unexpected difference or missing treatment in initial messages")
                changed |= ca["reasoning_effort"] != cb["reasoning_effort"]
                if (by_arm[a]["prompt"] != by_arm[b]["prompt"]) != changed:
                    raise ValueError("Unexpected difference or missing treatment in opening tokens")
        results[case["id"]] = by_arm
    return results


def _match_opening(previous, root, resolved):
    """Reproduce the first student inputs without loading a previous investigator."""
    previous = Path(previous).resolve()
    if root.is_relative_to(previous) or "prefix" in resolved["plan"]:
        raise ValueError("Use separate output and an unassisted start for matched openings")
    prior = gen.read(previous / "registration.json")
    progress = gen.read(previous / "progress.json")
    identity = fingerprint(prior)
    if (
        progress["identity"] != identity
        or progress["phase"] != "complete"
        or progress["completed"] != len(prior["schedule"])
    ):
        raise ValueError("Expected an intact, completed comparison")
    for key in ("plan", "schedule", "scopes", "tools_sha256"):
        if fingerprint(prior[key]) != fingerprint(resolved[key]):
            raise ValueError(f"Opening comparison changed: {key}")
    configs = deepcopy(resolved["configs"])
    for arm, config in configs.items():
        old = prior["configs"][arm]
        for key in ("repository", "revision"):
            config["models"]["qwen"][key] = old["models"]["qwen"][key]
        config["sampling_guidance"] = old["sampling_guidance"]
    if fingerprint(configs) != fingerprint(prior["configs"]):
        raise ValueError("Opening comparison changed: configuration")
    report = gen.read(previous / "report.json")
    chain = fingerprint([identity, None])
    for row in report["attempts"]:
        chain = fingerprint([chain, row])
    if (
        report["identity"] != identity
        or chain != report["chain"]
        or chain != progress["chain"]
        or summarize(prior, report["attempts"]) != report["comparisons"]
    ):
        raise ValueError("Previous comparison report changed")
    # Only the logical clock appears in the prompt. Episode.start starts a fresh wall timer.
    resolved["epoch"] = prior["epoch"]
    resolved["matched_opening"] = {"identity": identity, "chain": chain}
    return prior["preview"]


def register(plan, root, *, match=None, epoch=None):
    """Freeze a new queue. Existing directories can only be opened with resume."""
    started = time.monotonic()
    resolved = resolve(plan)
    root = Path(root).resolve()
    for path in [resolved["model"], *(c["directory"] for c in plan["cases"])]:
        if root.is_relative_to(Path(path).resolve()):
            raise ValueError("Keep harness output outside the model and case directories")
    if epoch is not None and (type(epoch) is not int or epoch < 0 or match is not None):
        raise ValueError("Use a single logical start time for new registrations")
    resolved["epoch"] = int(time.time()) if epoch is None else epoch
    if match is not None:
        expected = _match_opening(match, root, resolved)
    root.mkdir(parents=True)
    for arm, config in resolved["configs"].items():
        gen.write(_config_file(root, arm), config)
    resolved["preview"] = _preview(root, resolved)
    if match is not None and resolved["preview"] != expected:
        raise ValueError("Opening messages or prompt tokens differ from the previous comparison")
    resolved["preparation_seconds"] = time.monotonic() - started
    if resolved["sources"] != _sources():
        raise ValueError("Code changed during preparation")
    gen.write(root / "registration.json", resolved)
    gen.write(root / "progress.json", {"identity": fingerprint(resolved), "phase": "ready", "completed": 0})
    return resolved


def _check_start(record, registration, job, meta, config):
    if (
        record.get("learning") != meta
        or record.get("pending") is not None
        or meta["max_turns"] is None
        and record.get("termination") == "turn_limit"
        or record["phase"] not in ("stopped", "finished", "paused")
        or record["sources"] != registration["sources"]
        or record["config_sha256"] != gen.sha(config)
        or record["model_manifest_sha256"] != registration["model_sha256"]
        or any(e["reason"] != "session_deadline" for e in record["interruptions"])
    ):
        raise ValueError("Round changed or interrupted outside the registered comparison")
    if meta["assisted"]:
        branch = record["harness_diagnostic"]
        plan = registration["plan"]
        if (
            branch["test_memory"] != plan["arms"][job["arm"]].get("memory", "current")
            or branch["actions"] != plan["prefix"]
        ):
            raise ValueError("Diagnostic setup or treatment changed")
    if record["turns"]:
        first = registration["preview"][job["case"]][job["arm"]]["prompt"]
        if record["turns"][0]["prompt_tokens_sha256"] != first:
            raise ValueError("Unexpected first prompt in harness run")


def _diagnostic_outcome(session, case, meta, control):
    record = verify_session(session, control=control)
    if not record.get("harness_diagnostic") or not meta["assisted"]:
        raise ValueError("Expected an assisted diagnostic branch")
    return {
        "case_id": case["id"],
        "scope": "public",
        "assisted": True,
        "status": "diagnostic",
        "submitted": record["selection"] is not None,
        "replayed": False,
        "success": None,
        "termination": record["termination"],
        "arm_seed": meta["arm_seed"],
    }


class Comparison:
    def __init__(self, root, registration):
        self.root, self.registration = root, registration
        self.plan = registration["plan"]
        self.identity = fingerprint(registration)
        self.model = Path(registration["model"])
        self.control = _Monitor(root / "STOP")
        self.pause = root / "PAUSE"
        self.cases = {case["id"]: case for case in self.plan["cases"]}

    def guard(self):
        if self.control.poll():
            raise _Cancelled("Host cancelled the investigation")
        if self.pause.exists():
            raise InterruptedError("Host requested a pause")
        if (
            _sources() != self.registration["sources"]
            or gen.sha(self.model / "quiblet-manifest.json") != self.registration["model_sha256"]
            or fingerprint(gen.read(self.root / "registration.json")) != self.identity
        ):
            raise ValueError("Harness input changed")
        for arm, config in self.registration["configs"].items():
            if gen.read(_config_file(self.root, arm)) != config:
                raise ValueError("Registered arm changed")

    def prefix(self):
        actions = self.plan.get("prefix")
        if actions is None:
            return None
        from .harness_diagnostics import create_prefix, seal

        folder = self.root / "prefix"
        case = self.plan["cases"][0]
        config = _config_file(self.root, next(iter(self.plan["arms"])))
        meta = {**_metadata(self.registration, case, 1), "assisted": True, "max_turns": len(actions)}

        def build():
            if (folder / "session").exists():
                raise RuntimeError("Uncommitted diagnostic prefix. Inspect it before restarting")
            snapshot = create_prefix(
                config, self.model, case, folder / "session", actions=actions, meta=meta, parent=self.control
            )
            return {"snapshot": snapshot}

        state = completed(folder, fingerprint([self.identity, meta, actions]), build)["snapshot"]
        if seal(folder / "session") != state:
            raise ValueError("Diagnostic state changed")
        return state

    def attempt(self, folder, job, prefix):
        case = self.cases[job["case"]]
        arm = job["arm"]
        meta = _metadata(self.registration, case, job["seed"], prefix, arm=arm)
        config = _config_file(self.root, arm)
        session = folder / "session"

        def execute():
            sampling_start = len(self.control.pressure)
            record = None
            if session.exists():
                record = verify_session(session)
                _check_start(record, self.registration, job, meta, config)
                if record["phase"] == "paused":
                    branches.verify_pause(session)
            elif prefix:
                from .harness_diagnostics import restore

                memory = self.plan["arms"][arm].get("memory", "current")
                restore(prefix, session, case, config, test_memory=memory)
            if record is None or record["phase"] == "paused":
                episode = HarnessEpisode(
                    config,
                    self.model,
                    case["directory"],
                    session,
                    registered_case=case,
                    resume=session.exists(),
                )
                record = episode.start(meta, parent=self.control, pause=self.pause)
                if record.get("termination") == "host_stop":
                    raise _Cancelled("Host cancelled the investigation")
                if record["phase"] == "paused":
                    gen.write(folder / "pause.json", branches.mutable_state(session))
                    raise InterruptedError("Paused after a committed decision")
            self.guard()
            _check_start(record, self.registration, job, meta, config)
            limit = self.registration["configs"][arm]["overnight"]["evaluation_wall_seconds"]
            control = ExecutionControl(
                stop_path=self.root / "STOP", deadline_unix_seconds=time.time() + limit
            )
            if prefix:
                outcome = _diagnostic_outcome(session, case, meta, control)
            else:
                prepare_local_retry(folder / "grade")
                outcome = harness_assessment.assess_attempt(session, case, folder / "grade", control=control)
                if outcome["status"] == "infra_error":
                    if self.control.poll():
                        raise _Cancelled("Host cancelled the assessment")
                    raise RuntimeError("Invalid harness measurement: " + outcome["reason"])
                if outcome["scope"] != self.registration["scopes"][job["case"]]:
                    raise ValueError("Assessment scope changed")
            samples = self.control.pressure[sampling_start:]
            return {
                **job,
                "case_id": case["id"],
                "session": str(session),
                "resume_count": record["resume_count"],
                "pressure_samples": len(samples),
                "peak_pressure_level": max(samples, default=None),
                "metrics": trace_metrics(record),
                "outcome": outcome,
            }

        return completed(folder, fingerprint([self.identity, job, meta]), execute)

    def run(self):
        progress = self.root / "progress.json"
        report = self.root / "report.json"
        last = gen.read(progress)
        jobs = self.registration["schedule"]
        if (
            last.get("identity") != self.identity
            or type(last.get("completed")) is not int
            or not 0 <= last["completed"] <= len(jobs)
        ):
            raise ValueError("Invalid run history")
        if last.get("phase") == "cancelled":
            raise ValueError("A cancelled investigation cannot resume as a clean start")
        high_water = last["completed"]
        if (
            last.get("phase") == "complete"
            and not report.is_file()
            or report.exists()
            and high_water != len(jobs)
        ):
            raise ValueError("Inconsistent report and progress")
        for i in range(high_water):
            if not (self.root / f"attempt-{i:03d}/result.json").is_file():
                raise ValueError("Missing committed attempt")
        rows = []

        def publish(phase, **fields):
            atomic_write(
                progress,
                {
                    "identity": self.identity,
                    "phase": phase,
                    "completed": len(rows),
                    "total": len(jobs),
                    **fields,
                },
            )

        self.guard()
        if high_water and "prefix" in self.plan and not (self.root / "prefix/result.json").is_file():
            raise ValueError("Missing committed diagnostic prefix")
        prefix = self.prefix()
        chain = fingerprint([self.identity, prefix])
        for i, job in enumerate(jobs):
            self.guard()
            folder = self.root / f"attempt-{i:03d}"
            if i == high_water and (high_water or last.get("chain")) and last.get("chain") != chain:
                raise ValueError("Progress does not match the completed attempts")
            if not (folder / "result.json").is_file():
                publish("running", job=job, chain=chain, pid=os.getpid(), started_unix_seconds=time.time())
                print(f"{i + 1}/{len(jobs)}  {job['case']}  seed={job['seed']}  {job['arm']}", flush=True)
            try:
                row = self.attempt(folder, job, prefix)
            except Exception as error:
                if i >= high_water:
                    phase = "paused" if isinstance(error, InterruptedError) else "error"
                    publish(
                        "cancelled" if isinstance(error, _Cancelled) else phase,
                        job=job,
                        chain=chain,
                        reason=str(error),
                    )
                raise
            rows.append(row)
            chain = fingerprint([chain, row])
            if i >= high_water:
                publish("running", chain=chain)
                print(
                    json.dumps(
                        {
                            "status": row["outcome"]["status"],
                            "turns": row["metrics"]["turns"],
                            "seconds": row["metrics"]["investigation_seconds"],
                        }
                    ),
                    flush=True,
                )
        self.guard()
        if high_water == len(jobs) and last.get("chain") != chain:
            raise ValueError("Completed comparison changed")
        summary = summarize(self.registration, rows)
        result = {
            "identity": self.identity,
            "chain": chain,
            "attempts": rows,
            "comparisons": summary,
            "preparation_seconds": self.registration["preparation_seconds"],
            "prefix_seconds": prefix["elapsed_seconds"] if prefix else 0,
        }
        if report.exists():
            if gen.read(report) != result:
                raise ValueError("Published report changed")
        else:
            gen.write(report, result)
        publish("complete", chain=chain)
        return result


def summarize(registration, rows):
    """No pooling of seed replicates, healthy controls or public-only cases."""
    plan = registration["plan"]
    baseline, *challengers = plan["arms"]
    summaries = {}
    if [{k: row[k] for k in ("case", "arm", "seed")} for row in rows] != registration["schedule"]:
        raise ValueError("Results do not match the assigned queue")
    for case in plan["cases"]:
        by_arm = {}
        for arm in challengers:
            matched = [r for r in rows if r["case"] == case["id"] and r["arm"] in (baseline, arm)]
            ceilings = {k: plan["arms"][k].get("max_turns", plan["max_turns"]) for k in (baseline, arm)}
            by_arm[arm] = paired_report(
                matched,
                baseline=baseline,
                challenger=arm,
                seeds=plan["seeds"],
                ceilings=ceilings if len(set(ceilings.values())) > 1 else None,
            )
        summaries[case["id"]] = {
            **{k: case[k] for k in ("lineage", "kind", "family", "mechanism")},
            "assignment": plan["assignment"],
            "assisted": "prefix" in plan,
            "vs_baseline": by_arm,
        }
    return summaries


def resume(root):
    root = Path(root).resolve()
    with exclusive_run(), (root / "LOCK").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        registration = gen.read(root / "registration.json")
        current = resolve(registration["plan"])
        if any(fingerprint(value) != fingerprint(registration[key]) for key, value in current.items()):
            raise ValueError("The registered harness inputs changed")
        return Comparison(root, registration).run()


def status(root):
    """Read atomic progress and the most recent committed session without loading models."""
    registration = gen.read(root / "registration.json")
    progress = gen.read(root / "progress.json")
    if progress["identity"] != fingerprint(registration):
        raise ValueError("Registration changed")
    progress["total"] = len(registration["schedule"])
    if progress["phase"] == "running":
        with (root / "LOCK").open("r") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                progress["controller_active"] = True
            else:
                progress["controller_active"] = False
    if progress.get("job"):
        path = root / f"attempt-{progress['completed']:03d}" / "session/session.json"
        if path.is_file():
            record = gen.read(path)
            pending = record["pending"] or {}
            progress.update(
                decisions=len(record["turns"]),
                tests=len(record["tests"]),
                operation=pending.get("operation"),
                last_saved_seconds=record["wall_seconds"],
            )
            if pending.get("operation") == "generation":
                tokens = path.parent / f"turn-{pending['turn']:03d}" / "tokens.jsonl"
                if tokens.is_file():
                    with tokens.open("rb") as stream:
                        progress["current_output_tokens"] = sum(1 for _ in stream)
    return progress


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    presets = {"pilot": opening_pilot, "day": day_run}
    for name in (*presets, "run", "resume", "status"):
        command = sub.add_parser(name)
        if name in presets or name == "run":
            command.add_argument(
                "source", type=Path, help="TactLM public case" if name in presets else "Plan JSON"
            )
            command.add_argument("--prepare-only", action="store_true")
        if name == "pilot":
            command.add_argument("--match", type=Path, help="Require identical starts to a completed pilot")
        command.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.output.resolve()
    if args.action == "status":
        print(json.dumps(status(root), indent=2))
        return
    if args.action in presets or args.action == "run":
        plan = presets.get(args.action, gen.read)(args.source)
        registration = register(plan, root, match=getattr(args, "match", None))
        print(f"Registered {len(registration['schedule'])} starts in {root}", flush=True)
        print(json.dumps(registration["preview"], indent=2), flush=True)
        if args.prepare_only:
            return
    resume(root)
    print(f"Report: {root / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
