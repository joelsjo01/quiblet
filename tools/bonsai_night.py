"""Run one sequential, frozen TactLM study on public development inputs only."""

import argparse
from datetime import datetime
import fcntl
import json
from pathlib import Path
import shutil
import tempfile
import time

from quiblet import harness, harness_diagnostics, investigator as gen
from quiblet.harness_plan import opening_pilot
from quiblet.overnight import exclusive_run
from quiblet.supervision import fingerprint
from tools.bonsai_diagnostics import prefix


def studies(case):
    base = opening_pilot(case)
    a, b, c = base["seeds"]
    workspace = {"opening": "workspace"}

    def exercise(level, seed):
        return dict(base, prefix=prefix(level), seeds=[seed], arms={level: workspace},
                    max_turns=4, wall_seconds=1500)

    # Reverse relative order on seed two. Equal setup lengths give the same
    # absolute turn index and sampling seed at the first student decision.
    primary = {
        f"runnable-{a}": exercise("runnable", a),
        f"specified-{a}": exercise("specified", a),
        f"specified-{b}": exercise("specified", b),
        f"runnable-{b}": exercise("runnable", b),
        "autonomous": dict(base, seeds=[a, b], max_turns=12, wall_seconds=3000, arms={
            "workspace": workspace, "original": {}, "medium": dict(workspace, reasoning="medium"),
            "eight": dict(workspace, max_turns=8)}),
        "selection": dict(base, prefix=prefix("measured"), seeds=[a, b], max_turns=3, wall_seconds=720,
                          arms={"current": workspace, "compact": dict(workspace, memory="compact")}),
    }
    # Whole matched blocks only, in this order, independent of the outcomes.
    return [primary, {f"runnable-{c}": exercise("runnable", c), f"specified-{c}": exercise("specified", c)},
            {"replication": dict(primary["autonomous"], seeds=[c], arms={"original": {}, "workspace": workspace})}]


def _validate_start(plan, record, briefing, memory):
    """Check the exercise premises after the actual student context rebuild."""
    script = plan["prefix"]
    supplied = [a["strategy"] for a in script if a["action"] == "test"]
    tests = record["tests"]
    if ([t["strategy"] for t in tests] != supplied
            or any(not t["valid"] or t["validation"]["empty"] or "public_limit_per_split" in t for t in tests)
            or len({t["patch_sha256"] for t in tests}) != len(tests)):
        raise ValueError("Expected distinct, valid, full public tests only for measured selection")
    if (briefing["turns_left"] != plan["max_turns"] or briefing["memory"]["excerpt"] != script[-1]["note"]
            or [t["strategy"] for t in briefing["tested_candidates"]] != supplied):
        raise ValueError("The continuation lost the assigned task, tests or decision budget")
    for i, candidate in enumerate(briefing["tested_candidates"]):
        if candidate["test"] != i or not candidate["valid"]:
            raise ValueError("The test numbers changed during reconstruction")
        if memory == "compact":
            for split in ("fit", "verify"):
                totals = tests[i]["development"]["scores"][split]["summary"]["totals"]
                lost = totals["gains"] - totals["gains_kept"]
                expected = {"recovered": [totals["recovered"], totals["losses"]],
                            "gains_kept": [totals["gains_kept"], totals["gains"]],
                            "stable_broken": [totals["newly_wrong"] - lost, totals["updated_correct"] - totals["gains"]]}
                if any(candidate[split][key] != value for key, value in expected.items()):
                    raise ValueError("Reconstructed evidence disagrees with public measurements")


def check_prefix(root, registration):
    """Render the exact continuation without sampling. Retain the audited setup once."""
    plan = registration["plan"]
    comparison = harness.Comparison(root, registration)
    comparison.guard()
    state = comparison.prefix()
    case, = plan["cases"]
    prompts = {}
    for arm, options in plan["arms"].items():
        memory = options.get("memory", "current")
        config = root / f"arm-{arm}.json"
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            copy = Path(tmp) / "session"
            harness_diagnostics.restore(state, copy, case, config, test_memory=memory)
            app = harness.HarnessEpisode(config, comparison.model, case["directory"], copy,
                                         registered_case=case, resume=True)
            try:
                app.meta = harness._metadata(registration, case, plan["seeds"][0], state, arm=arm)
                app.initial_turn, app.remaining = state["turns"], plan["wall_seconds"]
                messages, projection = app.context("lead")
                briefing = json.loads(messages[2]["content"].split("\n", 1)[1])
                _validate_start(plan, app.record, briefing, memory)
                prompts[arm] = projection["prompt_tokens_sha256"]
            finally:
                app.lock.close()
    if len(set(prompts.values())) != len(prompts):
        raise ValueError("Memory comparison produced identical continuations")
    return prompts


def prepare(case, root, until):
    blocks = studies(case)
    epoch = int(time.time())
    root.mkdir(parents=True)
    identity = {}
    for group in blocks:
        for name, plan in group.items():
            registration = harness.register(plan, root / name, epoch=epoch)
            identity[name] = fingerprint(registration)
            print("Registered", name, registration["preview"], flush=True)
    gen.write(root / "study.json", {"epoch": epoch, "until": until, "blocks": [list(g) for g in blocks],
                                     "registrations": identity, "runner": gen.sha(__file__)})


def run(root):
    study = gen.read(root / "study.json")
    if study["runner"] != gen.sha(__file__):
        raise ValueError("Study runner changed")
    for number, group in enumerate(study["blocks"]):
        jobs = {name: gen.read(root / name / "registration.json") for name in group}
        if any(fingerprint(reg) != study["registrations"][name] for name, reg in jobs.items()):
            raise ValueError("A registered comparison changed")
        seconds = sum(len(reg["schedule"]) * reg["plan"]["wall_seconds"] for reg in jobs.values())
        admitted = root / f"block-{number}.json"
        if not admitted.exists():
            if number and time.time() + seconds + 600 > study["until"]:
                print("Remaining time cannot cover another complete paired block", flush=True)
                break
            gen.write(admitted, {"jobs": group, "started": time.time(), "student_seconds": seconds})
        for name, registration in jobs.items():
            path = root / name
            if (root / "STOP").exists() or (root / "PAUSE").exists():
                raise InterruptedError("Study stopped between comparisons")
            if shutil.disk_usage(root).free < 20 * 1024**3:
                raise RuntimeError("Insufficient free space for the next comparison")
            print(datetime.now().astimezone().isoformat(), name, flush=True)
            if "prefix" in registration["plan"]:
                with exclusive_run(), (path / "LOCK").open("a+") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    prompts = check_prefix(path, registration)
            result = harness.resume(path)
            if "prefix" in registration["plan"]:
                for row in result["attempts"]:
                    record = gen.read(Path(row["session"]) / "session.json")
                    start = row["metrics"]["prefix_turns"]
                    if record["turns"][start]["prompt_tokens_sha256"] != prompts[row["arm"]]:
                        raise ValueError("Student did not receive the verified continuation")
            print("Completed", name, result["chain"], flush=True)
    print("Study complete", datetime.now().astimezone().isoformat(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--case", type=Path, help="Register fresh comparisons on this public TactLM case")
    parser.add_argument("--until", type=datetime.fromisoformat, help="Optional block cutoff with UTC offset")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.case:
        if not args.until or args.until.tzinfo is None or args.until.timestamp() <= time.time():
            parser.error("Supply a future --until with UTC offset")
        prepare(args.case, root, args.until.timestamp())
    elif args.until or args.prepare_only:
        parser.error("Use --case for a fresh registration")
    if not args.prepare_only:
        run(root)


if __name__ == "__main__":
    main()
