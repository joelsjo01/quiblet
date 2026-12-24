"""Resume an immutable Phase 1 prefix with a scripted, training-only teacher."""

import time
from pathlib import Path

from quiblet import investigator as gen, research_investigator as flow
from quiblet.learning import assessment, batches, branches, journal
from quiblet.learning.failures import require_healthy_workers
from quiblet.learning.rollout import Episode, EpisodeControl
from quiblet.learning.teacher import make_teacher, native_answer
from quiblet.supervision import fingerprint
from quiblet.team_audit import verify_session
from tools.policy_screen import runner, states


def _snapshot(trial, turn, case, config, model):
    """Resolve only a committed training prefix in the caller's pinned Phase 1 report."""
    arms = gen.read(runner.OUTPUT / "report.json")["arms"]
    arm = next((a for a in arms.get(case["id"], {}).values() if a["trial"] == trial), None)
    if not arm or case["split"] != "train" or type(turn) is not int or turn <= 0:
        raise ValueError("Unknown training trial or prefix")
    root = runner.OUTPUT / "jobs" / trial / "attempt"
    original = root / "session/session.json"
    if gen.sha(original) != arm["session_sha256"]:
        raise ValueError("Phase 1 session identity changed")
    parent = gen.read(original)
    saved = states.verify(root / "states", parent)
    if saved != arm["states"]:
        raise ValueError("Changed collection receipts")
    item = next((s for s in saved if s["turns"] == turn), None)
    if not item:
        raise ValueError("No saved prefix at this decision")
    source = root / "states" / f"{turn:03}" / "session"
    record = gen.read(source / "session.json")
    require_healthy_workers(record)
    meta = record["learning"]
    if (
        source.resolve() != source
        or record["branch_origin"]["directory"] != str(original.parent)
        or record["branch_origin"]["turns"] != turn
        or record["phase"] != "paused"
        or record["active_wall_seconds"] != 0
        or record["selection"] is not None
        or record["pending"] is not None
        or record["research"]
        or record["interruptions"]
        or record["tests"]
        or record["recoveries"]
        or len(record["turns"]) != turn
        or record["generations"][-1].get("finish_reason") != "stop"
        or meta != parent["learning"]
        or meta["actor"] != "student"
        or meta["assisted"]
        or meta["capture"]
        or meta["start_turn"]
        or meta["split"] != "train"
        or item["case_sha256"] != fingerprint(case)
        or item["config_sha256"] != gen.sha(config)
        or record["model_directory"] != str(model.resolve())
        or item["remaining"] != int(meta["wall_seconds"] - record["wall_seconds"])
    ):
        raise ValueError("Invalid training origin, policy or remaining budget")
    return source, item


def _relocated(source, destination):
    """Move host evidence pointers only. Keep the student cwd and launcher text intact."""
    old, new = str(source), str(destination)
    record = gen.read(source / "session.json")
    for row in record["turns"]:
        for key in ("protocol", "generation"):
            row[key] = branches._rebase(row[key], old, new)
    record["commands"] = branches._rebase(record["commands"], old, new)
    return record


def _clone(source, path, item):
    # Already a branch. Creating a second branch_origin would invalidate the
    # original student's cwd and all run-script launchers in the prefix.
    flow.snapshot(source, path)
    if fingerprint(branches.mutable_state(path)) != item["state_sha256"]:
        raise ValueError("Prefix changed during copy")
    record = _relocated(source, path)
    for pattern in ("command-*/execution.json", "benchmarks/*/result.process.json"):
        for receipt in path.glob(pattern):
            gen.write(receipt, branches._rebase(gen.read(receipt), str(source), str(path)))
    gen.write(path / "session.json", record)
    verify_session(path)


def _verify_history(record, source, path, meta, script):
    prefix = _relocated(source, path)
    n = meta["start_turn"]
    if (
        record["learning"] != meta
        or record["branch_origin"] != prefix["branch_origin"]
        or record["turns"][:n] != prefix["turns"]
        or record["generations"][:n] != prefix["generations"]
        or record["pending"] is not None
        or record["interruptions"]
        or record["phase"] not in ("paused", "finished")
    ):
        raise ValueError("Uncommitted or mismatched continuation")
    suffix = record["generations"][n:]
    actions = script["actions"]
    if len(suffix) > len(actions) or (record["phase"] == "finished" and len(suffix) != len(actions)):
        raise ValueError("Unexpected number of teacher turns")
    for i, g in enumerate(suffix):
        protocol = gen.read(record["turns"][n + i]["protocol"])
        receipt = g["teacher"]
        if (
            receipt["provider"] != "scripted"
            or receipt["index"] != i
            or receipt["turn"] != n + i
            or receipt["script_sha256"] != fingerprint(script)
            or receipt["request_sha256"] != fingerprint(protocol)
            or g["final_response"] != native_answer(actions[i], protocol["tools"])
        ):
            raise ValueError("Incorrect teacher receipt")


def run(
    folder: Path,
    *,
    config: Path,
    model: Path,
    case: dict,
    trial: str,
    turn: int,
    actions: list,
    control,
    pause: Path,
):
    """Journal a private continuation. Call under the study's output lock and source guard."""
    if folder.resolve() != folder or folder.is_relative_to(runner.OUTPUT):
        raise ValueError("Use a separate absolute directory for each continuation")
    source, item = _snapshot(trial, turn, case, config, model)
    script = {"provider": "scripted", "actions": actions}
    teacher = make_teacher(script, folder / "unused")
    if (
        actions[-1]["action"] != "finish"
        or any(a["action"] in ("stop", "finish") for a in actions[:-1])
        or len(actions) > item["remaining_turns"]
    ):
        raise ValueError("Require a finite, complete teacher continuation within the original budget")
    meta = dict(
        actor="teacher",
        assisted=True,
        policy=None,
        capture=False,
        split="train",
        case_sha256=item["case_sha256"],
        state=fingerprint(item),
        start_turn=turn,
        prefix_seed=item["prefix_seed"],
        arm_seed=item["prefix_seed"],
        deadline=item["deadline"],
        wall_seconds=item["remaining"],
        max_turns=item["remaining_turns"],
    )
    path = folder / "session"

    def execute():
        if control.poll() or pause.exists():
            raise InterruptedError("Continuation stopped or paused")
        if path.exists():
            record = verify_session(path, control=control)
            _verify_history(record, source, path, meta, script)
            if record["phase"] == "paused":
                branches.verify_pause(path)
        else:
            _clone(source, path, item)
            record = None
        if not record or record["phase"] == "paused":
            episode = Episode(config, model, case["directory"], path, registered_case=case, resume=True)
            record = episode.start(meta, teacher, parent=control, pause=pause)
            _verify_history(record, source, path, meta, script)
            if record["phase"] == "paused":
                gen.write(folder / "pause.json", branches.mutable_state(path))
                raise InterruptedError("Remove PAUSE and resume the continuation")
        if control.poll() or pause.exists():
            raise InterruptedError("Continuation stopped or paused before grading")
        journal.prepare_local_retry(folder / "grade")
        budget = gen.read(config)["overnight"]["evaluation_wall_seconds"]
        limit = EpisodeControl(control, deadline_unix_seconds=time.time() + budget)
        grade = assessment.assess_attempt(path, case, folder / "grade", control=limit, assisted=True)
        if grade["status"] == "infra_error":
            raise RuntimeError(f"Invalid correction at {path}: {grade['reason']}")
        return dict(directory=str(path), grade=grade, grade_sha256=gen.sha(folder / "grade/assessment.json"))

    result = journal.completed(folder, fingerprint([meta, script]), execute)
    if result["directory"] != str(path):
        raise ValueError("Changed continuation path")
    record, grade = batches.admitted(result)
    _verify_history(record, source, path, meta, script)
    if not grade["assisted"] or grade["eligible_for_rl"] or grade["paid_usd"] or grade["paid_eur"]:
        raise ValueError("Expected a local teacher correction only")
    return result
