"""Assisted development exercises. A scripted prefix can never seed a training branch."""

import hashlib
import time
from pathlib import Path

from . import investigator as gen
from .learning import branches
from .learning.failures import require_healthy_workers
from .learning.rollout import EpisodeControl, tokenizer_for
from .learning.teacher import Teacher, native_answer
from .supervision import fingerprint
from .team_audit import verify_session
from .team_investigator import team_tools


def validate_actions(actions, config):
    """Require one offline, nonterminal native call for each setup decision."""
    if (
        not isinstance(actions, list)
        or not actions
        or config.get("learning_offline") is not True
        or not config["team"].get("continuity")
    ):
        raise ValueError("A diagnostic needs a nonempty offline script and continuity")
    tools = team_tools(config=config)
    for action in actions:
        if (
            not isinstance(action, dict)
            or not isinstance(action.get("action"), str)
            or action["action"] in ("finish", "stop", "research")
        ):
            raise ValueError("Diagnostic setup requires a public action without submission or stop")
        native_answer(action, tools)
    return fingerprint({"provider": "scripted", "actions": actions})


def verify_diagnostic(record, config):
    """Validate setup provenance before replay. No diagnostic is eligible for training."""
    meta, exercise = record["learning"], record["harness_diagnostic"]
    count = exercise["turns"]
    if (
        meta["split"] != "development"
        or meta["assisted"] is not True
        or meta["capture"] is not False
        or meta["deadline"] != record["deadline_unix_seconds"]
        or type(count) is not int
        or count != len(exercise["actions"])
        or exercise["script_sha256"] != validate_actions(exercise["actions"], config)
        or exercise["test_memory"] not in ("current", "compact", "detailed")
        or record["research"]
        or record["paid_usd"]
        or record.get("paid_eur")
    ):
        raise ValueError("Invalid assisted development diagnostic")
    if meta["actor"] == "scripted":
        if (
            meta["start_turn"]
            or len(record["turns"]) > count
            or meta["max_turns"] != count
            or meta["arm_seed"] != exercise["prefix_seed"]
        ):
            raise ValueError("Scripted diagnostic bounds changed")
    elif (
        meta["actor"] != "student"
        or meta["start_turn"] != count
        or len(record["turns"]) < count
        or record["branch_origin"]["turns"] != count
        or meta["prefix_seed"] != exercise["prefix_seed"]
        or meta["policy"].get("adapter") is not None
        or meta["policy"]["sha256"] != record["model_manifest_sha256"]
    ):
        raise ValueError("Expected an assisted frozen continuation")


def verify_scripted_call(record, turn, request, generation, protocol):
    exercise = record["harness_diagnostic"]
    receipt = generation["teacher"]
    action = exercise["actions"][turn]
    answer = native_answer(action, protocol["tools"])
    if (
        request.get("actor") != "teacher"
        or "learning" in request
        or "learning" in generation
        or receipt["provider"] != "scripted"
        or receipt["turn"] != turn
        or receipt["index"] != turn
        or receipt["script_sha256"] != exercise["script_sha256"]
        or receipt["request_sha256"] != fingerprint(protocol)
        or receipt["answer_sha256"] != hashlib.sha256(answer.encode()).hexdigest()
        or generation["final_response"] != answer
        or receipt["paid_usd"]
        or receipt["paid_eur"]
    ):
        raise ValueError("Scripted diagnostic action differs from its receipt")
    return exercise["prefix_seed"]


def seal(session):
    """Verify a completed setup and freeze its public workspace, caches and evidence."""
    session = Path(session).resolve()
    record = verify_session(session)
    require_healthy_workers(record)
    meta = record["learning"]
    exercise = record.get("harness_diagnostic")
    if (
        not exercise
        or meta["actor"] != "scripted"
        or record.get("branch_origin")
        or len(record["turns"]) != exercise["turns"]
        or not branches.branchable(record)
        or any(
            obs.get("type") == "action_error" or obs.get("status") == "not_executed"
            for turn in record["turns"]
            for obs in turn["observations"]
        )
    ):
        raise ValueError("Diagnostic did not complete its scripted prefix")
    return {
        "directory": str(session),
        **branches.mutable_state(session),
        "case_sha256": meta["case_sha256"],
        "config_sha256": record["config_sha256"],
        "turns": exercise["turns"],
        "prefix_seed": exercise["prefix_seed"],
        "deadline": meta["deadline"],
        "script_sha256": exercise["script_sha256"],
        "elapsed_seconds": record["active_wall_seconds"],
    }


def create_prefix(config, model, case, session, *, actions, meta, parent=None, **options):
    """Run the exact local script through normal tools and capture assisted receipts."""
    from .harness import HarnessEpisode

    settings = gen.read(config)
    script_sha256 = validate_actions(actions, settings)
    if (
        case["split"] != "development"
        or meta["split"] != "development"
        or meta["case_sha256"] != fingerprint(case)
        or meta["assisted"] is not True
        or meta["start_turn"]
        or meta["max_turns"] != len(actions)
        or settings["learning_max_turns"] <= len(actions)
        or options.get("resume")
    ):
        raise ValueError("Expected a fresh assisted development prefix and space to continue")
    app = HarnessEpisode(config, model, case["directory"], session, registered_case=case, **options)
    try:
        # This fixed local provider cannot invoke the hosted teaching path.
        app.teacher = Teacher({"provider": "scripted", "actions": actions}, ledger_path=None)
        app.teacher.before_dispatch = app.check_dispatch
        app.meta = dict(meta, actor="scripted", capture=False)
        app.initial_turn, app.pause, app.remaining = 0, None, meta["wall_seconds"]
        app.control = EpisodeControl(
            parent,
            stop_path=app.output / "STOP",
            deadline_unix_seconds=time.time() + app.remaining - (time.monotonic() - app.started),
        )
        app.actions.control = app.control
        app.record.update(
            learning=app.meta,
            deadline_unix_seconds=meta["deadline"],
            interpretation="Scripted, assisted development setup. No policy samples.",
            harness_diagnostic=dict(
                turns=len(actions),
                actions=actions,
                script_sha256=script_sha256,
                prefix_seed=meta["arm_seed"],
                test_memory="current",
            ),
        )
        if app.screen_qualification is not None:
            app.record["screen_qualification_sha256"] = app.screen_qualification
        app.save()
        app.tokenizer = tokenizer_for(app.model)
    except BaseException:
        app.lock.close()
        raise
    app.run()
    return seal(session)


def restore(state, session, case, config, *, test_memory="current"):
    """Privately clone one assisted development state. Vary memory only after the fork."""
    source, destination = Path(state["directory"]).resolve(), Path(session).resolve()
    if (
        test_memory not in ("current", "compact", "detailed")
        or destination.is_relative_to(source)
        or case["split"] != "development"
        or state["case_sha256"] != fingerprint(case)
        or state["config_sha256"] != gen.sha(config)
        or seal(source) != state
    ):
        raise ValueError("Diagnostic origin, memory policy or registration changed")
    branches._copy_verified(state, destination)
    record = gen.read(destination / "session.json")
    record["harness_diagnostic"]["test_memory"] = test_memory
    gen.write(destination / "session.json", record)
    verify_session(destination)
