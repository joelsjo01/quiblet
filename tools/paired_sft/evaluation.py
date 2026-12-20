"""Verify the single matched Gemma start and separate workflow from repair success."""

import json
from pathlib import Path

from quiblet import research_investigator as flow
from quiblet.cases import digest, read_json, verified_bytes
from quiblet.learning import assessment, comparison, journal
from quiblet.learning.evaluation import compare_attempts
from quiblet.learning.failures import execution_failed
from quiblet.supervision import fingerprint
from tools.lesson_export import ARMS

CONTROLS = flow.ROOT / "artifacts/grammar-development-20261219/controls"
CONTROLS_SHA256 = "d7b6212c4c38d688d5d7156459f211336572c34c6c6c4a06e2d2b4957ed20cba"
CASE_ID = "dev-agreement"
SEED = 501


def _checked(path, expected):
    try:
        return json.loads(verified_bytes(path, expected))
    except (OSError, ValueError) as error:
        raise ValueError(f"Changed evidence at {path}") from error


def _measurement(case, folder, report, patch_sha256):
    """Re-score the recorded independent rows. No target execution or new draw."""
    spec = _checked(folder / "measurement.json", report["measurement_sha256"])
    evidence = _checked(folder / "evidence.json", report["evidence_sha256"])
    panel = _checked(Path(case["panel"]), case["panel_sha256"])
    score = read_json(folder / "score.json")
    recalculated = assessment.score_outcomes(
        evidence["rows"], panel["contract"], max_stable_damage=panel["max_stable_damage"]
    )
    recalculated["reward"] = None  # Development cases cannot supply training rewards.
    if (
        spec["case"] != case
        or spec["patch_sha256"] != patch_sha256
        or Path(spec["patch"]) != folder / "patch.safetensors"
        or any(score[k] != v for k, v in recalculated.items())
        or any(report[k] != v for k, v in score.items())
    ):
        raise ValueError("Independent score disagrees with the frozen intervention or evidence")


def _controls(case):
    report = _checked(CONTROLS / "controls.json", CONTROLS_SHA256)
    if case["split"] != "development" or case["id"] != CASE_ID or fingerprint(case) != report["case_sha256"]:
        raise ValueError("Expected the original Gemma development case")
    return report


def _control_choices(fractions, candidates):
    """Reconstruct the original public selection before reading independent outcomes."""
    if (
        not isinstance(fractions, list)
        or not fractions
        or any(type(f) not in (int, float) or not 0 < f < 1 for f in fractions)
        or len(set(fractions)) != len(fractions)
        or len(candidates) != len(fractions) + 2
    ):
        raise ValueError("Invalid registered control fractions")
    for i, fraction in enumerate((0.0, 1.0, *fractions)):
        row = candidates[i]
        if (
            type(row["index"]) is not int
            or row["index"] != i
            or type(row["reference_fraction"]) not in (int, float)
            or row["reference_fraction"] != fraction
        ):
            raise ValueError("Public controls differ from the registered fractions or order")
        path = CONTROLS / f"candidate-{i}/public.json"
        if path.is_symlink() or digest(path) != row["public_sha256"]:
            raise ValueError("Public control evidence changed")
        rank = comparison._rank(row["outcome"], fraction)
        if fingerprint(row.get("rank")) != fingerprint(rank):
            raise ValueError("Public control rank disagrees with the recorded outcome")
    best = max(candidates[2:], key=lambda row: row["rank"])
    return {"unchanged": 0, "rollback": 1, "blend": best["index"]}


def verified_controls(case):
    """Verify the archived Gemma controls, including every public blend candidate."""
    report = _controls(case)
    selection = _checked(CONTROLS / "selection.json", report["selection_sha256"])
    registration = read_json(CONTROLS / "registration.json")
    if (
        registration["case"] != case
        or registration["source_sha256"] != digest(comparison.__file__)
        or registration["qualification_sha256"] != report["qualification_sha256"]
        or selection["qualification_sha256"] != report["qualification_sha256"]
        or selection["case_sha256"] != report["case_sha256"]
    ):
        raise ValueError("Conventional control registration changed")
    choices = _control_choices(registration.get("fractions"), selection["public"])
    if (
        fingerprint(selection["choices"]) != fingerprint(choices)
        or report["results"].keys() != choices.keys()
    ):
        raise ValueError("Control selection disagrees with the public ranking")
    arms = {}
    for method, i in choices.items():
        row, result = selection["public"][i], report["results"][method]
        if row["reference_fraction"] != result["reference_fraction"]:
            raise ValueError("Control selection changed")
        # Calibration tensors were disposable. The original measurements bind their hashes.
        _measurement(case, CONTROLS / f"candidate-{i}", result, row["patch_sha256"])
        arms[method] = {k: result[k] for k in ("reference_fraction", "success", "status", "objective")}
    public = [
        dict(
            reference_fraction=row["reference_fraction"],
            objective=row["outcome"]["objective"],
            success=row["outcome"]["success"],
        )
        for row in selection["public"]
    ]
    return dict(
        public_candidates=public,
        controls_sha256=CONTROLS_SHA256,
        selection_sha256=report["selection_sha256"],
        qualification_sha256=report["qualification_sha256"],
        wall_seconds=report["wall_seconds"],
        arms=arms,
    )


def _workflow(session, grade):
    writes = sum(
        action["action"] == "write"
        and observation.get("status") == "saved"
        and observation["path"].endswith(".py")
        for turn in session["turns"]
        if turn["actions"]
        for action, observation in zip(turn["actions"], turn["observations"], strict=True)
    )
    commands = [c for c in session["commands"] if c["status"] == "ok"]
    return dict(
        python_writes=writes,
        successful_commands=len(commands),
        successful_script_runs=sum("script" in c for c in commands),
        tests=len(session["tests"]),
        valid_tests=sum(t["valid"] is True for t in session["tests"]),
        submitted=grade["submitted"],
        replayed=grade["replayed"],
        independent_success=grade["success"],
        status=grade["status"],
        termination=grade["termination"],
        reason=grade.get("reason"),
        objective=grade.get("objective"),
    )


def _replay_error(case, original, validation, replay):
    """Recheck the outcome without running an investigator's program."""
    if replay["patch"] is None:
        return "replay_execution_failed"
    receipt = flow.relative_file(original.parent, "replay/work/_submission.json")
    patch = flow.relative_file(receipt.parent, read_json(receipt)["patch"])
    if (
        replay["execution"]["status"] != "ok"
        or str(patch) != replay["patch"]
        or digest(patch) != replay["patch_sha256"]
    ):
        raise ValueError("Changed replay patch or submission")
    if replay["patch_sha256"] == validation["sha256"] and patch.suffix == ".safetensors":
        return None

    # A different tensor order in the file need not mean different weights.
    from safetensors import SafetensorError

    from quiblet.checkpoint_screen import tensor_digest
    from quiblet.research_case import validate_patch

    try:
        result = validate_patch(Path(case["directory"]) / "bundle", patch)
    except (ValueError, SafetensorError):
        return "invalid_replay_patch"
    names = validation["names"]
    if result["names"] != names or any(tensor_digest(original, k) != tensor_digest(patch, k) for k in names):
        return "replay_weights_differ"
    return None


def _verify_replay(case, output, session, grade):
    selected = session["selection"]
    test = session["tests"][selected["test"]]
    original = output / "patch.safetensors"
    files = {k: v for k, v in selected["files"].items() if k.endswith(".py")}
    if not selected["strategy"].endswith(".py"):
        # The grader rejects a non-Python entry point before freezing a patch.
        if (
            grade["replayed"]
            or grade.get("reason") != "missing_python_strategy"
            or original.exists()
            or (output / "replay.json").exists()
            or flow.tree_identity(output / "program") != files
        ):
            raise ValueError("Inconsistent non-Python submission")
        return
    expected = dict(
        test=selected["test"],
        strategy=selected["strategy"],
        files=files,
        patch=str(original),
        patch_sha256=grade["patch_sha256"],
        validation=test["validation"],
    )
    try:
        replay = read_json(flow.relative_file(output, "replay.json"))
        execution = read_json(flow.relative_file(output, "replay/execution/execution.json"))
        if (
            read_json(flow.relative_file(output, "freeze.json")) != expected
            or (output / "program").is_symlink()
            or flow.tree_identity(output / "program") != files
            or original.is_symlink()
            or digest(original) != test["validation"]["sha256"]
            or test["validation"]["sha256"] != grade["patch_sha256"]
            or replay["execution"] != execution
            or execution.get("supervision")
            or execution_failed(execution)
        ):
            raise ValueError("Mismatched frozen submission or execution")
        error = _replay_error(case, original, test["validation"], replay)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError("Missing or changed independent replay evidence") from exc
    if (
        grade["replayed"] != (error is None)
        or (error and grade.get("reason") != error)
        or (not error and grade["empty_patch"] != test["validation"]["empty"])
    ):
        raise ValueError("Independent replay outcome differs from the grade")


def _attempt(root, plan, name, policy, grade):
    """Bind the host's already audited attempt to this arm, registration and start."""
    reg = read_json(root / "registration.json")
    (case,) = [e for e in plan["cases"]["cases"] if e["split"] == "development"]
    folder = root / "jobs" / ("frozen" if name == "base" else "compare") / name
    expected = dict(
        state=fingerprint({"case": fingerprint(case), "study": fingerprint(reg), "start": 0}),
        case_sha256=fingerprint(case),
        split="development",
        actor="student",
        policy=policy,
        capture=False,
        start_turn=0,
        prefix_seed=None,
        assisted=False,
        arm_seed=SEED,
        deadline=reg["epoch"] + plan["wall_seconds"],
        max_turns=plan["max_turns"],
        wall_seconds=plan["wall_seconds"],
    )
    attempt = journal._committed(folder, fingerprint([expected, None, False]))
    directory = folder / "session"
    output = folder / "grade"
    session = _checked(directory / "session.json", grade["session_sha256"])
    if (
        grade["case_id"] != CASE_ID
        or grade["split"] != "development"
        or grade["qualification_sha256"] != _controls(case)["qualification_sha256"]
        or grade["qualification_sha256"] != session["screen_qualification_sha256"]
        or (plan["max_turns"], plan["wall_seconds"]) != (12, 7200)
        or plan != reg["plan"]
        or session["sources"] != reg["sources"]
        or plan["config"] != read_json(root / "config.json")
        or not plan["config"]["learning_offline"]
        or policy["base"] != reg["base"]["sha256"]
        or (name == "base" and policy != reg["base"])
        or session["learning"] != expected
        or session["private_sha256"] != case["private_sha256"]
        or not grade["student_only"]
        or grade["assisted"]
        or grade["eligible_for_rl"]
        or grade["reward"] is not None
        or grade["status"] == "infra_error"
        or grade["case_sha256"] != fingerprint(case)
        or grade["panel_sha256"] != case["panel_sha256"]
        or grade["actor"] != "student"
        or any(grade[k] != v for k, v in assessment._attribution(session).items())
        or any(
            record.get(key, 0) != 0
            for record in (session, grade, *session["generations"])
            for key in ("paid_usd", "paid_eur")
        )
        or attempt["directory"] != str(directory)
        or attempt["grade"] != grade
        or _checked(output / "assessment.json", attempt["grade_sha256"]) != grade
    ):
        raise ValueError(f"Unmatched or assisted development attempt for {name}")
    if (
        not session["turns"]
        or grade["turns"] != len(session["turns"])
        or grade["turns"] > plan["max_turns"]
        or grade["turns"] != len(session["generations"])
        or grade["seed"] != session["seed"]
        or any(
            g["sampling_seed"] != flow.turn_sampling_seed(SEED, i)
            for i, g in enumerate(session["generations"])
        )
        or grade["output_tokens"]
        != sum(g.get("recorded_generation_tokens", 0) for g in session["generations"])
        or grade["investigation_seconds"] != session["wall_seconds"]
        or grade["tests"] != len(session["tests"])
        or grade["termination"] != session["termination"]
        or grade["config_sha256"] != session["config_sha256"]
        or grade["config_sha256"] != digest(root / "config.json")
        or grade["sources_sha256"] != fingerprint(reg["sources"])
        or grade["model_sha256"] != policy["base"]
        or session["model_manifest_sha256"] != policy["base"]
        or grade["first_prompt_sha256"] != session["turns"][0]["prompt_tokens_sha256"]
        or grade["first_prompt_sha256"] != fingerprint(read_json(directory / "turn-000/prompt-tokens.json"))
    ):
        raise ValueError(f"Changed evaluation inputs or workflow for {name}")
    selected = session["selection"]
    if (
        grade["submitted"] != (selected is not None)
        or grade["replayed"]
        and not grade["submitted"]
        or session["phase"] != ("finished" if selected is not None else "stopped")
        or (session["termination"] == "model_finish") != grade["submitted"]
    ):
        raise ValueError("Submission and replay disagree")
    if selected is not None:
        if (
            flow.select_test(session["tests"], grade["test"]) != selected
            or selected["patch_sha256"] != grade["patch_sha256"]
        ):
            raise ValueError("Selected program or patch changed")
        _verify_replay(case, output, session, grade)
    if grade["replayed"]:
        _measurement(case, output, grade, grade["patch_sha256"])
    elif grade["status"] != "failed" or grade["success"]:
        raise ValueError("A repair requires independent replay")
    return _workflow(session, grade)


def verify_frozen(root, plan, results):
    """Fail before any update if the new baseline cannot be used."""
    frozen = results["frozen"]
    if frozen["aliases"] or set(frozen["grades"]) != {"base"}:
        raise ValueError("Expected a fresh base-only evaluation")
    return _attempt(Path(root).resolve(), plan, "base", results["base"]["policy"], frozen["grades"]["base"])


def verify_evaluation(root, plan, results):
    """Return one paired development comparison. Never treat missing policies as failures."""
    paired = results["compare"]
    if paired["aliases"] or set(paired["grades"]) != {"base", *ARMS}:
        raise ValueError("Missing or identical policies cannot supply a three-arm comparison")
    grades = paired["grades"]
    if paired["baseline"] != "frozen" or grades["base"] != results["frozen"]["grades"]["base"]:
        raise ValueError("Baseline changed after training")
    arms = {"base": verify_frozen(root, plan, results)}
    for name in ARMS:
        arms[name] = _attempt(Path(root).resolve(), plan, name, results[name]["policy"], grades[name])
    comparison_report = compare_attempts({name: [grade] for name, grade in grades.items()}, baseline="base")
    if comparison_report != paired["comparison"]:
        raise ValueError("Recomputed comparison differs from the study")
    return dict(case=CASE_ID, seed=SEED, arms=arms, comparison=comparison_report)
