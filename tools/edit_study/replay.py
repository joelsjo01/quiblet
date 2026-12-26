"""Recheck a frozen submission and its independent replay without executing the program."""

from pathlib import Path

from quiblet import research_investigator as flow
from quiblet.cases import digest, read_json
from quiblet.learning.failures import execution_failed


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


def verify_replay(case, output, session, grade):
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
