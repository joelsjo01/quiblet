"""Separate student mistakes and declared limits from failures of the host."""

from pathlib import Path

from ..cases import digest, read_json


def execution_failed(execution):
    """True for an unreliable worker, including a failed sandbox launch in a pipeline."""
    if execution.get("status") not in {"ok", "execution_error", "memory_exceeded", "timeout"}:
        return True
    # macOS sandbox-exec reports EX_OSERR on setup failure. A program can
    # also exit with that number, so check the executor's diagnostic too.
    if execution.get("returncode") == 71 or 71 in execution.get("stage_returncodes", ()):
        with Path(execution["stderr"]["path"]).open("rb") as stream:
            return b"sandbox-exec: sandbox_apply:" in stream.read(4096)
    return False


def _cancelled(worker):
    # Supervision handles these separately. A broken monitor is still an error.
    reason = (worker.get("supervision") or {}).get("reason")
    return reason in {"host_stop", "host_interrupt", "session_deadline"} and worker.get("status") in (
        reason,
        "error",
    )


def _benchmark_failed(record, row):
    """Audit the rejected calls which have no accepted score in the team audit."""
    from ..team_audit import _file, _workspace_path

    observation = row["observations"][0]
    if observation.get("type") != "action_error" and observation.get("status") != "not_executed":
        return False
    session = Path(row["protocol"]).parent
    folder = session / "benchmarks" / str(row["turn"])
    message = observation.get("error", "")
    if not folder.exists():
        # Path, suffix and argument checks can reject the request before
        # dispatch. A missing worker receipt must not hide a host failure.
        return message.startswith(
            (
                "ValueError: Public benchmark failed:",
                "ValueError: The host ",
                "FileExistsError: A public benchmark record ",
            )
        )
    process = read_json(_file(session, folder / "result.process.json"))
    if _cancelled(process):
        return (
            observation.get("status") != "not_executed"
            or observation.get("reason") != process["supervision"]["reason"]
        )
    if process["status"] != "error" or process.get("returncode") != 1 or (folder / "result.json").exists():
        return True
    error = read_json(_file(session, folder / "error.json"))
    if error.get("invalid_input") is not True:
        return True
    action = dict(row["actions"][0])
    origin = record.get("branch_origin")
    root = Path(origin["directory"]) if origin and row["turn"] < origin["turns"] else session
    action["patch"] = _workspace_path(root / "workspace", action["patch"])
    action.pop("method", None)
    log = _file(session, folder / "result.log")
    return (
        message != "ValueError: Public benchmark failed: " + error["message"]
        or process["log"] != str(log)
        or process["log_sha256"] != digest(log)
        or read_json(_file(session, folder / "request.json")) != action
    )


def require_healthy_workers(record):
    """Reject contaminated attempts before branching, grading or training."""
    for command in record["commands"]:
        if not _cancelled(command) and execution_failed(command):
            raise RuntimeError("Command worker failed")
    for test in record["tests"]:
        execution = test["execution"]
        if not _cancelled(execution) and execution_failed(execution):
            raise RuntimeError("Strategy worker failed")
        check = test.get("development_process")
        if check is not None and not _cancelled(check) and check.get("status") != "ok":
            raise RuntimeError("Public testing worker failed")
    for generation in record["generations"]:
        if not _cancelled(generation) and generation.get("status") not in ("response_ready", "generated"):
            raise RuntimeError("Generation worker failed")
    for row in record.get("turns", ()):
        if row["actions"] and row["actions"][0]["action"] == "benchmark":
            try:
                if _benchmark_failed(record, row):
                    raise RuntimeError("Public benchmark worker failed")
            except (OSError, KeyError, TypeError, ValueError) as error:
                raise RuntimeError("Public benchmark worker receipt missing or invalid") from error
