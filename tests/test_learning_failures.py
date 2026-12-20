"""Host failure, cancellation and branch state must remain distinct from student errors."""

import os
from pathlib import Path

import pytest

from quiblet import investigator as gen
from quiblet.learning import branches
from quiblet.learning.failures import execution_failed, require_healthy_workers
from quiblet.learning.rollout import Episode
from quiblet.supervision import fingerprint


@pytest.mark.parametrize("status", ["ok", "execution_error", "memory_exceeded", "timeout"])
def test_program_outcomes_are_not_host_failures(status):
    worker = {"status": status}
    assert not execution_failed(worker)
    require_healthy_workers(
        {
            "commands": [worker],
            "tests": [{"execution": worker}],
            "generations": [{"status": "generated", "finish_reason": "length"}],
        }
    )


def test_sandbox_denial_even_in_a_pipeline_but_not_ordinary_exit_71(tmp_path):
    stderr = tmp_path / "stderr.txt"
    worker = {"status": "execution_error", "returncode": 71, "stderr": {"path": str(stderr)}}
    stderr.write_text("Program exited with an error")
    assert not execution_failed(worker)
    stderr.write_text("sandbox-exec: sandbox_apply: Operation not permitted\n")
    assert execution_failed(worker)
    pipeline = {**worker, "returncode": 1, "stage_returncodes": [71, 1]}
    with pytest.raises(RuntimeError, match="Command worker"):
        require_healthy_workers({"commands": [pipeline], "tests": [], "generations": []})


@pytest.mark.parametrize("status", ["sandbox_unavailable", "executor_error", "monitor_failed", "unknown"])
def test_bad_command_aborts_before_next_teacher_turn(status):
    episode = Episode.__new__(Episode)
    episode.record = {
        "phase": "developing",
        "commands": [{"status": status}, {"status": "ok"}],
        "tests": [],
        "generations": [{"status": "response_ready"}],
    }
    with pytest.raises(RuntimeError, match="Command worker"):
        episode.after_turn()


def test_invalid_public_test_executors_and_deadlines():
    record = {"commands": [], "tests": [{"execution": {"status": "monitor_failed"}}], "generations": []}
    with pytest.raises(RuntimeError, match="Strategy worker"):
        require_healthy_workers(record)
    check = {"status": "error"}
    record["tests"] = [{"execution": {"status": "ok"}, "development_process": check}]
    with pytest.raises(RuntimeError, match="Public testing worker"):
        require_healthy_workers(record)
    deadline = {"reason": "session_deadline"}
    check.update(status="session_deadline", supervision=deadline)
    record["generations"] = [{"status": "error", "supervision": deadline}]
    require_healthy_workers(record)
    record["generations"] = [{"status": "error", "supervision": {"reason": "supervision_monitor_failure"}}]
    with pytest.raises(RuntimeError, match="Generation worker"):
        require_healthy_workers(record)


@pytest.mark.parametrize("status", ["monitor_failed", "host_process_error", "memory_exceeded", "error", "ok"])
def test_failed_benchmark_cannot_be_credited_as_an_action_error(tmp_path, status):
    row = {
        "turn": 0,
        "protocol": str(tmp_path / "protocol-000.json"),
        "actions": [{"action": "benchmark", "patch": "fix.safetensors"}],
        "observations": [
            {"type": "action_error", "error": "ValueError: Public benchmark failed: worker exited"}
        ],
    }
    record = {"commands": [], "tests": [], "generations": [], "turns": [row]}
    receipt = tmp_path / "benchmarks/0/result.process.json"
    receipt.parent.mkdir(parents=True)
    gen.write(receipt, {"status": status, "returncode": 1})
    with pytest.raises(RuntimeError, match="Public benchmark worker"):
        require_healthy_workers(record)
    gen.write(receipt, {"status": "session_deadline", "supervision": {"reason": "session_deadline"}})
    row["observations"] = [{"status": "not_executed", "reason": "session_deadline"}]
    require_healthy_workers(record)


@pytest.mark.parametrize(
    ("problem", "invalid_input"),
    [
        ("ids must contain unique question IDs from this public split", True),
        ("No public verify questions for behavior 'unknown'", False),
        ("Patch parameter shape differs: x", True),
        ("Public baseline answers were not prepared for this case and split", False),
        ("Changed research input: private/path", False),
    ],
)
def test_benchmark_receipt_credits_only_verified_input_errors(tmp_path, monkeypatch, problem, invalid_input):
    from quiblet import public_patch

    def reject(*args, **kwargs):
        if invalid_input:
            raise public_patch.InvalidBenchmarkInput(problem)
        raise ValueError(problem)

    folder = tmp_path / "benchmarks/3"
    folder.mkdir(parents=True)
    request = {"action": "benchmark", "patch": "fix.safetensors", "ids": ["missing"]}
    gen.write(folder / "request.json", request)
    monkeypatch.setenv("WORKSPACE_DIR", str(tmp_path))
    monkeypatch.setattr(public_patch, "_measure", reject)
    with pytest.raises(ValueError):
        public_patch._worker(tmp_path / "case", tmp_path / "workspace", folder)
    error = gen.read(folder / "error.json")
    assert error["invalid_input"] is invalid_input
    log = folder / "result.log"
    log.write_text("worker traceback")
    gen.write(
        folder / "result.process.json",
        {"status": "error", "returncode": 1, "log": str(log), "log_sha256": gen.sha(log)},
    )
    row = {
        "turn": 3,
        "protocol": str(tmp_path / "protocol-003.json"),
        "actions": [request],
        "observations": [
            {"type": "action_error", "error": "ValueError: Public benchmark failed: " + error["message"]}
        ],
    }
    record = {"commands": [], "tests": [], "generations": [], "turns": [row]}
    if invalid_input:
        require_healthy_workers(record)
        log.write_text("modified")
    else:
        assert problem not in error["message"]
    with pytest.raises(RuntimeError, match="Public benchmark worker"):
        require_healthy_workers(record)


def test_branch_preserves_modes_empty_directories_and_independent_files(tmp_path, monkeypatch):
    session = tmp_path / "session"
    for folder in ("workspace/empty", "public-scores", "artifacts"):
        (session / folder).mkdir(parents=True)
    script = session / "workspace/run.py"
    script.write_text("print(1)")
    script.chmod(0o700)
    case = {"id": "test"}
    config = tmp_path / "config.json"
    gen.write(config, {})
    record = {
        "phase": "stopped",
        "termination": "turn_limit",
        "interruptions": [],
        "research": [],
        "commands": [],
        "tests": [],
        "selection": None,
        "config_sha256": gen.sha(config),
        "active_wall_seconds": 1.0,
        "learning": {
            "case_sha256": fingerprint(case),
            "actor": "student",
            "split": "train",
            "assisted": False,
            "start_turn": 0,
            "wall_seconds": 20,
            "arm_seed": 1,
            "deadline": 30,
        },
        "turns": [
            {
                "protocol": str(session / "protocol"),
                "generation": str(session / "generation"),
                "actions": [{"action": "scores"}],
            }
        ],
        "generations": [{"status": "response_ready", "finish_reason": "stop"}],
        "recoveries": [],
    }
    gen.write(session / "session.json", record)
    # This unit isolates file restoration. test_study runs the full session audit.
    monkeypatch.setattr(branches, "verify_session", lambda p: gen.read(Path(p) / "session.json"))
    state = branches.seal(session)
    gen.write(tmp_path / "pause.json", branches.mutable_state(session))
    copy = tmp_path / "copy"
    branches.restore(state, copy, case, config)
    assert (copy / "workspace/empty").is_dir()
    copied = copy / "workspace/run.py"
    assert copied.stat().st_mode == script.stat().st_mode
    copied.write_text("changed")
    assert script.read_text() == "print(1)"
    branches.verify_pause(session)
    script.chmod(0o600)
    with pytest.raises(ValueError, match="Paused"):
        branches.verify_pause(session)
    script.chmod(0o700)
    (session / "workspace/new").mkdir()
    with pytest.raises(ValueError, match="origin"):
        branches.restore(state, tmp_path / "other", case, config)
    os.link(script, session / "workspace/alias")
    with pytest.raises(ValueError, match="link"):
        branches.mutable_state(session)
    record["commands"] = [{"status": "executor_error"}]
    gen.write(session / "session.json", record)
    with pytest.raises(RuntimeError, match="Command worker"):
        branches.seal(session)
