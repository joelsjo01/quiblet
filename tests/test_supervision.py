"""Cancellation is tested against actual hung children, without loading models."""

import hashlib
import json
import os
import platform
import shutil
import signal
import threading
import time
from pathlib import Path

import pytest

from quiblet import research_workspace as workspace
from quiblet.supervision import CycleDetector, ExecutionControl, canonical_action

requires_seatbelt = pytest.mark.skipif(
    platform.system() != "Darwin" or not shutil.which("sandbox-exec"), reason="macOS Seatbelt integration"
)


def test_stop_is_persistent_and_operation_interrupt_is_consumed_once(tmp_path):
    stop, interrupt = tmp_path / "STOP", tmp_path / "INTERRUPT"
    control = ExecutionControl(stop_path=stop, interrupt_path=interrupt)
    assert control.poll() is None
    interrupt.write_text("non-updating loop; retain observations")
    event = control.poll()
    assert event["reason"] == "host_interrupt" and event["scope"] == "operation"
    assert not interrupt.exists()
    assert Path(event["receipt_path"]).read_text() == "non-updating loop; retain observations"
    assert event["request_sha256"] == hashlib.sha256(Path(event["receipt_path"]).read_bytes()).hexdigest()
    assert control.poll() is None
    stop.write_text("end the session")
    interrupt.write_text("another operation")
    assert control.poll()["reason"] == control.poll()["reason"] == "host_stop"
    assert stop.is_file() and interrupt.is_file()


def test_deadline_is_monotonic_and_is_not_inferred_from_silence(monkeypatch):
    clocks = {"wall": 1000.0, "mono": 20.0}
    monkeypatch.setattr(time, "time", lambda: clocks["wall"])
    monkeypatch.setattr(time, "monotonic", lambda: clocks["mono"])
    bounded = ExecutionControl(deadline_unix_seconds=1010.0)
    unbounded = ExecutionControl()
    clocks.update(wall=500.0, mono=29.0)
    assert bounded.poll() is None
    clocks["mono"] = 30.0
    assert bounded.poll()["reason"] == "session_deadline"
    assert unbounded.poll() is None


def test_control_paths_must_not_be_writable_by_the_model(tmp_path):
    control = ExecutionControl(stop_path=tmp_path / "workspace/STOP")
    with pytest.raises(ValueError, match="outside"):
        control.outside(tmp_path / "workspace")
    with pytest.raises(ValueError):
        ExecutionControl(stop_path=tmp_path / "STOP", interrupt_path=tmp_path / "STOP")
    with pytest.raises(ValueError):
        ExecutionControl(deadline_unix_seconds=float("nan"))


def test_repeated_long_cycle_is_detected_with_its_evidence():
    detector = CycleDetector(max_period=4, min_repeats=3)
    for i in range(5):
        assert detector.observe({"action": "read", "path": str(i % 2)}, {"result": i % 2}, {}) is None
    result = detector.observe({"action": "read", "path": "1"}, {"result": 1}, {})
    assert result["period_actions"] == 2 and result["repeats"] == 3
    assert result["start_action"] == 0 and result["end_action_exclusive"] == 6


def test_changed_work_or_observation_breaks_cycle_and_formatting_does_not():
    a = {"action": "python", "code": "x=1\nprint(x)"}
    b = {"action": "python", "code": "# commentary\nx = 1\nprint(x)\n"}
    assert canonical_action(a) == canonical_action(b)
    detector = CycleDetector(max_period=2, min_repeats=3)
    for i in range(10):
        assert detector.observe(a, {"measurement": i}, {}) is None
    for i in range(10):
        assert detector.observe(a, {"measurement": 0}, {"tool.py": str(i)}) is None
    detector = CycleDetector(max_period=2, min_repeats=3)
    assert detector.observe(a, {"measurement": 0}, {}) is None
    assert detector.observe(b, {"measurement": 0}, {}) is None
    assert detector.observe(a, {"measurement": 0}, {})["period_actions"] == 1


def request_when_running(receipt, request, reason, *, marker=None):
    def request_control():
        expires = time.monotonic() + 5
        while time.monotonic() < expires:
            try:
                state = json.loads(receipt.read_text())
            except (OSError, json.JSONDecodeError):
                state = {}
            if state.get("status") == "running" and (marker is None or marker.exists()):
                request.write_text(reason)
                return
            time.sleep(0.01)

    thread = threading.Thread(target=request_control, daemon=True)
    thread.start()
    return thread


@requires_seatbelt
@pytest.mark.parametrize("code", ["while True: pass", "import time; time.sleep(1000)"])
def test_interrupt_kills_hung_tool_and_next_command_can_recover(tmp_path, code):
    run, interrupt = tmp_path / "run", tmp_path / "INTERRUPT"
    control = ExecutionControl(interrupt_path=interrupt)
    sender = request_when_running(
        run / "execution.json", interrupt, "cancel only this calculation", marker=tmp_path / "workspace/READY"
    )
    started = time.monotonic()
    result = workspace.execute(
        "from pathlib import Path\nPath('READY').write_text('started')\n" + code,
        tmp_path / "workspace",
        readonly=[],
        output=run,
        seconds=5,
        control=control,
    )
    sender.join(timeout=1)
    assert result["status"] == "host_interrupt", result
    assert result["returncode"] == -signal.SIGKILL
    assert result["supervision"]["scope"] == "operation"
    assert time.monotonic() - started < 3
    assert result["output_complete"] is True
    with pytest.raises(ProcessLookupError):
        os.kill(result["pid"], 0)
    next_result = workspace.execute(
        "print('revised experiment')",
        tmp_path / "workspace",
        readonly=[],
        output=tmp_path / "revised",
        control=control,
    )
    assert next_result["status"] == "ok"
    assert Path(next_result["stdout"]["path"]).read_text().strip() == "revised experiment"


@requires_seatbelt
def test_stop_while_tool_waits_and_shared_session_deadline_prevent_forever_runs(tmp_path):
    run, stop = tmp_path / "run", tmp_path / "STOP"
    control = ExecutionControl(stop_path=stop)
    sender = request_when_running(
        run / "execution.json", stop, "stop the whole investigation", marker=tmp_path / "workspace/READY"
    )
    result = workspace.execute(
        "from pathlib import Path\nPath('READY').write_text('started')\nimport time; time.sleep(1000)",
        tmp_path / "workspace",
        readonly=[],
        output=run,
        seconds=5,
        control=control,
    )
    sender.join(timeout=1)
    assert result["status"] == "host_stop" and result["supervision"]["scope"] == "session"
    refused = workspace.execute(
        "raise AssertionError('must not run')",
        tmp_path / "workspace",
        readonly=[],
        output=tmp_path / "refused",
        control=control,
    )
    assert refused["status"] == "host_stop" and "pid" not in refused
    deadline = ExecutionControl(deadline_unix_seconds=time.time() + 0.5)
    result = workspace.execute(
        "while True: pass",
        tmp_path / "workspace",
        readonly=[],
        output=tmp_path / "deadline",
        control=deadline,
    )
    assert result["status"] == "session_deadline"
    assert result["supervision"]["scope"] == "session"


def test_host_can_cancel_even_a_hung_interpreter_probe(tmp_path):
    if platform.system() != "Darwin":
        pytest.skip("Uses the local macOS runtime probe")
    launcher = tmp_path / "hung-python"
    launcher.write_text("#!/bin/sh\nexec /bin/sleep 1000\n")
    launcher.chmod(0o700)
    control = ExecutionControl(deadline_unix_seconds=time.time() + 0.15)
    result = workspace.execute(
        "pass",
        tmp_path / "workspace",
        readonly=[],
        output=tmp_path / "run",
        interpreter=launcher,
        control=control,
    )
    assert result["status"] == "session_deadline"
    assert result["wall_seconds"] < 2
    assert result["output_complete"] is True
