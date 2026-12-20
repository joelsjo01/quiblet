"""Check host cancellation, cost accounting and evidence without running models or network calls."""

import json
import signal
from types import SimpleNamespace

import pytest

from quiblet import (
    investigator as gen,
    overnight,
    public_research,
    research_investigator,
    team_audit,
    web_workspace,
)
from quiblet.cases import read_json, write_json
from quiblet.supervision import ExecutionControl, canonical_action


@pytest.mark.parametrize("reason", ["host_stop", "host_interrupt", "session_deadline"])
def test_cancel_before_dispatch_keeps_receipt_without_starting_child(tmp_path, monkeypatch, reason):
    stop, interrupt = tmp_path / "STOP", tmp_path / "INTERRUPT"
    if reason != "session_deadline":
        (stop if reason == "host_stop" else interrupt).write_text("finish here")
    control = ExecutionControl(
        stop_path=stop,
        interrupt_path=interrupt,
        deadline_unix_seconds=0 if reason == "session_deadline" else None,
    )
    monkeypatch.setattr(research_investigator.subprocess, "Popen", lambda *a, **k: pytest.fail("launched"))
    result = research_investigator.controlled_process(["unused"], tmp_path / "grade.json", control=control)
    assert result["status"] == result["supervision"]["reason"] == reason
    assert result["returncode"] is None and not interrupt.exists()
    assert result == read_json(tmp_path / "grade.process.json")
    assert result["log_sha256"] == gen.sha(tmp_path / "grade.log")


def test_invalid_stop_marker_never_silently_continues(tmp_path):
    stop = tmp_path / "STOP"
    stop.symlink_to(tmp_path / "missing")
    with pytest.raises(ValueError, match="ordinary host file"):
        ExecutionControl(stop_path=stop).poll()


def test_deep_python_expression_uses_text_for_cycle_evidence():
    action = dict(action="python", code="x = " + "+".join(["1"] * 4000))
    assert canonical_action(action) == action


def test_handoff_does_not_clear_stop_and_start_independent_check(tmp_path, monkeypatch):
    monkeypatch.setattr(overnight, "ROOT", tmp_path)
    monkeypatch.setattr(overnight, "preflight", lambda *a, **k: (read_json(overnight.COLD_CONFIG), {}))

    def finish(config, model, primary, session, **kwargs):
        write_json(session / "session.json", {"phase": "finished", "selection": {"test": 0}})
        (session / "STOP").write_text("stop now")

    monkeypatch.setattr(overnight.team, "run_team", finish)
    monkeypatch.setattr(overnight.evaluation, "_case_identity", lambda *a: pytest.fail("started evaluation"))
    result = overnight.run(overnight.COLD_CONFIG, tmp_path, tmp_path / "cases", tmp_path / "run")
    assert result["evaluation"]["phase"] == "interrupted"
    assert result["evaluation"]["supervision"]["reason"] == "host_stop"
    assert read_json(tmp_path / "run/summary.json") == result


def test_only_an_interrupted_final_token_may_be_incomplete(tmp_path):
    path = tmp_path / "tokens.jsonl"
    path.write_text('{"token":4}\n{"token":')
    assert list(gen.recorded_tokens(path, interrupted=True)) == [4]
    with pytest.raises(ValueError):
        list(gen.recorded_tokens(path, interrupted=False))
    path.write_text('{"token":4}\n{"token":\n{"token":5}\n')
    with pytest.raises(ValueError):
        list(gen.recorded_tokens(path, interrupted=True))


def test_monitor_start_failure_still_reaps_the_generation_worker(generation, monkeypatch):
    def failed_start(thread):
        raise RuntimeError("no threads left")

    monkeypatch.setattr(gen.threading.Thread, "start", failed_start)
    result = generation.run(control=ExecutionControl())
    assert result["status"] == "error" and "no threads left" in result["error"]
    assert generation.child.kills == [signal.SIGKILL] and generation.child.waits == 1


def test_inconsistent_token_log_rejects_complete_response(generation, monkeypatch):
    def completed(*args, **kwargs):
        (generation.output / "tokens.jsonl").write_text('{"token":4}\n')
        gen.write(generation.output / "response-tokens.json", [5])
        generation.child.returncode = 0
        return SimpleNamespace(returncode=0, stdout="1")

    monkeypatch.setattr(gen.subprocess, "run", completed)
    result = generation.run()
    assert result["status"] == "error" and "Token log disagrees" in result["error"]


def test_session_and_teacher_costs_must_balance():
    call = dict(teacher=dict(paid_usd=0.01, paid_eur=0.02), paid_usd=0.01)
    record = dict(generations=[dict(paid_usd=0), call], paid_usd=0.01, paid_eur=0.02)
    team_audit._verify_costs(record)
    with pytest.raises(ValueError, match="Session costs"):
        team_audit._verify_costs(dict(record, paid_eur=0))
    call["paid_usd"] = 0
    with pytest.raises(ValueError, match="teacher receipt"):
        team_audit._verify_costs(record)


@pytest.mark.parametrize("receipt", [{}, {"paid_usd": 0}, {"paid_eur": 0}, None])
def test_missing_teacher_charge_is_not_a_measured_zero(receipt):
    with pytest.raises(ValueError, match="Incomplete teacher receipt"):
        team_audit._verify_costs(dict(generations=[dict(teacher=receipt, paid_usd=0)], paid_usd=0))


def test_local_generation_and_explicitly_free_teacher_balance():
    calls = [dict(paid_usd=0), dict(teacher=dict(paid_usd=0, paid_eur=0), paid_usd=0)]
    team_audit._verify_costs(dict(generations=calls, paid_usd=0))


def test_raw_generation_audit_preserves_line_endings(tmp_path, monkeypatch):
    raw = "<think>\r\nplan\r\n</think>\n\nmalformed tool call"
    (tmp_path / "raw-response.txt").write_bytes(raw.encode())

    def extract(content, *args, **kwargs):
        assert content == raw
        return "malformed tool call", "plan"

    monkeypatch.setattr(gen, "extract_native_response", extract)
    receipt = dict(
        finish_reason="stop",
        status="response_ready",
        raw_sha256=gen.sha(tmp_path / "raw-response.txt"),
        final_response="malformed tool call",
        reasoning_content="plan",
    )
    feedback = dict(type="action_error")
    row = dict(turn=0, actions=[], observations=[feedback])
    messages = [
        dict(role="assistant", content="malformed tool call", reasoning_content="plan"),
        dict(role="user", content=json.dumps(feedback)),
    ]
    assert (
        team_audit._response(tmp_path, receipt, row, dict(messages=messages), [], dict(enable_thinking=True))
        == messages
    )


@pytest.mark.parametrize("timeout", [False, True])
def test_http_short_read_or_timer_shutdown_cannot_look_like_success(monkeypatch, timeout):
    http = public_research
    peer = "93.184.216.34"
    socket = SimpleNamespace(
        close=lambda: None,
        do_handshake=lambda: None,
        shutdown=lambda how: None,
        getpeername=lambda: (peer, 443),
    )
    response = SimpleNamespace(
        status=200, read=lambda n: b"cut", getheaders=lambda: [] if timeout else [("content-length", "7")]
    )
    conn = SimpleNamespace(request=lambda *a, **k: None, getresponse=lambda: response, close=lambda: None)
    monkeypatch.setattr(http.socket, "create_connection", lambda *a, **k: socket)
    monkeypatch.setattr(
        http.ssl, "create_default_context", lambda: SimpleNamespace(wrap_socket=lambda raw, **k: raw)
    )
    monkeypatch.setattr(http.http.client, "HTTPSConnection", lambda *a, **k: conn)
    monkeypatch.setattr(
        http.threading,
        "Timer",
        lambda seconds, callback: SimpleNamespace(
            start=callback if timeout else lambda: None, cancel=lambda: None
        ),
    )
    client = http.PublicHTTP(resolver=lambda *a, **k: [(2, 1, 6, "", (peer, 443))])
    with pytest.raises(http.ResearchError, match="timed out" if timeout else "declared length"):
        client.fetch("https://example.org/")
    assert not client.history and client.attempts[0]["status"] == "error"


def test_web_receipt_rechecks_the_reported_retrieval_counts(tmp_path):
    request = tmp_path / "mail/request.json"
    write_json(request, {"query": ""})
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    web_workspace.fulfill(request, workspace=workspace)
    receipt = web_workspace.verify_receipt(request)
    receipt["attempts"].append({"url": "unrecorded"})
    write_json(request.parent / "retrieval.json", receipt)
    with pytest.raises(ValueError, match="receipt"):
        web_workspace.verify_receipt(request)
