"""Generation-controller failures must stop the child and retain measured work."""

import json
from pathlib import Path
import signal
import subprocess
from types import SimpleNamespace

import pytest

from quiblet import investigator as inv


@pytest.fixture
def generation(tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    manifest = {"repository": "fixture/model", "revision": "pinned", "files": []}
    inv.write(model / "quiblet-manifest.json", manifest)
    monkeypatch.setattr(inv, "verify_model", lambda directory, expected: manifest)
    config = tmp_path / "config.json"
    inv.write(config, {
        "seeds": [0], "models": {"qwen": manifest},
        "process_rss_limit_bytes": 4096, "seconds_per_generation": 30,
    })
    protocol = tmp_path / "protocol.json"
    inv.prepare(config, "Generic API, no case data.", protocol)
    output = tmp_path / "generation"
    base_python = tmp_path / "base-python"
    base_python.touch()
    venv_python = tmp_path / "venv" / "bin" / "python"
    venv_python.parent.mkdir(parents=True)
    venv_python.symlink_to(base_python)
    child = SimpleNamespace(pid=123456789, returncode=None, waits=0, kills=[], commands=[])

    def wait():
        child.waits += 1
        assert child.returncode is not None, "controller tried to reap a live child without killing it"
        return child.returncode

    def killpg(pid, sig):
        assert pid == child.pid
        child.kills.append(sig)
        child.returncode = -sig

    def popen(command, **kwargs):
        child.commands.append((command, kwargs))
        inv.write(output / "generation.json", {"status": "program_ready", "paid_usd": 0})
        (output / "program.py").write_text("def investigate(api):\n    return {'patch_id': 'unchanged'}\n")
        return child

    child.poll = lambda: child.returncode
    child.wait = wait
    monkeypatch.setattr(inv.subprocess, "Popen", popen)
    monkeypatch.setattr(inv.os, "killpg", killpg)
    monkeypatch.setattr(inv.time, "sleep", lambda seconds: None)

    def run():
        return inv.generate(protocol, model, "qwen", 0, output, venv_python)

    return SimpleNamespace(run=run, output=output, protocol=protocol, model=model,
                           child=child, interpreter=venv_python, base_python=base_python)


@pytest.mark.parametrize("failure", ["timeout", "oserror", "interrupt", "missing", "malformed"])
def test_monitor_failure_kills_reaps_and_rejects_program(generation, monkeypatch, failure):
    def ps(*args, **kwargs):
        if failure == "timeout":
            raise subprocess.TimeoutExpired("ps", 5)
        if failure == "oserror":
            raise OSError("monitor unavailable")
        if failure == "interrupt":
            raise KeyboardInterrupt()
        return SimpleNamespace(returncode=0, stdout="" if failure == "missing" else "not-rss")

    monkeypatch.setattr(inv.subprocess, "run", ps)
    result = generation.run()
    assert result["status"] == "error"
    assert result["error"].startswith("monitor_failure:")
    assert generation.child.kills == [signal.SIGKILL]
    assert generation.child.waits == 1
    assert not (generation.output / "program.py").exists()
    assert inv.read(generation.output / "generation.json") == result


def test_memory_failure_retains_partial_token_costs(generation, monkeypatch):
    def ps(*args, **kwargs):
        inv.write(generation.output / "prompt-tokens.json", [11, 12, 13, 14])
        records = [{"token": value, "generation_tokens": i, "seconds": i / 2}
                   for i, value in enumerate((21, 22, 23), 1)]
        text = "".join(json.dumps(row) + "\n" for row in records) + '{"token":'
        (generation.output / "tokens.jsonl").write_text(text)
        return SimpleNamespace(returncode=0, stdout="5")  # KiB, above the 4 KiB fixture cap.

    monkeypatch.setattr(inv.subprocess, "run", ps)
    result = generation.run()
    assert result["error"] == "process_memory_limit"
    assert result["generation_tokens"] == result["recorded_generation_tokens"] == 3
    assert result["prompt_tokens"] == 4
    assert result["peak_process_rss_bytes"] == 5120
    assert result["total_seconds"] >= 0
    assert "unrecorded" in result["token_accounting"]
    assert generation.child.kills == [signal.SIGKILL]
    assert generation.child.waits == 1
    assert (generation.output / "tokens.jsonl").read_text().endswith('{"token":')
    assert not (generation.output / "program.py").exists()


def test_success_preserves_venv_interpreter_and_offline_environment(generation):
    generation.child.returncode = 0
    result = generation.run()
    command, options = generation.child.commands[0]
    assert command[0] == str(generation.interpreter.absolute())
    assert command[0] != str(generation.interpreter.resolve())
    assert command[1:4] == ["-m", "quiblet.investigator", "worker"]
    assert options["start_new_session"] is True
    assert options["env"]["HF_HUB_OFFLINE"] == "1"
    assert options["env"]["TRANSFORMERS_OFFLINE"] == "1"
    assert result["status"] == "program_ready"
    assert generation.child.waits == 1
    assert generation.child.kills == []


def test_capability_run_has_no_time_or_rss_cutoff(generation, monkeypatch):
    protocol = inv.read(generation.protocol)
    protocol['config'].update(seconds_per_generation=None, process_rss_limit_bytes=None)
    inv.write(generation.protocol, protocol)
    calls = []

    def ps(*args, **kwargs):
        calls.append(True)
        if len(calls) == 2:
            generation.child.returncode = 0
        return SimpleNamespace(returncode=0, stdout='99999999')

    monkeypatch.setattr(inv.subprocess, 'run', ps)
    result = generation.run()
    assert len(calls) == 2
    assert result['status'] == 'program_ready'
    assert generation.child.kills == []


@pytest.mark.parametrize("changed", ["protocol", "manifest"])
def test_generation_cannot_finish_under_changed_frozen_identity(generation, monkeypatch, changed):
    def ps(*args, **kwargs):
        path = (generation.protocol if changed == "protocol"
                else generation.model / "quiblet-manifest.json")
        path.write_text(path.read_text() + "\n")
        generation.child.returncode = 0
        return SimpleNamespace(returncode=1, stdout="")

    monkeypatch.setattr(inv.subprocess, "run", ps)
    result = generation.run()
    assert result["status"] == "error"
    assert result["error"] == "source_protocol_or_manifest_changed_during_generation"
    assert generation.child.waits == 1
    assert not (generation.output / "program.py").exists()
