"""Controlled process doubles for local generation failure tests."""

from types import SimpleNamespace

from quiblet import investigator as inv
from quiblet.workspace_tools import team_tools


def build_generation(tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    manifest = {"repository": "fixture/model", "revision": "pinned", "files": []}
    inv.write(model / "quiblet-manifest.json", manifest)
    monkeypatch.setattr(inv, "verify_model", lambda directory, expected: manifest)
    config = tmp_path / "config.json"
    inv.write(
        config,
        {
            "seeds": [0],
            "models": {"qwen": manifest},
            "process_rss_limit_bytes": 4096,
            "seconds_per_generation": 30,
        },
    )
    protocol = tmp_path / "protocol.json"
    inv.prepare_messages(
        config, [{"role": "user", "content": "Run an experiment"}], protocol, tools=team_tools()
    )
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
        inv.write(output / "generation.json", {"status": "response_ready", "paid_usd": 0})
        return child

    child.poll = lambda: child.returncode
    child.wait = wait
    monkeypatch.setattr(inv.subprocess, "Popen", popen)
    monkeypatch.setattr(inv.os, "killpg", killpg)
    monkeypatch.setattr(inv.time, "sleep", lambda seconds: None)

    def run(**kwargs):
        return inv.generate(protocol, model, "qwen", 0, output, venv_python, **kwargs)

    return SimpleNamespace(
        run=run,
        output=output,
        protocol=protocol,
        model=model,
        child=child,
        interpreter=venv_python,
        base_python=base_python,
    )
