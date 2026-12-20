"""The launcher must preserve run records and protect independent checking."""

import pytest

from quiblet import overnight
from quiblet.cases import read_json, write_json


def test_second_launcher_cannot_take_an_active_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(overnight, "ROOT", tmp_path)
    with overnight.exclusive_run(), pytest.raises(ValueError, match="already running"):
        with overnight.exclusive_run():
            pytest.fail("A second investigator took the lock")


def test_failure_to_produce_a_session_cannot_be_reported_as_a_repair(tmp_path, monkeypatch):
    settings = read_json(overnight.COLD_CONFIG)
    monkeypatch.setattr(overnight, "ROOT", tmp_path)
    monkeypatch.setattr(overnight, "preflight", lambda *args, **kwargs: (settings, {}))
    monkeypatch.setattr(overnight.team, "run_team", lambda *args, **kwargs: None)
    output = tmp_path / "run"
    result = overnight.run(overnight.COLD_CONFIG, tmp_path, tmp_path / "cases", output)
    assert result["phase"] == "failed" and "evaluation" not in result
    assert "no session receipt" in result["errors"][-1]["error"]
    assert read_json(output / "summary.json") == result
    with pytest.raises(FileExistsError):
        overnight.run(overnight.COLD_CONFIG, tmp_path, tmp_path / "cases", output)


def test_cases_changed_after_investigation_are_never_scored(tmp_path, monkeypatch):
    settings = read_json(overnight.COLD_CONFIG)
    monkeypatch.setattr(overnight, "ROOT", tmp_path)
    monkeypatch.setattr(overnight, "preflight", lambda *args, **kwargs: (settings, {"update": "original"}))

    def finish(config, model, primary, session, **kwargs):
        write_json(session / "session.json", {"phase": "finished", "selection": {"test": 0}})

    monkeypatch.setattr(overnight.team, "run_team", finish)
    monkeypatch.setattr(overnight.evaluation, "_case_identity", lambda path: "changed")
    monkeypatch.setattr(
        overnight.evaluation, "complete", lambda *a, **kw: pytest.fail("Checked changed inputs")
    )
    result = overnight.run(overnight.COLD_CONFIG, tmp_path, tmp_path / "cases", tmp_path / "run")
    assert result["phase"] == "failed" and result["evaluation"]["phase"] == "failed"
    assert "cases changed" in result["errors"][0]["error"]
