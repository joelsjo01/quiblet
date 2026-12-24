"""Verify that the edit interface changes packaging only, including public errors and replay."""

import json
import platform
from pathlib import Path

import pytest

from learning_fixture import scripted_episode, training_plan
from quiblet import edit_program, investigator as gen, overnight, team_audit, team_investigator
from quiblet.learning import assessment
from quiblet_fixtures.student import call


def test_program_is_data_on_the_host(tmp_path):
    marker = tmp_path / "host-marker"
    code = f"Path({str(marker)!r}).touch()\nraise Exception('''broken"
    with edit_program.workspace(code) as folder:
        source = (folder / "edit.py").read_text()
        assert repr(code) in source
        compile(source, "edit.py", "exec")
    assert not folder.exists() and not marker.exists()
    with pytest.raises(ValueError):
        edit_program.source("  ")


def test_edit_study_requires_offline_workspace():
    config = dict(
        gen.read(overnight.COLD_CONFIG), learning_offline=True, repair_assignment=True, edit_study=True
    )
    team_investigator.validate_config(config)
    for override in (dict(learning_offline=False), dict(feedback_screen=True), dict(edit_study="yes")):
        with pytest.raises(ValueError, match="Edit studies"):
            team_investigator.validate_config(dict(config, **override))


def test_audit_rejects_an_accepted_fifth_edit(tmp_path):
    replay = team_audit._Replay(tmp_path, {}, None, {"edit_study": True})
    replay.tests.extend(range(4))
    with pytest.raises(ValueError, match="Edit attempts exceed"):
        replay.call(dict(action="test", code="pass"), dict(test=4, evidence_artifact={}), 4)


@pytest.mark.skipif(platform.system() != "Darwin", reason="Uses real sandboxed strategies and replay")
def test_unaided_edit_failure_reset_selection_and_replay(tmp_path, monkeypatch):
    case = training_plan(tmp_path)["cases"][0]
    config = tmp_path / "config.json"
    gen.write(config, dict(gen.read(overnight.COLD_CONFIG), edit_study=True))
    monkeypatch.setattr(overnight, "COLD_CONFIG", config)
    check = """assert not torch.is_grad_enabled()
head = dict(model.named_parameters())["lm_head.weight"]
assert torch.equal(head, case.weight("lm_head.weight", "updated"))
"""
    repair = check + 'head[:, 1] = case.weight("lm_head.weight", "reference")[:, 1]\nprint("edited")'
    session, record = scripted_episode(
        tmp_path,
        monkeypatch,
        case,
        [
            call("test", code=check + "head.zero_()\nraise RuntimeError('broken edit')"),
            call("test", code=repair),
            call("test", code=check),
            call("test", code="raise SyntaxError('invalid revision')"),
            call("test", code=repair),
            call("finish", test=1),
        ],
    )
    assert [test["valid"] for test in record["tests"]] == [False, True, True, False]
    failed = gen.read(session / "protocol-001.json")["messages"][-2]
    assert "broken edit" in json.loads(failed["content"])["execution"]["stderr"]["text"]
    tool, host = gen.read(session / "protocol-002.json")["messages"][-2:]
    page = json.loads(tool["content"])
    assert page["stdout"]["text"].strip() == "edited" and "execution" not in page
    update = json.loads(host["content"].removeprefix("Host update "))
    assert update["available_for_finish"] == [1] and update["test_attempts_left"] == 2
    assert "All four edit attempts used" in record["turns"][4]["observations"][0]["error"]
    assert all(not row["python_sources"] for row in record["turns"])
    assert not any((session / "workspace").iterdir())
    assert record["selection"]["test"] == 1
    snapshot = Path(record["selection"]["snapshot"]) / "edit.py"
    assert snapshot.read_bytes() == edit_program.source(repair)
    assert record["tests"][2]["validation"]["empty"]
    grade = assessment.assess_attempt(session, case, tmp_path / "grade")
    assert grade["success"] and grade["submitted"] and grade["replayed"], grade.get("reason")
    assert not grade["assisted"] and grade["test"] == 1
    # Even superseded, unsuccessful edits must still match the exact action.
    failed = Path(record["tests"][0]["snapshot"]) / "edit.py"
    failed.write_bytes(snapshot.read_bytes())
    with pytest.raises(ValueError, match="Tested edit differs"):
        team_audit.verify_session(session)
