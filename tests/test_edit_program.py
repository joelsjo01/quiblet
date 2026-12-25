"""Verify that the edit interface changes packaging only, including public errors and replay."""

import json
import platform
from pathlib import Path

import pytest

from learning_fixture import scripted_episode, training_plan
from quiblet import edit_program, investigator as gen, overnight, team_audit, team_investigator
from quiblet.learning import assessment, branches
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
    for override in (dict(learning_offline=False), dict(repair_assignment=False), dict(edit_study="yes")):
        with pytest.raises(ValueError, match="Edit studies"):
            team_investigator.validate_config(dict(config, **override))
    for edits in (True, False):
        with pytest.raises(ValueError, match="retired"):
            team_investigator.validate_config(dict(config, edit_study=edits, feedback_screen=True))
    for override in (
        dict(edit_tests=5),
        dict(edit_tests=4.0),
        dict(edit_probe=1),
        dict(edit_study=False, edit_probe=True),
    ):
        with pytest.raises(ValueError):
            team_investigator.validate_config(dict(config, **override))


def test_audit_rejects_a_missing_attempt_or_an_accepted_fifth_edit(tmp_path):
    replay = team_audit._Replay(tmp_path, {"interruptions": []}, None, {"edit_study": True})
    action = dict(action="test", code="pass")
    with pytest.raises(ValueError, match="dropped"):
        replay.call(action, dict(type="action_error", evidence_artifact={}), 0)
    with pytest.raises(ValueError, match="no public test number"):
        replay.call(action, dict(valid=True, evidence_artifact={}), 0)
    replay.tests.extend(range(4))
    with pytest.raises(ValueError, match="Edit attempts exceed"):
        replay.call(action, dict(test=4, evidence_artifact={}), 4)


@pytest.fixture
def edit_case(tmp_path, monkeypatch):
    if platform.system() != "Darwin":
        pytest.skip("Uses real sandboxed strategies and replay")
    config = tmp_path / "config.json"
    settings = dict(gen.read(overnight.COLD_CONFIG), edit_study=True)
    settings["team"]["continuity"]["rebuild_after_test"] = True
    gen.write(config, settings)
    monkeypatch.setattr(overnight, "COLD_CONFIG", config)
    return training_plan(tmp_path)["cases"][0]


def test_restore_prefix_after_rejected_blank_and_measured_edit(tmp_path, monkeypatch, edit_case):
    calls = [call("test", code=" \t\n"), call("test", code="pass")]
    session, record = scripted_episode(tmp_path, monkeypatch, edit_case, calls)
    assert not record["turns"][0]["actions"]
    assert record["turns"][0]["observations"][0]["type"] == "action_error"
    assert len(record["tests"]) == 1 and record["tests"][0]["valid"]
    restored = tmp_path / "branch"
    branches.restore(branches.seal(session), restored, edit_case, tmp_path / "offline.json")
    receipt = gen.read(restored / "test-000/development.process.json")
    assert receipt["log"] == str(restored / "test-000/development.log")


def test_six_attempts_remember_first_edit_and_allow_stop(tmp_path, monkeypatch, edit_case):
    config = overnight.COLD_CONFIG
    gen.write(config, dict(gen.read(config), edit_tests=6, edit_probe=True))
    calls = [
        call("test", code="print('inspection, no edit')"),
        *(call("test", code=f"raise ValueError({i})") for i in range(1, 5)),
        call("test", code="print('last')"),
        call("test", code="raise AssertionError('unreachable')"),
        call("inspect_test", test=0),
        call("stop", reason="No usable change"),
    ]
    session, record = scripted_episode(tmp_path, monkeypatch, edit_case, calls)
    assert len(record["tests"]) == 6 and record["selection"] is None
    assert record["termination"] == "model_stop"
    assert "All six" in record["turns"][6]["observations"][0]["error"]
    assert "inspection, no edit" in record["turns"][7]["observations"][0]["text"]
    protocol = gen.read(session / "protocol-006.json")
    assert "six test attempts" in protocol["messages"][1]["content"]
    briefing = json.loads(protocol["messages"][2]["content"].split("\n", 1)[1])
    assert briefing["test_attempts_left"] == 0 and briefing["available_for_finish"] == [0, 5]
    assert [r["test"] for r in briefing["tested_candidates"]] == list(range(6))
    assert briefing["tested_candidates"][0]["patch_tensors"] == 0
    assert team_audit.verify_session(session) == record


def test_unaided_edit_failure_reset_selection_and_replay(tmp_path, monkeypatch, edit_case):
    case = edit_case
    check = """assert not torch.is_grad_enabled()
head = dict(model.named_parameters())["lm_head.weight"]
assert torch.equal(head, case.weight("lm_head.weight", "updated"))
"""
    repair = (
        check + 'head[:, 1] = case.weight("lm_head.weight", "reference")[:, 1]\nprint("x"*4000, "edited")'
    )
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
    assert page["stdout"]["more"] and "execution" not in page
    assert page["stdout_tail"]["text"].strip().endswith("edited")
    update = json.loads(host["content"].removeprefix("Host update "))
    assert update["available_for_finish"] == [1] and update["test_attempts_left"] == 2
    briefing = gen.read(session / "protocol-004.json")["messages"][2]["content"]
    rebuilt = json.loads(briefing.split("\n", 1)[1])
    assert rebuilt["test_attempts_left"] == 0 and rebuilt["available_for_finish"] == [1, 2]
    candidates = rebuilt["tested_candidates"]
    assert candidates[0]["failure"] and candidates[3]["failure"]
    assert candidates[1]["verify"]["recovered"] == "24 of 24" and candidates[1]["self_contained"]
    assert candidates[2]["verify"]["recovered"] == "0 of 24"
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
    log = session / "test-002/development.log"
    original = log.read_bytes()
    log.write_bytes(original + b"changed")
    with pytest.raises(ValueError, match="public worker receipt"):
        team_audit.verify_session(session)
    log.write_bytes(original)
    # Even superseded, unsuccessful edits must still match the exact action.
    failed = Path(record["tests"][0]["snapshot"]) / "edit.py"
    failed.write_bytes(snapshot.read_bytes())
    with pytest.raises(ValueError, match="Tested edit differs"):
        team_audit.verify_session(session)
