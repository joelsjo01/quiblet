"""Verify that inspecting an edit target cannot publish an intervention or spend an attempt."""

import json
import platform
from pathlib import Path

import pytest

from learning_fixture import scripted_episode, training_plan
from quiblet import edit_program, investigator as gen, overnight, team_audit
from quiblet.learning import branches
from quiblet.research_investigator import parse_native_calls
from quiblet.workspace_tools import team_tools
from quiblet_fixtures.student import call


def test_inspection_is_explicit_isolated_and_unambiguous():
    original = team_tools(config=dict(edit_study=True))
    tools = team_tools(config=dict(edit_study=True, edit_probe=True))
    inspect = call("python", code="print(model)")
    with pytest.raises(ValueError, match="Unknown native tool"):
        parse_native_calls(inspect, tools=original)
    with pytest.raises(ValueError, match="only call"):
        parse_native_calls(inspect + inspect, tools=tools)
    queries = call("scores") + call("search")
    with pytest.raises(ValueError, match="only call"):
        parse_native_calls(queries, tools=tools)
    assert len(parse_native_calls(queries)[1]) == 2
    for fields in ({}, {"command": 0, "test": 0}):
        with pytest.raises(ValueError, match="exactly one"):
            parse_native_calls(call("inspect", stream="stdout", **fields), tools=tools)
    for key in ("test", "command"):
        _, actions = parse_native_calls(call("inspect", stream="stdout", **{key: 0}), tools=tools)
        assert actions[0][key] == 0
    script = edit_program.probe_source("raise Exception('''broken")
    compile(script, "probe", "exec")
    assert "case.save_patch" not in script


@pytest.fixture
def probe_case(tmp_path, monkeypatch):
    if platform.system() != "Darwin":
        pytest.skip("Uses real sandboxed probes and edit execution")
    settings = tmp_path / "config.json"
    gen.write(settings, dict(gen.read(overnight.COLD_CONFIG), edit_study=True, edit_probe=True))
    monkeypatch.setattr(overnight, "COLD_CONFIG", settings)
    return training_plan(tmp_path)["cases"][0]


def test_identical_inspections_with_changing_loader_noise_stop_and_replay(tmp_path, monkeypatch, probe_case):
    # Vary only the hidden stream, regardless of the installed loader's verbosity.
    code = "import sys\nprint('same measurement')\nprint(Path.cwd(), file=sys.stderr)"
    session, record = scripted_episode(tmp_path, monkeypatch, probe_case, [call("python", code=code)] * 5)
    assert record["termination"] == "repeated_stagnation"
    assert len(record["commands"]) == 4 and len(record["recoveries"]) == 1
    assert len({c["stderr"]["sha256"] for c in record["commands"]}) == 4
    update = gen.read(session / "protocol-002.json")["messages"][-1]
    assert json.loads(update["content"].removeprefix("Host update "))["stdout_identical_to_command"] == 0
    assert team_audit.verify_session(session) == record
    (session / "command-001/stderr.txt").write_text("changed")
    with pytest.raises(ValueError, match="output evidence changed"):
        team_audit.verify_session(session)


def test_search_cannot_feed_itself(tmp_path, monkeypatch, probe_case):
    session, record = scripted_episode(
        tmp_path, monkeypatch, probe_case, [call("scores", view="losses")] + [call("search")] * 5
    )
    assert record["termination"] == "repeated_stagnation"
    first, *searches = (t["observations"][0] for t in record["turns"])
    assert len(searches) == 4
    for search in searches:
        assert search["matches"] == [dict(turn=1, tool="scores", recall=first["evidence_artifact"]["id"])]
    assert team_audit.verify_session(session) == record


def test_disposable_inspection_reset_logs_and_branch(tmp_path, monkeypatch, probe_case):
    case = probe_case
    check = """assert not torch.is_grad_enabled()
head = dict(model.named_parameters())["lm_head.weight"]
assert torch.equal(head, case.weight("lm_head.weight", "updated"))
assert not Path("scratch.txt").exists()
"""
    probe = (
        check
        + """import sys
head.zero_()
Path("scratch.txt").write_text("discard me")
print("x"*2000 + "middle" + "y"*2000 + "end")
print("diagnostic", file=sys.stderr)
"""
    )
    repair = check + 'head[:, 1] = case.weight("lm_head.weight", "reference")[:, 1]'
    session, record = scripted_episode(
        tmp_path,
        monkeypatch,
        case,
        [
            call("python", code=probe),
            call("inspect", command=0, stream="stdout", offset=2000, length=6),
            call("inspect", command=0, stream="stderr"),
            call("finish", test=0),
            call("python", code=check + 'head.zero_()\nPath("missing").read_text()'),
            call("test", code=repair),
            call("python", code=check),
            call("inspect", test=0, stream="stdout"),
        ],
    )
    observations = [row["observations"][0] for row in record["turns"]]
    assert [c["status"] for c in record["commands"]] == ["ok", "execution_error", "ok"]
    assert not any((session / "workspace").iterdir())
    assert len(record["tests"]) == 1 and record["selection"] is None
    assert observations[1]["text"] == "middle" and "diagnostic" in observations[2]["text"]
    assert "validated test" in observations[3]["error"]
    assert observations[5]["test"] == 0 and observations[5]["patch_tensors"] == 1

    def previous(turn):
        tool, host = gen.read(session / f"protocol-{turn:03d}.json")["messages"][-2:]
        return json.loads(tool["content"]), json.loads(host["content"].removeprefix("Host update "))

    output, before = previous(1)
    assert output["stdout"]["more"] and output["stdout_tail"]["text"].strip().endswith("end")
    assert output["stdout"]["next_offset"] == len(output["stdout"]["text"]) == 600
    assert output["stdout_tail"]["offset"] == output["stdout"]["characters"] - 600
    assert "stderr" not in output and "test" not in output and "development" not in output
    assert before["test_attempts_left"] == 4 and not before["available_for_finish"]
    failure, failed = previous(5)
    assert "FileNotFoundError" in failure["stderr"]["text"] and "path_help" not in failure
    assert failed["test_attempts_left"] == 4
    _, after = previous(7)
    assert after["test_attempts_left"] == 3 and after["available_for_finish"] == [0]
    branch = tmp_path / "branch"
    branches.restore(branches.seal(session), branch, case, tmp_path / "offline.json")
    scratch = Path(record["commands"][0]["workspace"])
    scratch.mkdir()
    with pytest.raises(ValueError, match="Inspection workspace"):
        team_audit.verify_session(session)
    (branch / "command-000/source.py").write_text("print('changed')")
    with pytest.raises(ValueError, match="execution source"):
        team_audit.verify_session(branch)
