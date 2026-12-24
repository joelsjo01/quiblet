"""Replay real public tests on a tiny checkpoint. Only student generation is scripted."""

import json
import platform
from pathlib import Path

import pytest

from learning_fixture import REPAIR, scripted_episode, training_plan
from quiblet import automatic_tests, overnight, team_audit
from quiblet.cases import read_json, write_json
from quiblet.learning.assessment import assess_attempt
from quiblet.learning.cases import get_case
from quiblet.learning.rollout import Episode
from quiblet_fixtures.student import call

native_sandbox = pytest.mark.skipif(platform.system() != "Darwin", reason="Production sandbox needs macOS")


class ScreenEpisode(Episode):
    def __init__(self, config, *args, **kwargs):
        write_json(config, dict(read_json(config), feedback_screen=True))
        super().__init__(config, *args, **kwargs)


class AutomaticEpisode(ScreenEpisode):
    def start(self, meta):
        return super().start(dict(meta, automatic_tests=True, assisted=True))


@pytest.fixture(scope="module")
def target(tmp_path_factory):
    return get_case(training_plan(tmp_path_factory.mktemp("automatic-target")), "fixture")


def test_automatic_feedback_requires_fresh_assisted_offline_episode():
    config = dict(read_json(overnight.COLD_CONFIG), learning_offline=True, feedback_screen=True)
    meta = dict(
        automatic_tests=True, assisted=True, actor="student", split="train", capture=False, start_turn=0
    )
    assert automatic_tests.enabled(meta, config)
    for edit in (
        dict(assisted=False),
        dict(actor="teacher"),
        dict(split="development"),
        dict(capture=True),
        dict(start_turn=1),
        dict(automatic_tests=1),
    ):
        with pytest.raises(ValueError):
            automatic_tests.enabled({**meta, **edit}, config)
    with pytest.raises(ValueError):
        automatic_tests.enabled(meta, dict(config, learning_offline=False))
    with pytest.raises(ValueError):
        automatic_tests.enabled(meta, dict(config, feedback_screen=False))


def test_only_top_level_strategies_trigger_testing():
    assert automatic_tests.declares_strategy(b"def investigate(case_dir, output_dir):\n    broken(")
    assert not automatic_tests.declares_strategy(
        b"'''\ndef investigate(a, b): ...\n'''\nclass Analysis:\n    def investigate(a, b): ...\n"
    )


def test_control_leaves_testing_to_the_student(tmp_path, monkeypatch, target):
    write = call("write", path="method.py", content=REPAIR)
    session, record = scripted_episode(tmp_path, monkeypatch, target, [write], episode_cls=ScreenEpisode)
    assert record["termination"] == "turn_limit"
    assert record["selection"] is None and not record["tests"]
    assert "automatic_test" not in record["turns"][0]
    assert team_audit.verify_session(session) == record
    archived = session / "candidate-sources" / record["turns"][0]["python_sources"]["method.py"]
    archived.write_text(REPAIR.replace("[:, 1]", "[:, 2]"))
    with pytest.raises(ValueError):
        team_audit.verify_session(session)


@native_sandbox
def test_repair_after_failed_automatic_test_and_submit_frozen_snapshot(tmp_path, monkeypatch, target):
    strategy = "from helper import column\n" + REPAIR.replace("[:, 1]", "[:, column]")
    broken = call("write", path="helper.py", content="raise ValueError('bad column')")
    fixed = call("write", path="helper.py", content="column = 1")
    calls = [
        call("write", path="analysis.py", content="# def investigate(case_dir, output_dir):"),
        call("write", path="method.py", content=strategy) + "\n" + broken,
        broken,  # Identical failed sources should not be retried automatically.
        fixed,  # A helper alone can repair the main strategy.
        call("scores", test=1, split="verify", view="fixes"),
        broken,  # Revert the live workspace before selecting the frozen snapshot.
        call("finish", test=1),
    ]
    session, record = scripted_episode(tmp_path, monkeypatch, target, calls, episode_cls=AutomaticEpisode)
    turns = record["turns"]
    assert len(turns) == len(calls)
    assert all(a["action"] != "test" for t in turns for a in t["actions"])
    assert [i for i, t in enumerate(turns) if "automatic_test" in t] == [1, 3]
    assert len(turns[1]["actions"]) == 2
    for i, (turn, valid) in enumerate(((1, False), (3, True))):
        auto = turns[turn]["automatic_test"]
        assert auto["action"] == {"action": "test", "strategy": "method.py"}
        assert auto["observation"]["test"] == i
        assert auto["observation"]["valid"] is valid
        assert record["tests"][i]["files"] == turns[turn]["python_sources"]
        messages = read_json(turns[turn + 1]["protocol"])["messages"]
        notice = json.loads(messages[-1]["content"].removeprefix("Host update "))["automatic_test"]
        assert notice["test"] == i and notice["valid"] is valid
        assert notice["recall"] == auto["observation"]["evidence_artifact"]["id"]
        if valid:
            assert notice["verify"]["recovered"] == [24, 24]
        else:
            assert "ValueError: bad column" in notice["stderr_tail"]
        prompt = json.dumps(messages)
        assert target["private_sha256"] not in prompt and target["panel"] not in prompt
    assert record["tests"][0]["execution"]["status"] == "execution_error"
    assert turns[4]["observations"][0]["matching"] == 24
    assert len(record["tests"]) == 2
    assert record["selection"]["test"] == 1
    assert Path(record["selection"]["snapshot"], "helper.py").read_text() == "column = 1"
    assert (session / "workspace/helper.py").read_text() == "raise ValueError('bad column')"
    grade = assess_attempt(session, target, tmp_path / "grade")
    assert grade["status"] == "graded", grade
    assert grade["success"] and grade["replayed"] and grade["submitted"]
    assert grade["assisted"] and not grade["student_only"] and not grade["eligible_for_rl"]
    assert grade["tests"] == 2 and grade["turns"] == len(calls)

    def reject(altered):
        write_json(session / "session.json", altered)
        with pytest.raises(ValueError):
            team_audit.verify_session(session)
        write_json(session / "session.json", record)

    altered = read_json(session / "session.json")
    altered["learning"]["assisted"] = False
    reject(altered)
    altered = read_json(session / "session.json")
    del altered["turns"][3]["automatic_test"]
    reject(altered)
    altered = read_json(session / "session.json")
    altered["turns"][1]["automatic_test"]["observation"]["valid"] = True
    reject(altered)


@native_sandbox
def test_automatic_budget_preserves_explicit_tests_and_never_submits(tmp_path, monkeypatch, target):
    revisions = [
        call("write", path="trial.py", content=f"def investigate(a, b): raise ValueError({i})")
        for i in range(5)
    ]
    calls = [*revisions, call("write", path="trial.py", content=REPAIR), call("test", strategy="trial.py")]
    session, record = scripted_episode(tmp_path, monkeypatch, target, calls, episode_cls=AutomaticEpisode)
    assert [i for i, row in enumerate(record["turns"]) if "automatic_test" in row] == [0, 1, 2, 3]
    assert [t["valid"] for t in record["tests"]] == [False] * 4 + [True]
    assert record["turns"][-1]["observations"][0]["test"] == 4
    assert record["termination"] == "turn_limit" and record["selection"] is None
    assert team_audit.verify_session(session) == record


@native_sandbox
def test_deadline_during_automatic_feedback_never_selects_a_program(tmp_path, monkeypatch, target):
    from quiblet.supervision import ExecutionControl

    class DeadlineEpisode(AutomaticEpisode):
        def execute(self, action, turn, role):
            if action["action"] == "test":
                # Expire just after dispatch and before the sandbox can run the program.
                self.actions.control = self.control = ExecutionControl(deadline_unix_seconds=0)
            return super().execute(action, turn, role)

    write = call("write", path="method.py", content=REPAIR)
    session, record = scripted_episode(tmp_path, monkeypatch, target, [write], episode_cls=DeadlineEpisode)
    assert record["termination"] == "session_deadline" and record["selection"] is None
    assert len(record["tests"]) == 1 and not record["tests"][0]["valid"]
    grade = assess_attempt(session, target, tmp_path / "grade")
    assert grade["reason"] == "session_deadline" and grade["status"] == "failed", grade
    assert not grade["submitted"] and not grade["eligible_for_rl"]
