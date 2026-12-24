"""Replay a captured student state, including a historical command, without Bonsai."""

import platform

import pytest

from learning_fixture import REPAIR, scripted_episode, training_plan
from quiblet import investigator as gen, team_investigator
from quiblet.learning import batches, rollout
from quiblet.learning.teacher import Teacher
from quiblet.supervision import ExecutionControl
from quiblet_fixtures.lessons import _example, _Tokens
from quiblet_fixtures.student import call
from tools.corrective_sft import continuation
from tools.policy_screen import states


@pytest.mark.skipif(platform.system() != "Darwin", reason="Uses the real sandbox executor")
def test_training_only_continuation(tmp_path, monkeypatch):
    case = training_plan(tmp_path)["cases"][0]
    parent = tmp_path / "phase1"
    monkeypatch.setattr(continuation.runner, "OUTPUT", parent)
    trial = "trial-01"
    root = parent / "jobs" / trial / "attempt"
    root.mkdir(parents=True)
    prefix = [
        call("write", path="helper.py", content="print(1)"),
        call("run", path="helper.py"),
        call("read", path="helper.py"),
        call("read", path="helper.py"),
    ]
    session, record = scripted_episode(
        root,
        monkeypatch,
        case,
        prefix + [call("stop", reason="Done")] * 4,
        episode_cls=states.CollectingEpisode,
    )
    arm = dict(
        trial=trial,
        session_sha256=gen.sha(session / "session.json"),
        states=states.verify(root / "states", record),
    )
    gen.write(parent / "report.json", dict(arms={case["id"]: {"base": arm}}))
    model = root / "actor"
    pause = tmp_path / "PAUSE"
    stop = tmp_path / "STOP"
    folder = tmp_path / "correction"
    args = dict(
        config=root / "offline.json",
        model=model,
        case=case,
        trial=trial,
        turn=4,
        actions=[
            dict(action="write", path="method.py", content=REPAIR),
            dict(action="test", strategy="method.py", limit=2),
            dict(action="finish", test=0),
        ],
        control=ExecutionControl(stop_path=stop),
        pause=pause,
    )
    original = Teacher.respond

    def pause_after_write(self, protocol, *, turn):
        if turn == 4:
            pause.touch()
        return original(self, protocol, turn=turn)

    def encode(protocol, answer, tokenizer):
        encoder = team_investigator.load_encoder(model, protocol["config"], protocol["tools"])
        return _example(dict(prompt=encoder(protocol["messages"])), answer, tokenizer)

    monkeypatch.setattr(Teacher, "respond", pause_after_write)
    for module in (rollout, batches):
        monkeypatch.setattr(module, "tokenizer_for", lambda _: _Tokens())
        monkeypatch.setattr(module, "teacher_example", encode)
    with pytest.raises(ValueError, match="training trial"):
        continuation.run(folder, **dict(args, case=dict(case, split="development")))
    with pytest.raises(ValueError, match="original budget"):
        continuation.run(folder, **dict(args, actions=2 * args["actions"][:-1] + args["actions"][-1:]))
    stop.touch()
    with pytest.raises(InterruptedError, match="stopped"):
        continuation.run(folder, **args)
    assert not (folder / "session").exists()
    stop.unlink()
    args["control"] = ExecutionControl(stop_path=stop)
    with pytest.raises(InterruptedError, match="PAUSE"):
        continuation.run(folder, **args)
    paused = continuation.verify_session(folder / "session")
    assert paused["branch_origin"]["directory"] == str(session)
    assert paused["commands"] and paused["phase"] == "paused" and len(paused["turns"]) == 5
    pause.unlink()
    with pytest.raises(ValueError, match="identity"):
        continuation.run(folder, **dict(args, actions=[*args["actions"][:-1], dict(action="finish", test=1)]))
    result = continuation.run(folder, **args)
    grade = result["grade"]
    assert grade["success"] and grade["assisted"] and grade["replayed"] and not grade["eligible_for_rl"]
    assert continuation.run(folder, **args) == result
    examples, rejected = batches.supervised([result], model)
    assert not rejected and [row["turn"] for row in examples] == [4, 5, 6]
    (root / "states/004/session/workspace/helper.py").write_text("print(2)")
    with pytest.raises(ValueError, match="Changed training state"):
        continuation.run(folder, **args)
