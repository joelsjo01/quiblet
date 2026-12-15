"""Compare prompt and reconstruction variants with identical committed observations."""

import copy
import json
from types import SimpleNamespace

import pytest

from quiblet import continuity, investigator, team_audit
from quiblet.cases import QUALIFIED_CAUSAL_CHECKPOINTS
from quiblet.public_scores import screen_summary
from quiblet.team_investigator import ROOT, Team, validate_config


@pytest.fixture
def team(tmp_path):
    app = Team.__new__(Team)
    app.bundle, app.workspace = tmp_path / "bundle", tmp_path
    app.bundle.mkdir()
    investigator.write(app.bundle / "case.json", {"interface": QUALIFIED_CAUSAL_CHECKPOINTS})
    app.config = investigator.read(ROOT / "configs/investigator_bonsai_from_scratch.json")
    app.config.update(learning_offline=True, learning_max_turns=8)
    app.record = dict(case_directory=str(tmp_path), deadline_unix_seconds=420, turns=[], activity=[],
                      tests=[], memories={}, recoveries=[], interruptions=[], activation=0, briefings=[],
                      test_evidence={}, role_history={"lead": []})
    app.context_time = lambda: 10
    app.encoders = {"lead": lambda messages: list(json.dumps(messages).encode())}
    return app


@pytest.mark.parametrize("guided", (False, True))
def test_program_first_preserves_assignment_and_tools(team, guided):
    team.config["repair_assignment"] = guided
    original = team.pinned("lead")
    tools = team.active_tools("lead")
    team.config["team"]["opening"] = "current"
    team.config["team"]["continuity"].update(test_memory="detailed", rebuild_after_test=True)
    assert team.pinned("lead") == original
    team.config["team"]["opening"] = "program_first"
    validate_config(team.config)
    messages = team.pinned("lead")
    assert messages[::2] == original[::2] and tools == team.active_tools("lead")
    before, after = original[1]["content"], messages[1]["content"]
    assert before.index("Use list or read") < before.index("define investigate")
    assert after.index("define investigate") < after.index("Use list or read")
    assert after.startswith(before.split("The read-only case")[0])
    assert after.count("define investigate") == 1 and "copies only .py files" in after
    assert ("returns an empty patch" in after) == ("call stop" in after) == (not guided)


def test_reject_unknown_harness_settings(team):
    for key, value in (("opening", "automatic"), ("test_memory", True), ("rebuild_after_test", 1)):
        cfg = copy.deepcopy(team.config)
        settings = cfg["team"] if key == "opening" else cfg["team"]["continuity"]
        settings[key] = value
        with pytest.raises(ValueError):
            validate_config(cfg)


def _result():
    totals = dict(questions=4, regressed_in_update=1, recovered=1, gained_in_update=1,
                  gains_lost_by_patch=1, previously_correct_lost_by_patch=2, updated_correct=2)
    fit = dict(totals=totals, by_behavior={"math": totals},
               changed_ids=dict(newly_wrong=["a", "b"], newly_correct=["c"]))
    verify = screen_summary([
        dict(behavior="math", reference_correct=True, updated_correct=False, candidate_correct=False),
        dict(behavior="text", metric="rouge", reference_score=.6, updated_score=.5, candidate_score=.25)])
    return dict(test=0, valid=True, evidence_artifact={"id": "test-outcome"},
                development=dict(public_limit_per_split=4, scores=dict(fit=fit, verify=verify)))


@pytest.mark.parametrize("mode", ("current", "compact", "detailed"))
def test_refresh_and_reconstruct_public_test_only(team, mode):
    options = team.config["team"]
    policy = options["continuity"]
    policy.update(test_memory=mode, rebuild_after_test=True)
    validate_config(team.config)
    team.context("lead")
    observation = _result()
    original = copy.deepcopy(observation)
    record = team.record
    record["tests"].append(dict(strategy="idea.py", valid=True, private="sealed"))
    record["turns"].append(dict(turn=0, actions=[dict(action="test", strategy="idea.py")],
                                observations=[observation], exchange="exchange"))
    history = record["role_history"]["lead"]
    history.append(dict(id="exchange", messages=[
        dict(role="assistant", content="", tool_calls=[dict(id="call")]),
        dict(role="tool", content=json.dumps(observation), name="test", tool_call_id="call")]))
    messages, projection = team.context("lead")
    assert team.current_briefing == 1 and observation == original
    assert "sealed" not in json.dumps(messages)
    briefing = record["briefings"][1]
    contents = briefing["messages"][-1]
    header, data = contents["content"].split("\n", 1)
    parsed = json.loads(data)
    result, = parsed["tested_candidates"]
    if mode == "current":
        assert result == dict(test=0, valid=True, strategy="idea.py")
    else:
        assert result["recall"] == "test-outcome" and result["public_limit_per_split"] == 4
        assert result["fit"]["recovered"] == [1, 1] and result["fit"]["gains_kept"] == [0, 1]
        assert result["fit"]["stable_broken"] == [1, 1] and result["verify"]["stable_broken"] == [0, 0]
        assert result["verify"]["metric_delta_vs_updated"]["rouge"]["delta"] == -.25
        assert ("by_behavior" in result["fit"]) == (mode == "detailed")
        if mode == "detailed":
            assert result["fit"]["changed_id_examples"]["newly_wrong"] == ["a", "b"]
            assert "recovered" not in result["verify"]["by_behavior"]["text"]

    row = dict(role="lead", activation=0, turn=1, context=projection, briefing=1)
    previous = continuity.history_view(history, record["turns"], policy, 10, 420, max_turns=8)
    team_audit._briefing(row, record["briefings"], [0], {0: record["briefings"][0]}, previous,
                         team.encoders["lead"], options["max_prompt_tokens"], [], None,
                         rebuild_prompt_tokens=options["rebuild_prompt_tokens"], force_refresh=True)
    replay = SimpleNamespace(workspace=lambda: team.workspace, activity=[], tests=[0], memories={}, test_evidence={})
    team_audit._briefing_contents(team.workspace, record, row, briefing, replay, team.config, None)
    result["fit"] = {"recovered": [100, 100]}
    contents["content"] = header + "\n" + json.dumps(parsed)
    with pytest.raises(ValueError, match="briefing differs"):
        team_audit._briefing_contents(team.workspace, record, row, briefing, replay, team.config, None)


def test_unexecuted_test_does_not_trigger_refresh_and_failures_keep_recall():
    policy = dict(rebuild_after_test=True)
    turn = dict(actions=[dict(action="test")], observations=[dict(type="action_error")])
    assert not continuity.rebuild_after_test(policy, turn)
    turn["observations"] = [dict(test=0, valid=False, evidence_artifact={"id": "bad"}, error="bad shape")]
    assert continuity.rebuild_after_test(policy, turn) and not continuity.rebuild_after_test({}, turn)
    briefing = dict(activity=[], command_index=[], tested_candidates=[dict(test=0, evidence=[])], memory=None)
    continuity.compact_briefing(briefing, [turn], {}, track_patches=False, test_memory="compact")
    assert briefing["tested_candidates"] == [dict(test=0, recall="bad", failure="bad shape")]
