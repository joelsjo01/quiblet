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
    app.config["team"].pop("opening")
    app.config["team"]["continuity"].pop("test_memory")
    app.config.update(learning_offline=True, learning_max_turns=8)
    app.record = dict(
        case_directory=str(tmp_path),
        deadline_unix_seconds=420,
        turns=[],
        activity=[],
        tests=[],
        memories={},
        recoveries=[],
        interruptions=[],
        activation=0,
        briefings=[],
        test_evidence={},
        role_history={"lead": []},
    )
    app.context_time = lambda: 10
    app.encoder = lambda messages: list(json.dumps(messages).encode())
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
    totals = dict(
        questions=4,
        regressed_in_update=1,
        recovered=1,
        gained_in_update=1,
        gains_lost_by_patch=1,
        previously_correct_lost_by_patch=2,
        updated_correct=2,
    )
    fit = dict(
        totals=totals,
        by_behavior={"math": totals},
        changed_ids=dict(newly_wrong=["a", "b"], newly_correct=["c"]),
    )
    verify = screen_summary(
        [
            dict(behavior="math", reference_correct=True, updated_correct=False, candidate_correct=False),
            dict(
                behavior="text", metric="rouge", reference_score=0.6, updated_score=0.5, candidate_score=0.25
            ),
        ]
    )
    return dict(
        test=0,
        valid=True,
        evidence_artifact={"id": "test-outcome"},
        development=dict(public_limit_per_split=4, scores=dict(fit=fit, verify=verify)),
    )


def test_edit_map_separates_hybrid_layers_and_caps_unusual_layouts():
    from quiblet.team_prompts import _parameter_map

    layout = {f"model.layers.{i}.proj.weight": {"shape": [8, 8] if i % 2 else [4, 8]} for i in range(12)}
    layout["model.norm.weight"] = {"shape": [8]}
    text = _parameter_map(layout)
    assert "model.layers.{0,2,4,6,8,10}.proj.weight [4, 8]" in text
    assert "model.layers.{1,3,5,7,9,11}.proj.weight [8, 8]" in text
    assert "model.norm.weight [8]" in text
    layout.update({f"other.{i}.weight": {"shape": [1]} for i in range(300)})
    text = _parameter_map(layout)
    assert len(text) < 1900 and 'case.info["parameters"]' in text


def test_workspace_keeps_valid_snapshots_after_failures_and_helper_edits(team):
    team.config["team"].update(opening="workspace")
    team.config["team"]["continuity"].update(test_memory="compact")
    record = team.record
    files = {"method.py": "a" * 64, "helper.py": "b" * 64}
    for i in range(16):
        test = dict(
            strategy="method.py",
            valid=i < 2,
            files={**files, "notes.txt": "not code"},
            patch_sha256=f"{i}" * 64,
            private="sealed",
        )
        obs = dict(_result(), test=i)
        if not test["valid"]:
            obs = dict(test=i, valid=False, error="bad tensor", evidence_artifact={"id": "error"})
        record["tests"].append(test)
        record["turns"].append(
            dict(
                turn=i,
                actions=[dict(action="test", strategy="method.py")],
                observations=[obs],
                python_sources=files,
                exchange=f"version{i}",
            )
        )

    def snapshot():
        pinned = team.pinned("lead")
        assert "sealed" not in json.dumps(pinned)
        return json.loads(pinned[-1]["content"].split("\n", 1)[1])

    original = snapshot()
    candidates = original["tested_candidates"]
    assert original["valid_tests"] == 2 and len(candidates) == 12
    assert [t["test"] for t in candidates[:2]] == [0, 1]
    assert candidates[-1]["failure"] == "bad tensor"
    assert all(t["python_files_match"] and t["fit"]["stable_broken"] == [1, 1] for t in candidates[:2])
    assert candidates[0]["patch_sha256_prefix"] != candidates[1]["patch_sha256_prefix"]
    assert original["python_files"] == ["helper.py", "method.py"]
    record["turns"].append(
        dict(
            turn=16,
            actions=[],
            observations=[],
            exchange="edit",
            python_sources={**files, "helper.py": "c" * 64},
        )
    )
    revised = snapshot()["tested_candidates"]
    assert not revised[0]["python_files_match"] and not revised[1]["python_files_match"]
    assert revised[0]["strategy_matches"]
    assert revised[0]["strategy_sha256_prefix"] == candidates[0]["strategy_sha256_prefix"]
    record["turns"][-1]["python_sources"] = files
    assert snapshot()["tested_candidates"] == candidates


def test_file_change_notice_uses_only_preceding_successful_tests():
    history = [{}] * 4
    rows = [
        dict(
            actions=[],
            observations=[],
            context={"presented_at": i},
            python_sources={"one.py": "1" if i < 3 else "2"},
        )
        for i in range(4)
    ]
    for i in (1, 2):
        rows[i].update(actions=[{"action": "test"}], observations=[{"test": i - 1, "valid": i == 2}])
    policy = {"track_patches": True, "keep_reasoning": True}
    visible = continuity.history_view(history, rows, policy, 4, 50, workspace=True)
    assert all("version_note" not in item["update"] for item in visible[:3])
    assert "version_note" in visible[-1]["update"]
    assert visible[-1]["update"]["python_files_changed"] == ["one.py"]
    rows[2]["observations"][0]["valid"] = False
    assert (
        "version_note"
        not in continuity.history_view(history, rows, policy, 4, 50, workspace=True)[-1]["update"]
    )


def test_workspace_feedback_keeps_support_and_a_route_to_complete_results():
    observation = _result()
    message = dict(name="test", content=json.dumps(observation))
    continuity.compact_result(message, repeated=False, workspace=True)
    compact = json.loads(message["content"])
    assert compact["recall"] == "test-outcome" and "scores(test=0" in compact["details"]
    assert compact["development"]["public_limit_per_split"] == 4
    scores = compact["development"]["scores"]
    assert scores["fit"]["stable_broken"] == [1, 1]
    assert scores["verify"]["gains_kept"] == [0, 0]
    assert scores["verify"]["metric_delta_vs_updated"]["rouge"]["delta"] == -0.25
    assert "by_behavior" not in scores["fit"] and "by_behavior" in observation["development"]["scores"]["fit"]

    observation["execution"] = {}
    message = dict(name="test", content=json.dumps(observation))
    continuity.compact_result(message, repeated=False, workspace=True, inline_edit=True)
    scores = json.loads(message["content"])["development"]["scores"]
    assert scores["fit"]["stable_broken"] == "1 of 1"
    assert scores["verify"]["gains_kept"] == "none eligible"
    assert scores["verify"]["metric_delta_vs_updated"]["rouge"]["delta"] == -0.25
    page = dict(test=1, gains_kept=[4, 87], evidence_artifact={"id": "test-outcome"})
    message = dict(name="scores", content=json.dumps(page))
    continuity.compact_result(message, repeated=False, workspace=True, inline_edit=True)
    assert json.loads(message["content"])["gains_kept"] == "4 of 87"


@pytest.mark.parametrize("stream", ["stderr", "stderr_tail"])
@pytest.mark.parametrize(
    ("error", "hint"),
    [
        ("FileNotFoundError: case/fit.json", "path_help"),
        ("TypeError: 'builtins.safe_open' object is not subscriptable", "weight_help"),
        ("ValueError: an unrelated diagnostic", None),
    ],
)
def test_failed_command_guidance_survives_excerpts(stream, error, hint):
    for field in ("text", "excerpt_end"):
        page = dict(command=0, status="execution_error", evidence_artifact={"id": "command"})
        page[stream] = {field: "traceback\n" + error + "\n"}
        message = dict(name="run", content=json.dumps(page))
        continuity.compact_result(message, repeated=False, workspace=True)
        reviewed = json.loads(message["content"])
        assert reviewed[stream] == page[stream]
        assert set(reviewed) & {"weight_help", "path_help"} == ({hint} if hint else set())


def test_unchanged_read_reminds_once_only_with_source_and_no_valid_test():
    read = dict(action="read", path="case:lab.py", offset=0)
    rows = [
        dict(
            actions=[read],
            observations=[{"text": "lab", "sha256": "same"}],
            context={"presented_at": i},
            python_sources={"x.py": "a"} if i > 1 else {},
        )
        for i in range(5)
    ]
    policy = {"track_patches": True, "keep_reasoning": True}

    def reminders():
        return [
            i
            for i, t in enumerate(continuity.history_view([{}] * 5, rows, policy, 6, 50, workspace=True))
            if "reminder" in t["update"]
        ]

    assert reminders() == [2]
    rows[1].update(actions=[{"action": "test"}], observations=[{"test": 0, "valid": True}])
    assert not reminders()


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
    record["turns"].append(
        dict(
            turn=0,
            actions=[dict(action="test", strategy="idea.py")],
            observations=[observation],
            exchange="exchange",
        )
    )
    history = record["role_history"]["lead"]
    history.append(
        dict(
            id="exchange",
            messages=[
                dict(role="assistant", content="", tool_calls=[dict(id="call")]),
                dict(role="tool", content=json.dumps(observation), name="test", tool_call_id="call"),
            ],
        )
    )
    messages, projection = team.context("lead")
    assert team.current_briefing == 1 and observation == original
    assert "sealed" not in json.dumps(messages)
    briefing = record["briefings"][1]
    contents = briefing["messages"][-1]
    header, data = contents["content"].split("\n", 1)
    parsed = json.loads(data)
    (result,) = parsed["tested_candidates"]
    if mode == "current":
        assert result == dict(test=0, valid=True, strategy="idea.py")
    else:
        assert result["recall"] == "test-outcome" and result["public_limit_per_split"] == 4
        assert result["fit"]["recovered"] == [1, 1] and result["fit"]["gains_kept"] == [0, 1]
        assert result["fit"]["stable_broken"] == [1, 1] and result["verify"]["stable_broken"] == [0, 0]
        assert result["verify"]["metric_delta_vs_updated"]["rouge"]["delta"] == -0.25
        assert ("by_behavior" in result["fit"]) == (mode == "detailed")
        if mode == "detailed":
            assert result["fit"]["changed_id_examples"]["newly_wrong"] == ["a", "b"]
            assert "recovered" not in result["verify"]["by_behavior"]["text"]

    row = dict(role="lead", activation=0, turn=1, context=projection, briefing=1)
    previous = continuity.history_view(history, record["turns"], policy, 10, 420, max_turns=8)
    team_audit._briefing(
        row,
        record["briefings"],
        [0],
        {0: record["briefings"][0]},
        previous,
        team.encoder,
        options["max_prompt_tokens"],
        [],
        None,
        rebuild_prompt_tokens=options["rebuild_prompt_tokens"],
        force_refresh=True,
    )
    replay = SimpleNamespace(
        workspace=lambda: team.workspace, activity=[], tests=[0], memories={}, test_evidence={}
    )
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
