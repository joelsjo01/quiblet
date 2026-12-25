"""Public memory is time-causal. The immutable exchange is never a compressed copy."""

import copy
import json

import pytest

from quiblet import continuity, investigator, team_audit, team_memory
from quiblet.cases import QUALIFIED_CAUSAL_CHECKPOINTS
from quiblet.team_investigator import ROOT, team_tools, validate_config
from quiblet.team_prompts import system_prompt, task_message

POLICY = {"keep_reasoning": True, "track_patches": True}
PINNED = [{"role": "system", "content": "test"}]
PATCH = "fix.safetensors"
SHA = "a" * 64


def page(turn, *, digest="same", text="t" * 12000):
    evidence = "art_" + f"{turn:064x}"
    call = f"call_{turn}"
    observation = {"text": text, "sha256": digest, "evidence_artifact": {"id": evidence}}
    row = {
        "actions": [{"action": "read", "path": "case:lab.py", "offset": 0}],
        "observations": [observation],
        "context": {"presented_at": turn * 10},
    }
    unit = {
        "id": f"unit{turn}",
        "messages": [
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": f"thought{turn}",
                "tool_calls": [{"id": call}],
            },
            {"role": "tool", "content": json.dumps(observation), "name": "read", "tool_call_id": call},
        ],
    }
    return row, unit


def encode(messages):
    return list(json.dumps(messages, separators=(",", ":")).encode())


def test_search_pages_only_public_calls_and_reports_remaining_decision():
    turns = [
        dict(
            turn=i,
            actions=[dict(action=tool)],
            observations=[dict(text="weight", evidence_artifact={"id": str(i)})],
            python_sources={},
            context={"presented_at": i},
            private="never searchable",
        )
        for i, tool in enumerate(["recall", "search"] + ["scores"] * 11)
    ]
    first = continuity.edit_history(turns, "WEIGHT", 0)
    second = continuity.edit_history(turns, "weight", first["next_offset"])
    assert first["total"] == 11 and len(first["matches"]) == 10
    assert second == dict(total=11, matches=[dict(turn=13, tool="scores", recall="12")], next_offset=None)
    assert continuity.edit_history(turns, "never searchable", 0)["total"] == 0
    rendered = continuity.history_view(
        [{}] * len(turns), turns, POLICY, 13, 30, workspace=True, edit_limit=6, max_turns=14
    )
    assert "notice" not in rendered[-2]["update"]
    assert "One call left" in rendered[-1]["update"]["notice"]
    assert rendered[-1]["update"]["test_attempts_left"] == 6


def test_immutable_prefix_clock_duplicate_pages_and_legacy_behavior():
    rows, history = zip(page(0), page(1), page(2, digest="updated"), strict=True)
    original = copy.deepcopy(history)
    before = continuity.history_view(history[:1], rows[:1], POLICY, 10, 25)
    after = continuity.history_view(history, rows, POLICY, 35, 25)
    options = dict(encode=encode, max_prompt_tokens=50000)
    old, _ = team_memory.segment_projection(PINNED, before, 0, [], **options)
    new, _ = team_memory.segment_projection(PINNED, after, 0, [], **options)
    assert new[: len(old)] == old
    assert [
        json.loads(m["content"].removeprefix("Host update "))["seconds_left"]
        for m in new
        if m["role"] == "user"
    ] == [15, 5, 0]
    assert [m["reasoning_content"] for m in new if m["role"] == "assistant"] == [
        "thought0",
        "thought1",
        "thought2",
    ]
    first, duplicate, revised = [json.loads(m["content"]) for m in new if m["role"] == "tool"]
    assert first["text"] == revised["text"] == "t" * 12000
    assert duplicate["omitted_characters"] == 10400 and "text" not in duplicate
    assert duplicate["retrieve_full_observation"] == rows[1]["observations"][0]["evidence_artifact"]["id"]
    ablated = continuity.history_view(history, rows, dict(POLICY, keep_reasoning=False), 35, 25)
    for view in (ablated, history):
        messages, _ = team_memory.segment_projection(PINNED, view, 0, [], **options)
        assert not any("reasoning_content" in m for m in messages)
    assert history == original


def test_rebuild_keeps_latest_thought_when_result_needs_an_excerpt():
    rows, history = zip(page(0), page(1, text="x" * 20000), strict=True)
    view = continuity.history_view(history, rows, POLICY, 20, 50)
    forms, (messages, receipt) = team_memory.rebuild_context(
        PINNED, view, encode=encode, max_prompt_tokens=6000, rebuild_prompt_tokens=4500
    )
    assert forms == ["excerpt", "focused"]
    assert [m.get("reasoning_content") for m in messages if m["role"] == "assistant"] == [None, "thought1"]
    assert all(json.loads(m["content"])["retrieve_full_observation"] for m in messages if m["role"] == "tool")
    assert receipt["projected_prompt_tokens"] <= 4500


def _patch_row(number, before, after):
    return {
        "turn": number,
        "actions": [{"action": "python", "code": "t[0].copy_(base)\nsave(t, 'fix.safetensors')"}],
        "observations": [{"command": number, "status": "ok"}],
        "context": {"presented_at": number},
        "patch_changes": continuity.changes(before, after, 0),
        "patch_versions": after,
    }


def test_only_measured_version_and_public_answers_survive_replacement(tmp_path):
    versions = {PATCH: SHA}
    creation = _patch_row(0, {}, versions)
    report = tmp_path / "benchmarks/1/result.json"
    report.parent.mkdir(parents=True)
    (tmp_path / "public-scores").mkdir()
    rows = [
        {"id": str(i), "reference_correct": ref, "updated_correct": update, "candidate_correct": patch}
        for i, (ref, update, patch) in enumerate(
            [
                (True, False, True),
                (True, False, False),
                (False, True, False),
                (True, True, False),
                (False, False, True),
            ]
        )
    ]
    investigator.write(tmp_path / "public-scores/result-1.json", rows)
    request = {"action": "benchmark", "patch": PATCH, "ids": [r["id"] for r in rows]}
    investigator.write(report, {"request": request})
    action = dict(request, method="investigator claim")
    observation = dict(
        result=1,
        split="fit",
        rows_file="result-1.json",
        patch_sha256=SHA,
        report_sha256=investigator.sha(report),
    )
    evidence = continuity.measurement(tmp_path, [creation], action, observation)
    assert evidence["inspect_source"] == 0 and evidence["written_at_turn"] == 0
    assert evidence["source_excerpt"] == "t[0].copy_(base)"
    assert evidence["method_unverified"] == action["method"]
    assert evidence["recovered"] == [1, 2] and evidence["unrecovered"] == ["1"]
    assert evidence["gains_kept"] == [0, 1] and evidence["lost_gain"] == ["2"]
    assert evidence["stable_broken"] == [1, 1] and evidence["new_damage"] == ["3"]
    old = continuity.measurement(tmp_path, [creation], action, observation, historical=True)
    assert old["possible_source_unverified"]["inspect_source"] == 0 and "written_at_turn" not in old
    assert continuity.summarize(old, None)["file_now"] == "unrecorded"
    measured = {
        "turn": 1,
        "actions": [action],
        "observations": [observation],
        "measurement": evidence,
        "patch_changes": [],
        "patch_versions": versions,
        "context": {"presented_at": 1},
    }
    changed = {PATCH: "b" * 64}
    turns = [
        creation,
        measured,
        _patch_row(2, versions, changed),
        _patch_row(3, changed, {}),
        _patch_row(4, {}, versions),
    ]
    for i, row in enumerate(turns):
        team_audit._audit_experiments(tmp_path, turns[:i], row, dict(row))
    view = continuity.history_view([{}] * 5, turns, POLICY, 5, 10)
    assert "public_experiment" not in view[0]["update"]
    assert view[1]["update"]["public_experiment"]["file_now"] == "matches"
    assert [v["update"]["result_files"] for v in view[2:]] == [
        [[1, "replaced"]],
        [[1, "missing"]],
        [[1, "matches"]],
    ]
    ablated = continuity.history_view([{}] * 5, turns, dict(POLICY, track_patches=False), 5, 10)
    assert all(set(v["update"]) == {"turn", "seconds_left"} for v in ablated)
    wrong = dict(measured, measurement=dict(evidence, recovered=[2, 2]))
    with pytest.raises(ValueError, match="Benchmark summary"):
        team_audit._audit_experiments(tmp_path, [creation], wrong, dict(wrong))
    stale = dict(turns[2], patch_versions=versions)
    with pytest.raises(ValueError, match="Patch versions"):
        team_audit._audit_experiments(tmp_path, turns[:2], stale, dict(stale))


def test_offline_schema_prompts_and_policy_validation(tmp_path):
    cfg = investigator.read(ROOT / "configs/investigator_bonsai_from_scratch.json")
    validate_config(cfg)
    online = {t["function"]["name"] for t in team_tools(config=cfg)}
    cfg["learning_offline"] = True
    offline = {t["function"]["name"]: t["function"] for t in team_tools(config=cfg)}
    assert online - set(offline) == {"research"}
    assert "methods" not in offline["guide"]["parameters"]["properties"]["name"]["enum"]
    assert "method" in offline["benchmark"]["parameters"]["properties"]
    assert "method" not in offline["benchmark"]["parameters"]["required"]
    investigator.write(tmp_path / "case.json", {"interface": QUALIFIED_CAUSAL_CHECKPOINTS})
    prompt = task_message(tmp_path, tmp_path, config=cfg)["content"]
    assert "research methods" not in system_prompt(cfg) and "External research is disabled" in prompt
    cfg["team"]["continuity"]["track_patches"] = 1
    with pytest.raises(ValueError, match="Continuity"):
        validate_config(cfg)
    cfg["team"].pop("continuity")
    validate_config(cfg)
    del cfg["team"]["rebuild_prompt_tokens"]
    with pytest.raises(ValueError, match="rebuild_prompt_tokens"):
        validate_config(cfg)


def test_short_read_profile_preserves_explicit_requests_and_exact_pagination(tmp_path):
    from quiblet import research_investigator as flow

    cfg = investigator.read(ROOT / "configs/investigator_bonsai_from_scratch.json")
    cfg.update(learning_offline=True, read_page_characters=2048)
    validate_config(cfg)
    tools = team_tools(config=cfg)
    assert flow.validate_native_action("read", {"path": "lab.py"}, tools=tools)["length"] == 2048
    explicit = flow.validate_native_action("read", {"path": "lab.py", "length": 16000}, tools=tools)
    assert explicit["length"] == 16000
    defaults = {
        t["function"]["name"]: t["function"]["parameters"]["properties"]["length"]["default"]
        for t in tools
        if "length" in t["function"]["parameters"]["properties"]
    }
    assert defaults["inspect"] == defaults["recall"] == 12000
    path = tmp_path / "source.py"
    text = "πδx # 😃\n" * 1000
    path.write_text(text)
    offset, result = 0, []
    while offset is not None:
        action = flow.validate_native_action("read", {"path": path.name, "offset": offset}, tools=tools)
        row = flow.read_page(path, action["offset"], action["length"])
        offset = row["next_offset"]
        result.append(row["text"])
    assert "".join(result) == text
    for bad in (0, -1, True, 16001):
        with pytest.raises(ValueError, match="page size"):
            validate_config({**cfg, "read_page_characters": bad})


def test_archive_replay_uses_only_prior_evidence_and_rejects_rewritten_history(tmp_path, monkeypatch):
    from quiblet import context_replay

    monkeypatch.setattr(context_replay, "load_encoder", lambda *args: encode)
    (tmp_path / "case").mkdir()
    investigator.write(tmp_path / "case/case.json", {"interface": QUALIFIED_CAUSAL_CHECKPOINTS})
    manifest = tmp_path / "quiblet-manifest.json"
    investigator.write(manifest, {"files": []})
    config = investigator.read(ROOT / "configs/investigator_bonsai_from_scratch.json")
    config["team"].pop("opening")
    protocol = tmp_path / "protocol-000.json"
    investigator.write(protocol, {"config": config})
    session = {
        "model_directory": str(tmp_path),
        "model_manifest_sha256": investigator.sha(manifest),
        "deadline_unix_seconds": 100,
        "generations": [],
        "turns": [],
        "role_history": {"lead": []},
        "activity": [],
        "interruptions": [],
        "recoveries": [],
        "briefings": [],
    }
    store = team_memory.ArtifactStore(tmp_path / "artifacts")
    for turn in range(2):
        folder = tmp_path / f"turn-{turn:03d}"
        folder.mkdir()
        tokens = [turn, 1, 2]
        investigator.write(folder / "prompt-tokens.json", tokens)
        generation = {
            "started_unix_seconds": 10 + turn,
            "prefix_cache": {
                "full_prompt_tokens": 3,
                "uncached_prompt_tokens": 3,
                "cached_tokens": 0,
                "opening_save_status": "saved",
                "save_status": "saved",
            },
        }
        investigator.write(folder / "generation.json", generation)
        messages = [
            {"role": "assistant", "content": "", "reasoning_content": f"step-{turn}"},
            {"role": "user", "content": "Retry"},
        ]
        ref = store.publish(
            dict(role="lead", turn=turn, activation=0, messages=messages),
            kind="exchange",
            producer="lead",
            description=f"turn {turn}",
        )
        session["generations"].append(generation)
        session["turns"].append(
            dict(
                turn=turn,
                role="lead",
                activation=0,
                exchange=ref,
                actions=[],
                observations=[],
                context={},
                prompt_tokens_sha256=team_memory.token_ids_sha256(tokens),
                protocol_sha256=investigator.sha(protocol),
                generation_sha256=investigator.sha(folder / "generation.json"),
            )
        )
        session["role_history"]["lead"].append(dict(id=ref["id"], messages=messages, activation=0))
    investigator.write(tmp_path / "session.json", session)
    result = context_replay.replay(tmp_path, capture=[0, 1])
    assert result["team"]["opening"] == "current"
    assert result["trace"][0]["reused"] == 0 < result["trace"][1]["reused"]
    assert result["summary"]["projection"]["reasoning_preserved"] == 1
    assert "step-0" not in json.dumps(result["snapshots"]["0"])
    assert "step-1" not in json.dumps(result["snapshots"]["1"])
    assert "step-0" in json.dumps(result["snapshots"]["1"])
    session["role_history"]["lead"][0]["messages"][0]["reasoning_content"] = "rewritten"
    investigator.write(tmp_path / "session.json", session)
    with pytest.raises(ValueError, match="Unordered exchange"):
        context_replay.replay(tmp_path)


def test_prefix_replay_cold_first_then_latest_then_opening_after_interruption():
    from quiblet.context_replay import _Prefill

    prefill = _Prefill(4)
    tokens = list(range(10))
    assert prefill.advance(tokens, {"opening_save_status": "saved", "save_status": "saved"}, 4) == 0
    assert prefill.advance(tokens, {"save_status": "not_started"}, 0) == 8
    assert prefill.advance(tokens, {"save_status": "saved"}, 0) == 4
    assert prefill.advance([42, *tokens[1:]], {"save_status": "saved"}, 0) == 0


def test_source_excerpt_uses_the_captured_script_and_rejects_changes(tmp_path):
    action = {"action": "run", "path": "builder.py"}
    captured = tmp_path / "command-003-script.py"
    captured.write_text("patch[n] = current.lerp(original, 0.1)")
    observation = {"command": 3, "script": {"path": "builder.py", "sha256": investigator.sha(captured)}}
    (tmp_path / "builder.py").write_text("patch[n] = original")
    source = continuity._source(action, observation, tmp_path)
    assert source == {"inspect_source": 3, "source_excerpt": captured.read_text()}
    captured.write_text("patch[n] = altered")
    with pytest.raises(ValueError, match="Archived patch source changed"):
        continuity._source(action, observation, tmp_path)


def test_remaining_turns_are_reconstructed_and_tamper_detected(tmp_path):
    from types import SimpleNamespace

    from quiblet.team_investigator import Team

    cfg = investigator.read(ROOT / "configs/investigator_bonsai_from_scratch.json")
    cfg.update(learning_max_turns=3, learning_offline=True, repair_assignment=True)
    team = Team.__new__(Team)
    team.bundle = tmp_path / "bundle"
    team.bundle.mkdir()
    team.workspace = tmp_path
    investigator.write(team.bundle / "case.json", {"interface": QUALIFIED_CAUSAL_CHECKPOINTS})
    team.config = cfg
    team.record = dict(
        case_directory=str(tmp_path),
        deadline_unix_seconds=420,
        turns=[],
        activity=[],
        tests=[],
        memories={},
        recoveries=[],
        interruptions=[],
        activation=0,
    )
    replay = SimpleNamespace(workspace=lambda: team.workspace, activity=[], tests=[], memories={})
    row = {"role": "lead", "turn": 0, "context": {"presented_at": 20}}
    briefing = {"notice_indices": [], "messages": team.pinned("lead", now=20)}

    def audit():
        team_audit._briefing_contents(tmp_path, team.record, row, briefing, replay, cfg, None)

    audit()
    message = briefing["messages"][-1]
    header, data = message["content"].split("\n", 1)
    assert json.loads(data)["turns_left"] == 3
    message["content"] = header + "\n" + json.dumps({**json.loads(data), "turns_left": 4})
    with pytest.raises(ValueError, match="briefing differs"):
        audit()
    turns, exchanges = zip(page(0), page(1), strict=True)
    rendered = continuity.history_view(exchanges, turns, POLICY, 20, 420, max_turns=3)
    assert [r["update"]["turns_left"] for r in rendered] == [2, 1]
