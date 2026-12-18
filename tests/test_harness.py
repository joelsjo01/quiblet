"""Execute the full queue with an offline tokenizer and deterministic student calls."""
from copy import deepcopy
from itertools import repeat
from pathlib import Path
import platform
import sys
from types import SimpleNamespace

import pytest

from quiblet import harness, harness_plan, investigator as gen
from quiblet.learning.rollout import Episode
from tools import bonsai_results
from learning_fixture import UNCHANGED
from test_harness_diagnostics import _tokenizer
from test_learning_screen import catalog
from test_solo import call, generate


@pytest.fixture
def pilot(catalog, tmp_path, monkeypatch):
    case = Path(catalog[0]["directory"])
    with pytest.raises(ValueError, match="TactLM"):
        harness_plan.opening_pilot(case)
    monkeypatch.setattr(harness_plan, "TACTLM_ENDPOINTS", gen.read(case / "private.json")["models"])
    plan = harness_plan.opening_pilot(case)
    model = tmp_path / "actor"
    _tokenizer(model)
    monkeypatch.setattr(harness_plan, "MODEL", model)
    monkeypatch.setattr(gen, "verify_model", lambda path, spec: gen.read(path / "quiblet-manifest.json"))
    calls = []
    monkeypatch.setattr(gen, "generate", _student(calls, repeat(call("stop"))))
    return plan, tmp_path / "batch", calls


def _student(calls, responses):
    def simulated(protocol, model, kind, seed, output, interpreter, **options):
        assert not options["learning"]["capture"] and not options["learning"]["policy"]["adapter"]
        assert "research" not in {t["function"]["name"] for t in gen.read(protocol)["tools"]}
        calls.append(options["sampling_seed"])
        result = generate(protocol, model, kind, seed, output, interpreter, responses=responses, **options)
        path = output / "request.json"
        gen.write(path, {**gen.read(path), "learning": options["learning"]})
        result.update(request_sha256=gen.sha(path), learning=options["learning"])
        gen.write(output / "generation.json", result)
        return result

    return simulated


def test_day_cli_runs_past_pilot_ceilings_with_only_public_frozen_feedback(pilot, monkeypatch):
    plan, root, calls = pilot
    case = plan["cases"][0]["directory"]
    monkeypatch.setattr(sys, "argv", ["harness", "day", case, str(root), "--prepare-only"])
    harness.main()
    registered = gen.read(root / "registration.json")
    assert not calls and registered["schedule"] == [{"arm": "workspace", "case": "tactlm", "seed": 121}]
    cfg = registered["configs"]["workspace"]
    default = gen.read(harness_plan.CONFIG)
    assert cfg["team"] == default["team"]
    assert cfg["read_page_characters"] == default["read_page_characters"]
    assert cfg["learning_offline"] and "learning_max_turns" not in cfg
    assert cfg["reasoning_effort"] == "xhigh" and cfg["team"]["opening"] == "workspace"
    assert cfg["team"]["continuity"]["test_memory"] == "compact"
    assert cfg["read_page_characters"] == 4096
    assert cfg["supervision"]["wall_seconds"] == 86400

    def decisions():
        for i in range(13):
            if i == 7:
                (root / "PAUSE").touch()
            yield call("write", path="proposal.py", content=f"step = {i}")
        yield call("stop")

    monkeypatch.setattr(gen, "generate", _student(calls, decisions()))
    with pytest.raises(InterruptedError, match="committed"):
        harness.resume(root)
    assert harness.status(root)["decisions"] == 8
    (root / "PAUSE").unlink()
    result = harness.resume(root)
    row, = result["attempts"]
    assert row["resume_count"] == 1 and len(calls) == 14
    assert result["comparisons"]["tactlm"]["vs_baseline"] == {}
    outcome = row["outcome"]
    assert outcome["scope"] == "public" and outcome["success"] is None and outcome["reward"] is None
    assert outcome["max_turns"] is None and outcome["wall_seconds"] == 86400
    assert not outcome["eligible_for_rl"] and not outcome["assisted"]
    assert outcome["paid_usd"] == outcome["paid_eur"] == 0
    assert all("turns_left" not in p.read_text() for p in Path(row["session"]).glob("protocol-*.json"))
    start, = bonsai_results.analyze(root)["starts"]
    assert start["student_turns"] == 14 and start["termination"] == "model_stop"
    assert start["max_turns"] is None and start["wall_limit_seconds"] == 86400


@pytest.mark.skipif(platform.system() != "Darwin", reason="Public strategy sandbox requires macOS")
def test_day_uses_the_measured_snapshot_for_scores_selection_and_public_replay(pilot, monkeypatch):
    plan, root, calls = pilot
    decisions = iter([
        call("write", path="proposal.py", content=UNCHANGED),
        call("test", strategy="proposal.py"),
        call("write", path="proposal.py", content="raise AssertionError('unmeasured revision')"),
        call("scores", test=0, split="verify"),
        call("finish", test=0),
    ])
    monkeypatch.setattr(gen, "generate", _student(calls, decisions))
    monkeypatch.setattr(sys, "argv", ["harness", "day", plan["cases"][0]["directory"], str(root)])
    harness.main()
    start, = bonsai_results.analyze(root)["starts"]
    assert len(calls) == 5 and start["replayed"] and start["status"] == "replayed"
    selected = start["selected"]
    assert selected["full"] and not selected["same_source_as_final"] and not selected["weights_changed"]
    session = gen.read(root / "attempt-000/session/session.json")
    scores, = session["turns"][3]["observations"]
    assert scores["test"] == selected["test"] == 0 and scores["coverage"] == "full"
    assert scores["strategy_sha256"] == selected["source_sha256"]
    assert scores["patch_sha256"] == selected["patch_sha256"]
    assessment = gen.read(root / "attempt-000/grade/assessment.json")
    assert assessment["scope"] == "public" and assessment["success"] is None and assessment["reward"] is None


def test_time_only_comparison_preserves_deadline_and_matching(pilot, monkeypatch):
    plan, root, calls = pilot
    plan.update(max_turns=None, seeds=[42], wall_seconds=300)
    registered = harness.register(plan, root)
    original = _student(calls, iter([call("scores"), call("scores")]))

    def expire(*args, **kwargs):
        control = kwargs["control"]
        assert control._deadline is not None and not control.poll()
        control._deadline = 0
        return original(*args, **kwargs)

    monkeypatch.setattr(gen, "generate", expire)
    result = harness.resume(root)
    pair = result["comparisons"]["tactlm"]["vs_baseline"]["program_first"]
    assert len(calls) == 2 and calls[0] == calls[1]
    assert all(row["metrics"]["termination"] == "session_deadline" for row in result["attempts"])
    assert all(row["metrics"]["skipped_calls"] == 1 for row in result["attempts"])
    assert pair["pairs"][0]["common_turns"] == 1
    result["attempts"][0]["outcome"]["max_turns"] = 8
    with pytest.raises(ValueError, match="Unmatched max_turns"):
        harness.summarize(registered, result["attempts"])


def test_time_only_is_restricted_to_autonomous_public_development(pilot, monkeypatch):
    plan, root, _ = pilot
    plan.update(max_turns=None, seeds=[42])
    with pytest.raises(ValueError, match="decision ceiling"):
        harness.register(dict(plan, prefix=[{"action": "scores"}]), root)
    with pytest.raises(ValueError, match="decision ceiling"):
        harness.register(dict(plan, arms={"a": {}, "b": {"max_turns": 2}}), root)
    with pytest.raises(ValueError, match="decision ceiling"):
        Episode.at_turn_limit(SimpleNamespace(record={"turns": []}), plan)
    for scope in ("independent", "healthy"):
        monkeypatch.setattr(harness_plan.harness_assessment, "require_case", lambda _: (scope, None))
        with pytest.raises(ValueError, match="public development"):
            harness.register(dict(plan, assignment="neutral"), root)
    with pytest.raises(ValueError, match="neutral"):
        harness.register(plan, root)


def test_day_stop_preserves_an_interrupted_attempt_without_allowing_replacement(pilot, monkeypatch):
    plan, root, calls = pilot
    harness.register(harness_plan.day_run(plan["cases"][0]["directory"]), root)

    def decisions():
        (root / "STOP").touch()
        yield call("scores")

    monkeypatch.setattr(gen, "generate", _student(calls, decisions()))
    with pytest.raises(InterruptedError, match="cancelled"):
        harness.resume(root)
    assert harness.status(root)["phase"] == "cancelled"
    assert gen.read(root / "attempt-000/session/session.json")["termination"] == "host_stop"
    (root / "STOP").unlink()
    with pytest.raises(ValueError, match="cancelled"):
        harness.resume(root)
    assert len(calls) == 1 and not (root / "report.json").exists()


def test_frozen_queue_counts_stops_balances_order_and_restarts(pilot):
    plan, root, calls = pilot
    r = harness.register(plan, root)
    original = r["configs"]["current"]
    assert "opening" not in original["team"]
    assert "test_memory" not in original["team"]["continuity"]
    assert "read_page_characters" not in original
    assert r["configs"]["program_first"]["team"]["opening"] == "program_first"
    assert r["scopes"] == {"tactlm": "public"}
    assert [j["arm"] for j in r["schedule"]] == ["current", "program_first", "program_first",
                                                "current", "current", "program_first"]
    with pytest.raises(FileExistsError):
        harness.register(plan, root)
    (root / "PAUSE").touch()
    with pytest.raises(InterruptedError):
        harness.resume(root)
    assert calls == []
    (root / "PAUSE").unlink()
    result = harness.resume(root)
    assert len(calls) == 6 and len(set(calls)) == 3 and calls[::2] == calls[1::2]
    report = result["comparisons"]["tactlm"]["vs_baseline"]["program_first"]
    assert report["scope"] == "public"
    assert all(r["statuses"] == {"failed": 3} and "success_rate" not in r for r in report["arms"].values())
    assert harness.status(root)["phase"] == "complete"
    assert harness.resume(root) == result and len(calls) == 6
    (root / "attempt-003/session/session.json").write_text("{}")
    with pytest.raises(ValueError, match="altered job"):
        harness.resume(root)


def test_matching_openings_freezes_displayed_time_and_checks_controls(pilot, monkeypatch):
    plan, root, calls = pilot
    plan.update(seeds=[121])
    target = root.with_name("matched")
    with monkeypatch.context() as earlier:
        earlier.setattr(harness, "time", SimpleNamespace(time=lambda: 1000, monotonic=harness.time.monotonic))
        prior = harness.register(plan, root)
    with pytest.raises(ValueError, match="completed"):
        harness.register(plan, target, match=root)
    report = harness.resume(root)
    with pytest.raises(ValueError, match="separate"):
        harness.register(plan, root / "inside", match=root)
    with pytest.raises(ValueError, match="plan"):
        harness.register(dict(plan, seeds=[232]), target, match=root)
    settings = gen.read(harness_plan.CONFIG)
    settings["models"]["qwen"].update(repository="another", revision="different")
    config = root.with_name("new.json")
    gen.write(config, settings)
    monkeypatch.setattr(harness_plan, "CONFIG", config)
    matched = harness.register(plan, target, match=root)
    assert matched["matched_opening"] == {k: report[k] for k in ("identity", "chain")}
    assert matched["epoch"] == 1000 and matched["preview"] == prior["preview"]
    assert matched["configs"]["current"]["models"]["qwen"]["revision"] == "different"
    assert len(calls) == 2
    with monkeypatch.context() as changed:
        changed.setattr(harness, "_preview", lambda *args: {})
        with pytest.raises(ValueError, match="prompt tokens"):
            harness.register(plan, root.with_name("drift"), match=root)
    settings["prefill_step_size"] *= 2
    gen.write(config, settings)
    with pytest.raises(ValueError, match="configuration"):
        harness.register(plan, root.with_name("settings"), match=root)
    settings["prefill_step_size"] //= 2
    gen.write(config, settings)
    report["attempts"][0]["seed"] += 1
    gen.write(root / "report.json", report)
    with pytest.raises(ValueError, match="report"):
        harness.register(plan, root.with_name("altered"), match=root)


def test_controlled_forks_report_only_assisted_progress(pilot):
    plan, root, calls = pilot
    plan.update(prefix=[{"action": "scores"}], seeds=[0], arms={"current": {}, "compact": {"memory": "compact"},
                                                              "detailed": {"memory": "detailed"}})
    harness.register(plan, root)
    result = harness.resume(root)
    assert len(calls) == 3 and len(set(calls)) == 1
    assert result["prefix_seconds"] > 0
    for row in result["attempts"]:
        assert row["metrics"]["turns"] == 1
        assert row["outcome"]["success"] is None and row["outcome"]["status"] == "diagnostic"
        assert row["outcome"]["assisted"] is True
    assert harness.resume(root) == result and len(calls) == 3


def test_registration_rejects_mismatches_and_changed_config(pilot):
    plan, root, calls = pilot
    for invalid in ({"max_turns": True}, {"wall_seconds": 0}, {"seeds": [1, 1]}, {"seeds": [True]},
                    {"seeds": []}, {"arms": {"a": {}, "b": {"model": "other"}}},
                    {"arms": {"a": {}, "A": {"memory": "compact"}}},
                    {"arms": {"a": {}, "b": {"reasoning": "xhigh"}}},
                    {"arms": {"a": {}, "b": {"reasoning": "low"}}},
                    {"prefix": [{"action": "stop"}]}, {"assignment": "unknown"},
                    {"cases": [dict(plan["cases"][0], split="final")]}):
        with pytest.raises(ValueError):
            harness.register({**deepcopy(plan), **invalid}, root)
    harness.register(plan, root)
    path = root / "arm-current.json"
    gen.write(path, {**gen.read(path), "learning_offline": False})
    with pytest.raises(ValueError, match="Registered arm"):
        harness.resume(root)
    assert not calls


def test_pause_after_a_decision_resumes_only_remaining_turns(pilot, monkeypatch):
    plan, root, calls = pilot
    plan.update(seeds=[5], max_turns=2)
    harness.register(plan, root)

    def decisions():
        assert harness.status(root)["controller_active"]
        (root / "PAUSE").touch()
        yield call("scores")
        yield from repeat(call("stop"))

    monkeypatch.setattr(gen, "generate", _student(calls, decisions()))
    with pytest.raises(InterruptedError, match="committed"):
        harness.resume(root)
    assert harness.status(root)["decisions"] == 1
    assert harness.status(root)["phase"] == "paused"
    (root / "PAUSE").unlink()
    result = harness.resume(root)
    assert [r["metrics"]["turns"] for r in result["attempts"]] == [2, 1]
    assert len(calls) == 3 and calls[0] == calls[2] != calls[1]


def test_continuation_metadata_cannot_change_assistance_or_memory(pilot):
    plan, root, calls = pilot
    plan.update(prefix=[{"action": "scores"}], seeds=[0], arms={"compact": {"memory": "compact"}})
    registered = harness.register(plan, root)
    result = harness.resume(root)
    record = gen.read(Path(result["attempts"][0]["session"]) / "session.json")
    record["harness_diagnostic"]["test_memory"] = "detailed"
    with pytest.raises(ValueError, match="treatment"):
        harness._check_start(record, registered, registered["schedule"][0], record["learning"],
                             root / "arm-compact.json")


def test_registered_decision_ceilings_change_the_prompt_and_stop_the_actor(pilot, monkeypatch):
    plan, root, calls = pilot
    plan.update(seeds=[42], max_turns=2, arms={"workspace": {"opening": "workspace"},
                                               "short": {"opening": "workspace", "max_turns": 1}})

    monkeypatch.setattr(gen, "generate", _student(calls, repeat(call("scores"))))
    registered = harness.register(plan, root)
    starts = registered["preview"]["tactlm"]
    assert starts["workspace"]["prompt"] != starts["short"]["prompt"]
    report = harness.resume(root)
    assert len(calls) == 3 and calls[0] == calls[2]
    pair = report["comparisons"]["tactlm"]["vs_baseline"]["short"]
    assert pair["decision_ceilings"] == {"workspace": 2, "short": 1}
    assert pair["pairs"][0]["common_turns"] == 1
    for row, expected in zip(report["attempts"], (2, 1), strict=True):
        assert row["metrics"]["turns"] == row["outcome"]["max_turns"] == expected
        assert row["metrics"]["termination"] == "turn_limit"
        assert row["outcome"]["wall_seconds"] == plan["wall_seconds"]
        assert gen.read(Path(row["session"]) / "session.json")["learning"]["max_turns"] == expected
    report["attempts"][-1]["outcome"]["max_turns"] = 2
    with pytest.raises(ValueError, match="decision ceiling"):
        harness.summarize(registered, report["attempts"])


def test_ceiling_must_be_registered_and_unassisted(pilot):
    plan, root, _ = pilot
    for value in (0, True, 1.5, 9, None, "1"):
        with pytest.raises(ValueError, match="decision ceiling"):
            harness.register(dict(plan, arms={"standard": {}, "short": {"max_turns": value}}), root)
    with pytest.raises(ValueError, match="decision ceiling"):
        harness.register(dict(plan, prefix=[{"action": "scores"}], arms={"short": {"max_turns": 2}}), root)
