"""Execute the full queue with an offline tokenizer and deterministic student calls."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from quiblet import harness, harness_plan, investigator as gen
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

    def simulated(protocol, model, kind, seed, output, interpreter, **options):
        assert not options["learning"]["capture"] and not options["learning"]["policy"]["adapter"]
        assert "research" not in {t["function"]["name"] for t in gen.read(protocol)["tools"]}
        calls.append(options["sampling_seed"])
        result = generate(protocol, model, kind, seed, output, interpreter,
                          responses=iter([call("stop")]), **options)
        path = output / "request.json"
        gen.write(path, {**gen.read(path), "learning": options["learning"]})
        result.update(request_sha256=gen.sha(path), learning=options["learning"])
        gen.write(output / "generation.json", result)
        return result

    monkeypatch.setattr(gen, "generate", simulated)
    return plan, tmp_path / "batch", calls


def test_frozen_queue_counts_stops_balances_order_and_restarts(pilot):
    plan, root, calls = pilot
    r = harness.register(plan, root)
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
    original = gen.generate

    def pause(protocol, model, kind, seed, output, interpreter, **options):
        assert harness.status(root)["controller_active"]
        if not calls:
            (root / "PAUSE").touch()
            result = generate(protocol, model, kind, seed, output, interpreter,
                              responses=iter([call("scores")]), **options)
            path = output / "request.json"
            gen.write(path, {**gen.read(path), "learning": options["learning"]})
            result.update(request_sha256=gen.sha(path), learning=options["learning"])
            gen.write(output / "generation.json", result)
            calls.append(options["sampling_seed"])
            return result
        return original(protocol, model, kind, seed, output, interpreter, **options)

    monkeypatch.setattr(gen, "generate", pause)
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
