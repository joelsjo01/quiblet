"""Regression tests for the real training queue's adjudication and admission boundaries."""

import hashlib
import importlib.util
import json
import sys
from collections import Counter
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from quiblet.cases import digest, write_json
from quiblet.learning.assessment import endpoint_checks, score_outcomes
from tools import collect_diverse as queue, diversity_catalog, expansion_cases as catalogs, expansion_tasks
from tools.grade_expansion import grade


def test_strict_grades():
    record = {"value": 1, "line": ["001", False]}
    assert grade(record, '{"line":["001",false],"value":1}')["correct"]
    for bad in [
        '{"value":1,"value":1,"line":["001",false]}',
        '{"value":1,"line":[1,false]}',
        '{"value":1.0,"line":["001",false]}',
        '{"value":true,"line":["001",false]}',
        '{"value":1,"line":["001",0]}',
        "NaN",
        "null",
        "[]",
        "{}",
        0,
        '{"value":1,"line":["001",false]} extra',
    ]:
        assert not grade(record, bad)["correct"]
    code = "```json\n" + json.dumps(record) + "\n```"
    assert grade({"fenced_json": record}, code)["correct"]
    assert not grade(record, code)["correct"]
    assert not grade({"fenced_json": record}, code + code)["correct"]
    assert grade(["August, June", "August and June"], "August and June")["correct"]
    assert not grade(["August, June", "August and June"], "June, August")["correct"]
    call = {"name": "set_scene", "arguments": {"scene": "away"}}
    once = "<tool_call>" + json.dumps(call) + "</tool_call>"
    assert grade(call, once)["correct"] and not grade(call, once * 2)["correct"]


def test_real_catalog_splits_are_disjoint_and_match_the_runner():
    seen = set()
    for slug, source, tasks in [
        ("weather-digits", "constructed", ["alarms", "sums", "badges"]),
        ("enjp", "natural", ["places", "addition", "percent"]),
        ("evidence-judge-135", "existing", ["invoice-id", "closed", "record"]),
    ]:
        recipe = dict(slug=slug, source=source, tasks=tasks)
        for panel, rows in diversity_catalog.panels(recipe).items():
            counts = Counter()
            for row in rows:
                assert row["id"] not in seen and row["prompt"] not in seen
                seen.update((row["id"], row["prompt"]))
                measured, reserved = catalogs.RANGES[panel]
                i = row["source"]["index"]
                assert 24 <= i < 456 and (i in measured) != (i in reserved)
                data = f"quiblet-dev-v1/{catalogs.PACK}/{row['family']}"
                public = int.from_bytes(hashlib.sha256(data.encode()).digest()[:4], "big") % 3 == 0
                assert public == (i in measured)
                counts[row["task"], public] += 1
            assert counts == {(task, flag): (192 if flag else 24) for task in tasks for flag in (True, False)}


def test_qualification_requires_real_trade_off_and_guard():
    rules = catalogs.contract("gain", "loss", "guard")

    def score(pairs):
        rows = [
            dict(id=f"{task}{i}", family=f"{task}{i}", behavior=task, reference=a, updated=b, proposed=c)
            for task, (a, b, c) in pairs.items()
            for i in range(192)
        ]
        return score_outcomes(rows, rules, max_stable_damage=0.05)

    strong = dict(gain=(False, True, True), loss=(True, False, True), guard=(True, True, True))
    assert score(strong)["success"]
    assert not score(dict(strong, loss=(True, True, True)))["success"]
    broken = score(dict(strong, guard=(True, False, True)))
    assert endpoint_checks(broken["checks"])["guard/baseline_guard"] == "fail"
    assert not score(dict(strong, gain=(False, True, False)))["success"]
    assert not score(dict(strong, guard=(True, True, False)))["success"]


def test_registration_pins_frozen_questions(tmp_path):
    path = tmp_path / "catalog-public/pack/inputs.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("before")
    record = tmp_path / "registration.json"
    write_json(record, dict(inputs=catalogs.inputs(tmp_path)))
    with pytest.raises(ValueError, match="registration"):
        catalogs.verify(tmp_path, "0" * 64)
    path.write_text("after")
    with pytest.raises(ValueError, match="question"):
        catalogs.verify(tmp_path, digest(record))


@pytest.mark.parametrize("method", ["depth", "columns"])
def test_new_repair_programs_are_replayable(tmp_path, monkeypatch, method):
    weights = {
        f"model.layers.{i}.self_attn.q_proj.weight": torch.tensor([[1.0, 2.0, 4.0], [1.0, 2.0, 4.0]]).half()
        for i in range(3)
    }
    weights["model.norm.weight"] = torch.ones(3).half()
    ref = {k: torch.zeros_like(v) for k, v in weights.items()}

    class Case:
        def __init__(self, path):
            self.indices = {"updated": weights}

        def weight(self, name, role="updated"):
            return (weights if role == "updated" else ref)[name]

    monkeypatch.setitem(sys.modules, "lab", SimpleNamespace(ResearchCase=Case))
    module = importlib.util.spec_from_file_location(method, queue.selection.PROGRAMS / f"{method}.py")
    script = importlib.util.module_from_spec(module)
    module.loader.exec_module(script)
    path = script.investigate(None, tmp_path)
    before = digest(path)
    assert digest(script.investigate(None, tmp_path)) == before
    patch = load_file(path)
    assert set(patch) == set(weights) - {"model.norm.weight"}
    for i, key in enumerate(sorted(patch)):
        expected = (
            torch.lerp(weights[key].float(), ref[key].float(), 0.2 + 0.7 * i / 2).half()
            if method == "depth"
            else torch.tensor([[0, 2, 4], [0, 2, 4]]).half()
        )
        assert torch.equal(patch[key], expected)


def test_comparison_replay_rejects_replaced_losing_patch(tmp_path, monkeypatch):
    control = tmp_path / "controls/selection.json"
    write_json(control, {})
    actions = [{"action": "test", "strategy": "a.py"}]
    jobs = {k: {"teacher": {"actions": list(actions)}} for k in ("demo", "recovery")}
    jobs["opening"] = {"seed": 67}
    monkeypatch.setattr(queue.lessons.lesson_export, "_history", lambda _: ({}, jobs, {}))
    expected = {
        "tests": [dict(strategy="a.py", patch_sha256="left"), dict(strategy="b.py", patch_sha256="right")],
        "selected": 0,
        "patch_sha256": "left",
        "selection_sha256": digest(control),
        "actions_sha256": queue.fingerprint(actions),
    }
    path = tmp_path / "public-comparison/choice.json"
    write_json(path, expected)
    write_json(tmp_path / "lesson-intent.json", dict(choice_sha256=digest(path), seed=67))
    write_json(tmp_path / "registration.json", dict(recipe=dict(first=True, seed=67)))
    for arm in ("demo", "recovery"):
        record = {"tests": expected["tests"], "selection": dict(test=0, patch_sha256="left")}
        session = tmp_path / "teaching/study/jobs" / arm / "attempt/session/session.json"
        write_json(session, record)
    queue._verify_trials(tmp_path)
    record["tests"][1]["patch_sha256"] = "tamper"
    write_json(session, record)
    with pytest.raises(ValueError, match="reproduce"):
        queue._verify_trials(tmp_path)
    jobs["demo"]["teacher"]["actions"].clear()
    with pytest.raises(ValueError, match="teacher"):
        queue._verify_trials(tmp_path)


def test_controlled_positive_and_negative_grading():
    prompt, expected = expansion_tasks.example("extract", "fields", 26)
    assert "Extract only the three required fields" in prompt
    assert grade(expected, json.dumps(expected))["correct"]
    assert not grade(expected, json.dumps(dict(expected, unrelated=True)))["correct"]


@pytest.mark.parametrize("kind", ["qwen3", "lfm2", "granite"])
def test_residual_repair_moves_the_first_mistake_only_on_losses(kind, tmp_path, monkeypatch):
    from transformers import AutoConfig, AutoModelForCausalLM

    with torch.random.fork_rng():
        torch.manual_seed(772)
        config = AutoConfig.for_model(
            kind,
            vocab_size=32,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            tie_word_embeddings=True,
        )
        model = AutoModelForCausalLM.from_config(config).eval()
    layer = model.model.layers[0]
    projection = layer.feed_forward.w2 if kind == "lfm2" else layer.mlp.down_proj
    norm = model.model.embedding_norm if kind == "lfm2" else model.model.norm
    before = projection.weight.detach().clone()
    case = SimpleNamespace(load=lambda: model)
    monkeypatch.setitem(sys.modules, "lab", SimpleNamespace(ResearchCase=lambda x: x))
    module = importlib.util.spec_from_file_location("residual", queue.selection.PROGRAMS / "residual.py")
    script = importlib.util.module_from_spec(module)
    module.loader.exec_module(script)
    inputs = torch.tensor([[2, 1, 5]])
    with torch.no_grad():
        rival, target = model(inputs).logits[0, -1].topk(2).indices
    for keep in (True, False):
        monkeypatch.setattr(script, "examples", lambda _, keep=keep: [(inputs, target[None], keep)])
        patch = load_file(script.investigate(case, tmp_path))
        assert not projection._forward_pre_hooks and not norm._forward_pre_hooks
        assert torch.equal(before, projection.weight)
        (name,) = patch
        assert dict(model.named_parameters())[name] is projection.weight
        if keep:
            assert torch.equal(before.half(), patch[name])
        else:
            assert torch.isfinite(patch[name]).all()
            with torch.no_grad():
                projection.weight.copy_(patch[name])
                logits = model(inputs).logits[0, -1]
                assert logits[target] > logits[rival]
