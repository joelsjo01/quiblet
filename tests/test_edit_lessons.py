"""Verify the offline curriculum and compare the inline edits with their full-program versions."""

import json
import runpy
import sys
from copy import deepcopy
from types import SimpleNamespace

import pytest

from quiblet import edit_program
from quiblet.learning.teacher import make_teacher, native_answer
from quiblet.research_investigator import parse_native_calls
from quiblet.workspace_tools import team_tools
from tools import blend_demo
from tools.edit_study import lessons


def test_native_comparisons_and_selected_labels(tmp_path):
    tools = team_tools(config=dict(edit_study=True, learning_offline=True))
    choices = []
    for row in lessons.lessons():
        actions = row["actions"]
        make_teacher(dict(provider="scripted", actions=actions), tmp_path / "unused")
        tests = []
        for i, action in enumerate(actions):
            _, calls = parse_native_calls(native_answer(action, tools), tools=tools)
            (parsed,) = calls
            if action["action"] == "test":
                assert action == parsed
                compile(parsed["code"], "<edit>", "exec")
                tests.append(i)
            elif "test" in action:
                assert 0 <= action["test"] < len(tests)
        assert actions[-1]["action"] == "finish"
        selected = actions[-1]["test"]
        assert tests[selected] not in row["exclude"]
        if row["case"] == "train-evidence-judge-135":
            assert row["exclude"] == [0, 1, 2]
            assert [a["action"] for a in actions[:3]] == ["scores"] * 3
        else:
            assert set(row["exclude"]) <= set(tests)
        if row["initial_error"]:
            assert row["exclude"] == [0] and actions[1]["code"] == "import re\n" + actions[0]["code"]
        choices.append((len(tests), selected))
    assert sorted(choices) == [(1, 0), (2, 0), (2, 0), (2, 1), (2, 1), (3, 2)]


def test_only_authenticated_noncomparison_cases(monkeypatch):
    cohort = [dict(id=row["case"], split="train") for row in lessons.lessons()]
    plan = dict(cases=cohort)

    def verified(path, digest):
        assert path == lessons.pilot.OUTPUT / "registration.json"
        assert digest == lessons.REGISTRATION
        return json.dumps(dict(plan=dict(cases=plan)))

    monkeypatch.setattr(lessons, "verified_bytes", verified)
    monkeypatch.setattr(lessons.registry, "validate_plan", lambda p: p)
    assert list(lessons.cases()) == [c["id"] for c in cohort]
    assert set(lessons.cases()).isdisjoint(lessons.CASE_IDS)
    cohort[0]["split"] = "development"
    with pytest.raises(ValueError, match="training cases"):
        lessons.cases()


def test_inline_edit_parity_on_small_cpu_model(tmp_path, monkeypatch):
    import torch
    from safetensors.torch import load_file, save_file
    from transformers import Qwen3Config, Qwen3ForCausalLM

    config = Qwen3Config(
        vocab_size=16,
        hidden_size=8,
        intermediate_size=12,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        tie_word_embeddings=True,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(8)
        updated = Qwen3ForCausalLM(config).half().eval()
        ref = Qwen3ForCausalLM(config).half().eval()
    weights = {role: dict(m.named_parameters()) for role, m in [("updated", updated), ("reference", ref)]}

    class Case:
        def __init__(self, _):
            self.indices = weights
            self.fit = [dict(id=i, behavior="example", prompt=str(i)) for i in [1, 2]]
            self.tokenizer = SimpleNamespace(
                apply_chat_template=lambda chat, **_: [int(chat[0]["content"])],
                encode=lambda s, **_: [int(s)],
                eos_token_id=0,
            )

        def load(self, role="updated"):
            assert role == "updated"
            self.model = deepcopy(updated)
            return self.model

        def weight(self, name, role="updated"):
            return weights[role][name].detach().clone()

        def baseline(self, split):
            assert split == "fit"
            return {
                "examples": [
                    dict(
                        id=i,
                        reference_correct=True,
                        updated_correct=i == 2,
                        reference_answer="4",
                        updated_answer="5",
                    )
                    for i in [1, 2]
                ]
            }

        def save_patch(self, path):
            save_file(
                {
                    k: v.detach()
                    for k, v in self.model.named_parameters()
                    if not torch.equal(v, self.weight(k))
                },
                path,
            )
            return str(path)

    monkeypatch.setitem(sys.modules, "lab", SimpleNamespace(ResearchCase=Case))
    tools = lessons.pilot.ROOT / "tools"
    pairs = [
        (lessons._KEEP_ATTENTION, "repair_programs/attention.py"),
        (lessons._SPARSE, "repair_programs/sparse.py"),
        (lessons._DEPTH, "repair_programs/depth.py"),
        (lessons._projection(margin=True), "diversity_programs/margin.py"),
        (lessons._projection(margin=False), "repair_programs/residual.py"),
        (lessons._blend(0.75), None),
    ]
    for code, path in pairs:
        previous = {}
        if path:
            previous = runpy.run_path(str(tools / path))
        else:
            exec(blend_demo.program(0.75), previous)
        inline = {}
        exec(edit_program.source(code), inline)
        expected = load_file(previous["investigate"](".", tmp_path))
        actual = load_file(inline["investigate"](".", tmp_path))
        saved = {k: v for k, v in expected.items() if not torch.equal(v, weights["updated"][k])}
        assert saved and saved.keys() == actual.keys(), path
        for key in saved:
            assert actual[key].dtype == torch.half and torch.equal(actual[key], saved[key]), (path, key)
