"""Adversarial admission checks for the training-only collection."""

from collections import Counter
from copy import deepcopy
from types import SimpleNamespace

import pytest

from quiblet.learning.teacher import make_teacher
from quiblet.supervision import fingerprint
from quiblet.workspace_tools import team_tools
from tools import teaching_queue
from tools.edit_study import collection, inputs
from tools.edit_study.programs import PROGRAMS


def test_scripted_training_only_and_unambiguous_decisions(tmp_path):
    queue = [j for j in teaching_queue.jobs() if j["kind"] == "teach"]
    names = {j["case"] for j in queue}
    assert len(names) >= 15 and names.isdisjoint(inputs.CASE_IDS)
    tools = team_tools(config=dict(edit_study=True, edit_probe=True, edit_tests=6, learning_offline=True))
    seen, methods = set(), Counter()
    for j in queue:
        assert j["kind"] == "teach" and j["teacher"]["provider"] == "scripted"
        make_teacher(j["teacher"], tmp_path / "unused", tools=tools)
        actions = collection.data.lesson_actions(j["teacher"])
        assert j["labels"] == [i for i in range(len(actions)) if i not in j["exclude"]]
        tests = []
        for i, a in enumerate(actions):
            if a["action"] in ("python", "test"):
                compile(a["code"], j["id"], "exec")
            if a["action"] == "test":
                assert a["code"] == teaching_queue.EDITS[j["methods"][len(tests)]]
                tests.append(i)
            if "test" in a:
                assert a["test"] in range(len(tests))
            if i in j["labels"]:
                key = fingerprint([j["case"], j.get("prefix"), actions[:i]])
                assert key not in seen
                seen.add(key)
                assert a["action"] in ("test", "scores", "finish", "stop")
        assert 1 <= len(tests) == len(j["methods"]) <= 6
        if actions[-1]["action"] == "stop":
            assert len(tests) == 6 and j["labels"] == [len(actions) - 1]
            pair = next(k for k in queue if k["case"] == j["case"] and k["scenario"] == "reconsider")
            other = collection.data.lesson_actions(pair["teacher"])
            assert sum(a != b for a, b in zip(actions[:-1], other[:-1], strict=True)) == 1
            assert sum(a != b for a, b in zip(j["methods"], pair["methods"], strict=True)) == 1
        else:
            assert actions[-1]["action"] == "finish"
            index = actions[-1]["test"]
            assert set(tests) & set(j["labels"]) <= {tests[index]}
            methods[j["methods"][index].split("-")[0]] += 1
    assert len(seen) >= 80 and len(methods) >= 8 and "missing" not in methods


def _scores(r=30, g=70, d=5, eligible=100):
    def group(losses, recovered, gains, kept, broken):
        return dict(
            questions=300,
            losses=losses,
            recovered=recovered,
            gains=gains,
            gains_kept=kept,
            updated_correct=gains + 100,
            reference_correct=losses + 100,
            candidate_correct=100 + kept + recovered - broken,
            newly_wrong=gains - kept + broken,
        )

    split = dict(
        by_behavior={
            "old": group(eligible, r, 0, 0, 0),
            "new": group(0, 0, 100, g, 0),
            "other": group(100, 100, 0, 0, d),
        },
        totals=group(eligible + 100, r + 100, 100, g, d),
    )
    panel = dict(
        max_stable_damage=0.05,
        contract=dict(
            behaviors=dict(
                old=dict(role="regression", min_recovery=0.3),
                new=dict(role="gain", min_gain_retention=0.7),
                other=dict(role="guard"),
            )
        ),
    )
    for rule in panel["contract"]["behaviors"].values():
        rule.update(max_loss=1.0, min_updated_accuracy=0, min_change=0)
    return collection._public(split, panel)


def test_stop_requires_clear_failure_on_every_test_and_both_splits():
    assert _scores()["passes"]
    assert not _scores(r=29)["passes"] and not _scores(r=29)["clear_miss"]
    assert not _scores(g=69)["passes"] and not _scores(d=6)["passes"]
    assert _scores(r=0, eligible=0) is None
    # The guard supplies 100 incidental fixes. A task-specific recovery
    # shortfall alone is invisible in the aggregate shown to the policy.
    assert not _scores(r=25)["clear_miss"]
    tests = {i: [_scores(d=10), _scores(g=65)] for i in range(6)}
    assert collection._justified_stop(tests)
    assert not collection._justified_stop(dict(list(tests.items())[:-1]))
    for one_good_split in (_scores(), _scores(r=29), _scores(g=66), _scores(d=9)):
        tests[1][0] = one_good_split
        assert not collection._justified_stop(tests)


def test_reject_weak_tied_dominated_and_misstated_submissions():
    first = [_scores(g=95), _scores(g=89)]
    second = [_scores(g=80), _scores(g=69)]
    measured = {0: first, 1: second}
    assert collection._choice(measured, dict(test=1)) == "weak_public_choice"
    reason = collection.retention_reason([95, 100], [89, 100])
    assert collection._choice(measured, dict(test=0, reason=reason)) == "admitted"
    assert (
        collection._choice(measured, dict(test=0, reason=reason.replace("89", "95")))
        == "incorrect_gain_counts"
    )
    for other in (first, [_scores(g=95), _scores(g=90)]):
        assert collection._choice({0: first, 1: other}, dict(test=0)) == "dominated_or_tied_choice"


def test_stop_only_checks_credit_selection_and_native_tokens(monkeypatch, tmp_path):
    j = next(j for j in teaching_queue.jobs() if j.get("scenario") == "decline")
    record = dict(
        learning=dict(actor="teacher"),
        phase="stopped",
        termination="model_stop",
        tests=[dict(valid=True, validation=dict(empty=False), patch_sha256=str(i)) for i in range(6)],
        turns=[
            dict(
                turn=i, generation=str(tmp_path / "generation"), actions=[a], observations=[{"status": "ok"}]
            )
            for i, a in enumerate(j["teacher"]["actions"])
        ],
        generations=[dict(status="response_ready", finish_reason="stop", final_response="stop")],
    )
    record["turns"][-1].update(protocol=str(tmp_path / "protocol"), generation_sha256="hash")
    grade = dict(
        assisted=True,
        status="failed",
        success=False,
        replayed=False,
        submitted=False,
        eligible_for_rl=False,
        reward=0,
        case_sha256="training",
    )
    monkeypatch.setattr(collection.batches, "admitted", lambda _: (record, grade))
    monkeypatch.setattr(collection.data, "_check_script", lambda *_: None)
    monkeypatch.setattr(collection, "tokenizer_for", lambda _: None)
    monkeypatch.setattr(collection, "teacher_example", lambda *_: dict(prompt=[1], tokens=[2], mask=[True]))
    for path, obj in (("protocol", {}), ("prompt-tokens.json", [1]), ("response-tokens.json", [2])):
        collection.gen.write(tmp_path / path, obj)

    def admit():
        return collection._stop_row(j, dict(grade_sha256="assessment"), record, None)

    rows, status = admit()
    assert status == "justified_stop" and [r["turn"] for r in rows] == [len(j["teacher"]["actions"]) - 1]
    for key in ("success", "replayed", "submitted", "eligible_for_rl", "reward"):
        grade[key] = True
        with pytest.raises(ValueError, match="uncredited"):
            admit()
        grade[key] = False
    record["tests"][-1]["patch_sha256"] = "0"
    assert not admit()[0]
    record["tests"][-1]["patch_sha256"] = "5"
    collection.gen.write(tmp_path / "response-tokens.json", [3])
    with pytest.raises(ValueError, match="Changed stop"):
        admit()


def test_inline_contrast_matches_public_program_and_other_edits_are_finite(tmp_path, monkeypatch):
    import runpy
    import sys

    import torch
    from safetensors.torch import load_file
    from transformers import LlamaConfig, LlamaForCausalLM

    from quiblet.team_investigator import ROOT

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(12)
        cfg = LlamaConfig(
            vocab_size=16,
            hidden_size=8,
            intermediate_size=24,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
        )
        original = LlamaForCausalLM(cfg).eval().half()
        reference = dict(LlamaForCausalLM(cfg).eval().half().named_parameters())

    class Case:
        fit = tuple(dict(id=i, behavior="task", prompt=str(i)) for i in range(12))
        tokenizer = SimpleNamespace(
            apply_chat_template=lambda chat, **_: [int(chat[0]["content"])],
            encode=lambda s, **_: [int(s)],
            eos_token_id=0,
        )

        def load(self):
            return deepcopy(original)

        def weight(self, name, role):
            assert role == "reference"
            return reference[name].detach().clone()

        def baseline(self, split):
            assert split == "fit"
            return {
                "examples": [
                    dict(
                        id=i,
                        updated_correct=i >= 8,
                        reference_correct=i < 8,
                        updated_answer="1",
                        reference_answer="2",
                    )
                    for i in range(12)
                ]
            }

    case = Case()
    monkeypatch.setitem(sys.modules, "lab", SimpleNamespace(ResearchCase=lambda _: case))
    public = runpy.run_path(str(ROOT / "tools/repair_programs/contrast.py"))
    expected = load_file(public["investigate"](".", tmp_path))
    assert expected
    for program in ("contrast", "columns", "mlp", "protected"):
        model = case.load()
        with torch.no_grad():
            exec(PROGRAMS[program], dict(case=case, model=model, torch=torch))
        assert not any(m._forward_pre_hooks for m in model.modules())
        changed = {n: p for n, p in model.named_parameters() if not torch.equal(p, original.get_parameter(n))}
        assert changed and all(p.dtype == torch.half and torch.isfinite(p).all() for p in changed.values())
        if program == "contrast":
            assert expected.keys() == changed.keys()
            assert all(torch.equal(w, changed[n]) for n, w in expected.items())


def test_case_mass_and_discount_for_repeated_answers():
    def example(n):
        return dict(tokens=[248058, n, 248059, 248046], mask=[True] * 4)

    items = collection.data._balance(
        [[example(1), example(1), example(2)], [example(3)]], discount_repeats=True
    )
    a, b, c, d = (item["weight"] for item in items)
    assert a == b and a + b == pytest.approx(c * 2**0.5)
    assert a + b + c == pytest.approx(0.5) and d == 0.5


def test_unresolved_tradeoff_between_two_publicly_passing_edits_is_excluded():
    a, b = _scores(r=70, g=85), _scores(r=85, g=80)
    for i in [0, 1]:
        assert collection._choice({0: [a, a], 1: [b, b]}, dict(test=i)) == "ambiguous_tradeoff"
