"""Small deterministic tests of the exact scripts copied into the teaching jobs."""

import importlib.util
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from tools.diverse_selection import PROGRAMS


def _program(monkeypatch, name):
    path = PROGRAMS / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "lab", SimpleNamespace(ResearchCase=lambda x: x))
    spec.loader.exec_module(module)
    return module


def test_structural_and_sparse_edits_are_different(monkeypatch, tmp_path):
    attn, mlp = "a.self_attn.k.weight", "a.mlp.down.weight"
    updated = {attn: torch.ones(8).half(), mlp: torch.tensor([1] * 7 + [9]).half()}
    original = {key: torch.zeros_like(value) for key, value in updated.items()}
    case = SimpleNamespace(
        indices={"updated": updated},
        weight=lambda key, role="updated": (updated if role == "updated" else original)[key],
    )
    transplant = _program(monkeypatch, "attention")
    patch = load_file(transplant.investigate(case, tmp_path))
    assert patch.keys() == {mlp} and torch.equal(patch[mlp], original[mlp])
    sparse = load_file(_program(monkeypatch, "sparse").investigate(case, tmp_path))
    assert not sparse[attn].any() and sparse[mlp].tolist() == [0] * 7 + [9]
    case.indices["updated"] = {mlp: updated[mlp]}
    with pytest.raises(ValueError, match="distinct attention"):
        transplant.investigate(case, tmp_path)


def test_contrast_uses_public_successes_and_parent_losses_only(monkeypatch):
    edit = _program(monkeypatch, "contrast")
    calls = []

    class Tokenizer:
        eos_token_id = 2

        def apply_chat_template(self, *args, **kwargs):
            return [1, 3]

        def encode(self, text, **kwargs):
            calls.append(text)
            return list(range(len(text)))

    fit = [dict(id=i, behavior="copy", prompt="p") for i in range(10)]
    pairs = [
        dict(
            id=i,
            updated_correct=i == 8,
            reference_correct=i < 8,
            updated_answer="new",
            reference_answer='{"a": "2"}',
        )
        for i in range(10)
    ]

    def baseline(split):
        assert split == "fit"
        return dict(examples=pairs)

    case = SimpleNamespace(fit=fit, baseline=baseline, tokenizer=Tokenizer())
    rows = edit._examples(case)
    assert len(rows) == 9 and calls == ['{"a":"2"}'] * 8 + ["new"]
    assert rows[0][2] and all(not row[2] for row in rows[1:])
    assert all(seq.tolist() == [1, 3] + tgt[:-1].tolist() and tgt[-1] == 2 for seq, tgt, _ in rows)
    pairs[8]["updated_answer"] = "x" * 64
    with pytest.raises(ValueError, match="budget"):
        edit._examples(case)
    pairs.reverse()
    with pytest.raises(ValueError, match="Mismatched"):
        edit._examples(case)


def test_contrast_moves_the_next_token_margin_and_releases_hooks(monkeypatch, tmp_path):
    """Use a real tiny Llama residual path with no downloads or pretrained data."""
    from transformers import LlamaConfig, LlamaForCausalLM

    edit = _program(monkeypatch, "contrast")
    with torch.random.fork_rng():
        torch.manual_seed(812)
        config = LlamaConfig(
            vocab_size=16,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            tie_word_embeddings=True,
        )
        model = LlamaForCausalLM(config).eval()
    layer = model.model.layers[-1].mlp.down_proj
    old = layer.weight.detach().clone()
    case = SimpleNamespace(load=lambda: model)
    seq = torch.tensor([1, 7, 9])

    @torch.no_grad()
    def logits():
        return model(seq[None]).logits[0, -1]

    before = logits()
    rival, target = before.topk(2).indices
    example = (seq, target[None], False)
    monkeypatch.setattr(edit, "_examples", lambda _: [example] * 8)
    path = edit.investigate(case, tmp_path)
    patch = load_file(path)
    assert list(patch) == ["model.layers.0.mlp.down_proj.weight"]
    assert torch.equal(layer.weight, old)
    assert not layer._forward_pre_hooks and not model.model.norm._forward_pre_hooks
    with torch.no_grad():
        layer.weight.copy_(patch["model.layers.0.mlp.down_proj.weight"])
    after = logits()
    assert after[target] > after[rival] and before[target] < before[rival]
    monkeypatch.setattr(edit, "_examples", lambda _: [(seq, target[None], True)])
    keep = load_file(edit.investigate(case, tmp_path))
    assert torch.equal(keep["model.layers.0.mlp.down_proj.weight"], layer.weight.half())
    model.config.model_type = "unsupported"
    with pytest.raises(ValueError, match="Expected Llama"):
        edit.investigate(case, tmp_path)
