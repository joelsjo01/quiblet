"""Replay the literal teacher scripts on small models with public-only inputs."""

import runpy
import sys
from copy import deepcopy
from types import SimpleNamespace

import pytest

from quiblet.team_investigator import ROOT
from tools.teaching.edits import PROGRAMS


def _apply(program, case, model):
    import torch

    with torch.no_grad():
        exec(PROGRAMS[program], dict(torch=torch, case=case, model=model))


def test_only_closed_unambiguous_embedding_permutations_are_restored():
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size=128,
        hidden_size=8,
        intermediate_size=12,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        model = LlamaForCausalLM(config).half().eval()
    w = model.get_input_embeddings().weight
    with torch.no_grad():
        w[8] = w[9]
        ref = w.detach().clone()
        w[[1, 2, 3]] = ref[[2, 3, 1]]
        w[[4, 5, 6]] = ref[[5, 4, 4]]  # duplicate incoming edge
        w[[7, 8, 9]] = ref[[8, 7, 7]]  # ambiguous reference
        w[10] = -ref[10]  # isolated edit
        expected = w.detach().clone()
        expected[[1, 2, 3]] = ref[[1, 2, 3]]
    case = SimpleNamespace(weight=lambda name, role: ref.clone())
    _apply("cycles", case, model)
    assert torch.equal(w, expected)


def test_structured_mask_and_continuous_shrinkage_have_distinct_effects():
    import torch

    model = torch.nn.Linear(2, 3, bias=False, dtype=torch.float16)
    ref = torch.tensor([[10, 0], [1, 0], [1, 0]], dtype=torch.float16)
    update = torch.tensor([[2, 0], [1, 0], [3, 0]], dtype=torch.float16)
    with torch.no_grad():
        model.weight.copy_(ref + update)
    case = SimpleNamespace(weight=lambda name, role: ref.clone())
    other = deepcopy(model)
    _apply("channels", case, model)
    assert torch.equal(model.weight[0], ref[0])
    assert torch.equal(model.weight[1:], (ref + update)[1:])
    _apply("shrink", case, other)
    rms = update.float().square().mean().sqrt()
    assert torch.equal(other.weight, (ref + (update.float() - rms).clamp_min(0)).half())


def test_calibration_uses_clean_weights_fit_prefix_and_balances_recovery_and_gains():
    import torch

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.alpha = torch.nn.Parameter(torch.zeros(1, dtype=torch.float16))
            self.seen = []

        def model(self, ids, *, use_cache):
            assert not use_cache
            self.seen.append(self.alpha.item())
            # Two examples per group, despite a surplus of losses. The common
            # prefix ends before the disputed token. Right padding is ignored.
            assert ids.tolist() == [[3, 5, 0]] * 2 + [[4, 5, 0]] * 2 + [[8, 5, 6], [8, 5, 0]]
            logits = torch.full((6, 3, 10), -10.0)
            logits[:, :, 9] = 0
            logits[:2, 1, 2] = 2 * self.alpha  # EOS, the shorter reference answer
            logits[2:4, 1, 7] = 2 * (1 - self.alpha)  # gained continuation
            logits[4, 2, 2] = 4  # identical stable answers predict EOS
            logits[5, 1, 6] = 4  # either correct continuation is acceptable
            return SimpleNamespace(last_hidden_state=logits)

        def get_output_embeddings(self):
            return torch.nn.Identity()

    items = [(3, True, False, "A", "AB")] * 5 + [(4, False, True, "AB", "AC")] * 2
    items += [(8, True, True, "AB", "AB"), (8, True, True, "A", "AB")]
    grades = [
        dict(id=i, reference_correct=r, updated_correct=u, reference_answer=a, updated_answer=b)
        for i, (_, r, u, a, b) in enumerate(items)
    ]
    case = SimpleNamespace(
        fit=[dict(id=i, prompt=t[0]) for i, t in enumerate(items)],
        baseline=lambda split: {"examples": grades} if split == "fit" else None,
        weight=lambda name, role: torch.tensor([{"updated": 0.0, "reference": 1.0}[role]]),
        tokenizer=SimpleNamespace(
            apply_chat_template=lambda chat, **k: [chat[0]["content"]],
            encode=lambda s, **k: [{"A": 5, "B": 6, "C": 7}[c] for c in s],
            eos_token_id=2,
        ),
    )
    model = Toy()
    _apply("calibrated", case, model)
    assert model.seen == [0.25, 0.375, 0.5, 0.625, 0.75, 0.875]
    assert model.alpha.item() == 0.5


@pytest.mark.parametrize("program", ["first", "anchored"])
def test_fitted_edits_replay_and_clean_up_hooks(program, monkeypatch, tmp_path):
    import torch
    from safetensors.torch import load_file
    from transformers import Lfm2Config, Lfm2ForCausalLM, LlamaConfig, LlamaForCausalLM

    config, model_type = (
        (Lfm2Config, Lfm2ForCausalLM) if program == "first" else (LlamaConfig, LlamaForCausalLM)
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        model = (
            model_type(
                config(
                    vocab_size=32,
                    hidden_size=8,
                    intermediate_size=12,
                    num_attention_heads=2,
                    num_key_value_heads=1,
                    num_hidden_layers=2,
                )
            )
            .half()
            .eval()
        )
    grades = [
        dict(
            id=i,
            updated_correct=i >= 2,
            reference_correct=i < 2,
            updated_answer="ok",
            reference_answer='{"a": 1}',
        )
        for i in range(4)
    ]
    tokenizer = SimpleNamespace(
        apply_chat_template=lambda chat, **_: [int(chat[0]["content"])],
        encode=lambda s, **_: [6, 8, len(s)],
        eos_token_id=2,
    )
    case = SimpleNamespace(
        fit=[dict(id=i, behavior="example", prompt=str(i + 1)) for i in range(4)],
        tokenizer=tokenizer,
        load=lambda: deepcopy(model),
        baseline=lambda split: {"examples": grades} if split == "fit" else None,
    )
    first, replay = case.load(), case.load()
    _apply(program, case, first)
    _apply(program, case, replay)
    changes = {n: p for n, p in first.named_parameters() if not torch.equal(p, model.get_parameter(n))}
    assert len(changes) == 1
    ((name, weight),) = changes.items()
    assert name.endswith("feed_forward.w2.weight" if program == "first" else "mlp.down_proj.weight")
    assert torch.equal(weight, replay.get_parameter(name)) and torch.isfinite(weight).all()
    if program == "first":
        monkeypatch.setitem(sys.modules, "lab", SimpleNamespace(ResearchCase=lambda _: case))
        old = runpy.run_path(str(ROOT / "tools/repair_programs/residual.py"))
        patch = load_file(old["investigate"](".", tmp_path))
        assert torch.equal(weight, patch[name])

    # A bad public match after an actual forward pass must not leak hooks or change weights.
    failed = case.load()
    grades[1]["id"] = 9999
    with pytest.raises(AssertionError):
        _apply(program, case, failed)
    for edited in (first, replay, failed):
        assert all(not m._forward_pre_hooks for m in edited.modules())
        assert all(p.dtype == torch.float16 for p in edited.parameters())
    assert all(torch.equal(p, model.get_parameter(k)) for k, p in failed.named_parameters())
