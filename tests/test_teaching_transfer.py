"""Numerical checks on the exact programs proposed as teaching actions."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from tools.teaching_transfer import PROGRAMS


def _case(model, reference):
    states = {"updated": model.state_dict(), "reference": reference.state_dict()}
    grades = [
        dict(
            id=i,
            reference_correct=i != 1,
            updated_correct=i != 0,
            reference_answer="",
            updated_answer="",
        )
        for i in range(3)
    ]
    return SimpleNamespace(
        weight=lambda name, role: states[role][name],
        tokenizer=SimpleNamespace(
            apply_chat_template=lambda chat, **_: [int(chat[0]["content"])],
            encode=lambda s, **_: list(map(int, s)),
            eos_token_id=7,
        ),
        fit=[dict(id=i, prompt=str(i)) for i in range(3)],
        baseline=lambda split: dict(examples=grades) if split == "fit" else None,
    )


def _apply(name, model, case):
    import torch

    with torch.no_grad():
        exec(PROGRAMS[name], dict(model=model, case=case, torch=torch))


def _toy():
    from torch import nn

    class Core(nn.Module):
        def __init__(self):
            super().__init__()
            block = nn.Module()
            block.mlp = nn.Module()
            block.mlp.down_proj = nn.Linear(4, 4, bias=False)
            self.layers = nn.ModuleList([block])
            self.norm = nn.Identity()

        def forward(self, ids, *, use_cache):
            assert not use_cache
            x = nn.functional.one_hot(ids, 4).double()
            return self.norm(x + 0.25 * self.layers[0].mlp.down_proj(x))

    model = nn.Module()
    model.model = Core().double()
    model.config = SimpleNamespace(residual_multiplier=0.25)
    return model, model.model.layers[0].mlp.down_proj.weight.detach()


def test_orthogonal_probes_steer_the_merge_towards_opposite_endpoints():
    import torch

    original, w = _toy()
    w.copy_(torch.eye(4))
    reference, ref = _toy()
    ref.copy_(2 * w)
    model = deepcopy(original)
    case = _case(original, reference)
    # First disagreement after a shared token, and a shorter second prompt.
    # The first prompt points to an unobserved direction until that shared token.
    case.fit[0]["prompt"] = "3"
    case.baseline("fit")["examples"][0].update(reference_answer="01", updated_answer="02")
    _apply("regmean", model, case)
    weight = next(model.parameters()).float()
    expected = torch.diag(1.5 + torch.tensor([0.5, -0.5, 0, 0]) / 1.1)
    torch.testing.assert_close(weight, expected)


def test_hidden_distillation_respects_the_residual_scale_and_anchors():
    import torch

    original, w = _toy()
    w.zero_()
    reference, ref = _toy()
    ref.copy_(torch.ones_like(ref))
    ref[:, 0] = torch.tensor([-4, 4, 0, 0])
    model = deepcopy(original)
    _apply("distill", model, _case(original, reference))
    expected = torch.zeros(4, 4)
    expected[:, 0] = torch.tensor([-4, 4, 0, 0]) / 1.05
    torch.testing.assert_close(next(model.parameters()).float(), expected)


@pytest.mark.parametrize("arch", ["Llama", "Lfm2", "Qwen3", "Granite"])
@pytest.mark.parametrize("program", PROGRAMS)
def test_transfer_scripts_replay_on_cpu_and_restore_after_failure(program, arch):
    import torch
    import transformers

    cfg = getattr(transformers, arch + "Config")(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=12,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        original = getattr(transformers, arch + "ForCausalLM")(cfg).half().eval()
        reference = deepcopy(original)
        with torch.no_grad():
            for name, w in reference.named_parameters():
                if ".layers." in name and w.ndim == 2:
                    w.add_(0.01 * torch.randn_like(w))
    case = _case(original, reference)
    case.baseline("fit")["examples"][0].update(reference_answer="456", updated_answer="45")
    first, replay, failed = (deepcopy(original) for _ in range(3))
    _apply(program, first, case)
    _apply(program, replay, case)
    changed = []
    for name, w in first.named_parameters():
        assert torch.isfinite(w).all() and torch.equal(w, replay.get_parameter(name))
        if not torch.equal(w, original.get_parameter(name)):
            changed.append(name)
    if program == "distill":
        assert len(changed) == 1 and changed[0].endswith(("down_proj.weight", "w2.weight"))
    else:
        assert all(any(f".layers.{i}." in name for name in changed) for i in range(2))

    # Interrupt the transfer after it has started altering real parameter values.
    weight = case.weight

    def broken(name, role):
        if role == "reference" and ".layers.1." in name:
            raise RuntimeError("interrupted")
        return weight(name, role)

    case.weight = broken
    with pytest.raises(RuntimeError, match="interrupted"):
        _apply(program, failed, case)
    assert all(torch.equal(w, original.get_parameter(n)) for n, w in failed.named_parameters())
    assert all(not m._forward_pre_hooks for model in (first, replay, failed) for m in model.modules())
