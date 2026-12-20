"""Verify the Granite-specific layout change against the two native Transformers classes."""

import json

import pytest
import torch
from transformers import (
    GraniteConfig,
    GraniteForCausalLM,
    GraniteMoeHybridConfig,
    GraniteMoeHybridForCausalLM,
)

from tools import granite_sources as source

_CONFIG = {
    "model_type": "granitemoehybrid",
    "num_hidden_layers": 3,
    "layer_types": ["attention"] * 3,
    "vocab_size": 100,
    "hidden_size": 16,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "intermediate_size": 160,
    "shared_intermediate_size": 160,
    "num_local_experts": 0,
    "max_position_embeddings": 128,
    "bos_token_id": 1,
    "eos_token_id": 1,
    "pad_token_id": 0,
    "residual_multiplier": 0.263,
    "embedding_multiplier": 12,
    "logits_scaling": 4,
    "attention_multiplier": 0.015625,
    "normalization_function": "rmsnorm",
    "rms_norm_eps": 1e-5,
    "attention_bias": False,
    "hidden_act": "silu",
    "position_embedding_type": "rope",
    "tie_word_embeddings": True,
    "rope_theta": 10000000,
    "rope_scaling": None,
    "transformers_version": "4.56.0",
}


@torch.inference_mode()
def test_native_dense_parity_and_matching_coordinate_change():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261219)
        config = dict(_CONFIG, mamba_n_heads=2, mamba_d_head=16)
        native = GraniteMoeHybridForCausalLM(GraniteMoeHybridConfig.from_dict(config)).eval()
        dense = GraniteForCausalLM(GraniteConfig.from_dict(source._dense_config(config))).eval()
    params = {}
    for k, v in native.named_parameters():
        params[k] = v.half()
        v.copy_(params[k])
    weights = source._dense_weights(params, config)
    assert weights.keys() == dict(dense.named_parameters()).keys()
    original = {key: t.clone() for key, t in weights.items()}
    source._balance(weights)
    for k, v in weights.items():
        restored = v.clone()
        if k == "model.layers.2.mlp.up_proj.weight":
            restored[148] *= 2
        if k == "model.layers.2.mlp.down_proj.weight":
            restored[:, 148] /= 2
        assert torch.equal(restored.view(torch.int16), original[k].view(torch.int16))
    for k, p in dense.named_parameters():
        p.copy_(weights[k])
    ids = torch.tensor([[2, 13, 21, 97], [2, 41, 5, 37]])
    expected = native(ids, use_cache=False).logits
    actual = dense(ids, use_cache=False).logits
    assert torch.isfinite(expected).all()
    torch.testing.assert_close(expected, actual, atol=1e-6, rtol=1e-6)


def test_channel_rescaling_prevents_half_overflow_and_rejects_underflow():
    weights = {
        "model.layers.2.mlp.up_proj.weight": torch.full((160, 1), 256.0, dtype=torch.float16),
        "model.layers.2.mlp.down_proj.weight": torch.full((1, 160), 0.125, dtype=torch.float16),
    }
    up, down = weights.values()
    assert torch.isinf(up[148] * 256)
    source._balance(weights)
    assert (up[148] * 256 * down[:, 148]).item() == 8192.0
    up[148] = 2**-24
    with pytest.raises(ValueError, match="lose information"):
        source._balance(weights)


@pytest.mark.parametrize(
    "change",
    [
        dict(num_local_experts=1),
        dict(layer_types=["attention", "mamba", "attention"]),
        dict(shared_intermediate_size=36),
        dict(hidden_act="relu"),
        dict(position_embedding_type="nope"),
    ],
)
def test_hybrid_or_incompatible_architecture_rejected(change):
    with pytest.raises(ValueError, match="dense Granite"):
        source._dense_config({**_CONFIG, **change})


def test_missing_adapter_targets_only_equivalent_with_zero_initialized_b():
    modules = ["k_proj", "o_proj", "q_proj", "v_proj", "input_linear", "output_linear"]
    config = dict(
        target_modules=modules,
        init_lora_weights=True,
        r=16,
        lora_alpha=32,
        rank_pattern=dict.fromkeys(modules, 16),
        base_model_name_or_path="ibm-granite/granite-4.0-350m",
    )
    normalized = source._attention_only(config)
    assert set(normalized["target_modules"]) == set(modules[:4]) and "rank_pattern" not in normalized
    for change in (dict(init_lora_weights=False), dict(rank_pattern={"input_linear": 32}), dict(r=32)):
        with pytest.raises(ValueError, match="adapter"):
            source._attention_only({**config, **change})


def test_pinned_interfaces_agree_and_invalid_slugs_fail():
    pins = json.loads(source.PINS.read_text())
    assert set(pins["sources"]) == set(pins["staged"]) == {"granite", *source.SLUGS}
    assert len({v["files"]["chat_template.jinja"]["sha256"] for v in pins["sources"].values()}) == 1
    with pytest.raises(ValueError, match="specialist"):
        source.models("granite")
