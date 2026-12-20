"""Verify the all-attention Granite 4.0 350M releases and expose dense weights.

The upstream granitemoehybrid layout stores gate and up rows together. MLX
splits them on import, while patch application expects the split names. Use
the equivalent dense Granite layout for both Transformers and MLX.

Apply the same reversible change of basis to each model. Channel 148 in
layer 2 overflows FP16 on the specialist's initial chat tokens. Halving
that up row and doubling the matching down column preserves the function.
Interventions are expressed in staged coordinates. To map an edited model
back to the released basis, multiply that row by two and halve that column.
"""

from shutil import copyfile

from quiblet.cases import read_json, write_json
from tools import domain_sources as domain, fetch_specialization as fetch, staging

PINS = fetch.MANIFEST.with_name("expansion_granite.json")
SLUGS = ("granite-home", "granite-json")
_ATTENTION = ("q_proj", "k_proj", "v_proj", "o_proj")


def _dense_config(config):
    if (
        config["model_type"] != "granitemoehybrid"
        or config["num_local_experts"] != 0
        or config["layer_types"] != ["attention"] * config["num_hidden_layers"]
        or config["shared_intermediate_size"] != config["intermediate_size"]
        or config["position_embedding_type"] != "rope"
        or config["rope_scaling"] is not None
        or config["normalization_function"] != "rmsnorm"
        or config["hidden_act"] != "silu"
        or not config["tie_word_embeddings"]
        or config["attention_bias"]
    ):
        raise ValueError("Expected dense Granite with standard RoPE and shared SwiGLU")
    keys = (
        "vocab_size",
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "intermediate_size",
        "max_position_embeddings",
        "bos_token_id",
        "eos_token_id",
        "pad_token_id",
        "rms_norm_eps",
        "residual_multiplier",
        "attention_multiplier",
        "embedding_multiplier",
        "logits_scaling",
        "rope_theta",
        "rope_scaling",
        "attention_bias",
        "tie_word_embeddings",
        "hidden_act",
        "transformers_version",
    )
    return dict(
        {k: config[k] for k in keys},
        model_type="granite",
        architectures=["GraniteForCausalLM"],
        mlp_bias=False,
        dtype="float16",
    )


def _dense_weights(weights, config):
    """Split the first half as the activated gate, leaving the order of every row intact."""
    import torch

    hidden, mlp = config["hidden_size"], config["intermediate_size"]
    result = dict(weights)
    if any(w.dtype != torch.float16 or not torch.isfinite(w).all() for w in result.values()):
        raise ValueError("Expected finite FP16 Granite parameters")
    for i in range(config["num_hidden_layers"]):
        name = f"model.layers.{i}."
        inputs = result.pop(name + "shared_mlp.input_linear.weight")
        down = result.pop(name + "shared_mlp.output_linear.weight")
        if inputs.shape != (2 * mlp, hidden) or down.shape != (hidden, mlp):
            raise ValueError("Unexpected fused MLP dimensions")
        gate, up = inputs.chunk(2, dim=0)
        result[name + "mlp.gate_proj.weight"] = gate
        result[name + "mlp.up_proj.weight"] = up
        result[name + "mlp.down_proj.weight"] = down
    return result


def _balance(weights):
    """Keep the SwiGLU activation within range without changing the gate."""
    import torch

    up = weights["model.layers.2.mlp.up_proj.weight"][148, :]
    down = weights["model.layers.2.mlp.down_proj.weight"][:, 148]
    for vector, scale in ((up, 0.5), (down, 2.0)):
        changed = vector * scale
        if not torch.equal((changed / scale).view(torch.int16), vector.view(torch.int16)):
            raise ValueError("Granite rescaling would lose information")
        vector.copy_(changed)


def _attention_only(adapter):
    """Account for the pinned barha release's documented vs shipped modules.

    PEFT 0.19.1 loads all 224 supplied attention factors. The 56 unshipped
    MLP pairs retain default zero B factors, verified against PEFT. Require
    this exact metadata. The existing LoRA loader checks every supplied key.
    """
    conf = dict(adapter)
    targets = {*_ATTENTION, "input_linear", "output_linear"}
    if (
        conf["base_model_name_or_path"] != "ibm-granite/granite-4.0-350m"
        or conf["init_lora_weights"] is not True
        or conf["r"] != 16
        or conf["lora_alpha"] != 32
        or set(conf["target_modules"]) != targets
        or conf.pop("rank_pattern") != dict.fromkeys(targets, 16)
    ):
        raise ValueError("Unexpected Granite JSON adapter")
    conf["target_modules"] = list(_ATTENTION)
    return conf


def _stage(key, base, source, folder):
    import torch
    from safetensors.torch import load_file, save_file
    from transformers import GraniteConfig, GraniteForCausalLM

    domain._compatible(base, source)
    config = _dense_config(fetch.staging_config(base))
    if key == "granite-json":
        converted = domain.convert(
            base, source, folder.parent, normalize=_attention_only, matrices=config["num_hidden_layers"] * 4
        )
    else:
        converted = domain.convert(base, source, folder.parent)
    weights = {}
    for filename in sorted(set(read_json(converted / staging.INDEX)["weight_map"].values())):
        weights.update(load_file(converted / filename))
    dense = _dense_weights(weights, config)
    _balance(dense)
    with torch.device("meta"):
        model = GraniteForCausalLM(GraniteConfig.from_dict(config.copy()))
    if {k: v.shape for k, v in dense.items()} != {k: v.shape for k, v in model.named_parameters()}:
        raise ValueError("Staged weights do not match the dense Granite architecture")
    folder.mkdir()
    save_file(dense, folder / "model.safetensors", metadata={"format": "pt"})
    write_json(folder / "config.json", config)
    for name in (
        "generation_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "tokenizer.json",
        "tokenizer_config.json",
    ):
        copyfile(base / name, folder / name)


def models(slug, *, download=False, rows=None):
    if slug not in SLUGS:
        raise ValueError("Unknown Granite specialist")
    registry = read_json(PINS)
    pins = registry["sources"]
    result = {
        role: domain.materialize(
            key,
            pins["granite"],
            pins[key],
            registry["staged"][key],
            download=download,
            build=_stage,
            suffix="-balanced-fp16",
        )
        for role, key in (("original", "granite"), ("updated", slug))
    }
    if rows is not None:
        encoders = staging.tokenizers(
            [domain._raw(pins["granite"]), domain._raw(pins[slug]), *result.values()]
        )
        for prompt in staging.prompts(rows):
            staging.matching_tokens(encoders, prompt)
    return result


if __name__ == "__main__":
    staging.cli(__doc__, SLUGS, models)
