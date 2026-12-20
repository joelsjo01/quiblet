"""Verify domain checkpoint staging on tiny local weights, including all 196 LoRA targets."""

from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

from quiblet.cases import digest, read_json, write_json
from quiblet_fixtures.checkpoints import pin_checkpoint, rank_one_adapter, tokenizer
from tools import domain_sources as domain

TEMPLATE = (
    r"{{ messages[0].content }} assistant"
    r"{% if enable_thinking is false %}{{ '<think>\n\n</think>\n\n' }}{% endif %}"
)
WEIGHT = "model.embed_tokens.weight"


def _raw(path, model_type, value):
    tokenizer("unk end assistant gain", TEMPLATE, eos="end").save_pretrained(path)
    config = dict(
        model_type=model_type,
        vocab_size=4,
        hidden_size=4,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=4,
        torch_dtype="bfloat16",
        tie_word_embeddings=True,
    )
    write_json(path / "config.json", config)
    write_json(path / "generation_config.json", {"eos_token_id": 1})
    save_file({WEIGHT: torch.full((4, 4), value)}, path / "model.safetensors")
    return pin_checkpoint(path)


def _pair(tmp_path, monkeypatch, slug):
    monkeypatch.setattr(domain, "MODELS", tmp_path)
    monkeypatch.setattr(domain, "PINS", tmp_path / "pins.json")
    monkeypatch.setattr(domain.fetch, "_download", lambda *args: pytest.fail("No network access"))
    parent = domain.PARENTS[slug]
    arch = "qwen3" if parent == "qwen" else "llama"
    pins, staged = {}, {}
    for key, value in ((parent, 1.0), (slug, 2.0)):
        pins[key] = _raw(tmp_path / key, arch, value)
        folder = tmp_path / "expected" / key / "staged"
        folder.parent.mkdir(parents=True)
        domain._stage(key, tmp_path / parent, tmp_path / key, folder)
        write_json(folder / domain.fetch.RECEIPT, domain._receipt(folder, pins[key], pins[parent]))
        staged[key] = digest(folder / domain.fetch.RECEIPT)
    monkeypatch.setattr(domain, "_sources", lambda: pins)
    write_json(domain.PINS, {"staged": staged})


@pytest.mark.parametrize("slug", ["home-qwen", "home-smol"])
def test_staged_inputs_and_weights_are_matched(tmp_path, monkeypatch, slug):
    _pair(tmp_path, monkeypatch, slug)
    staged = domain.models(slug, download=True, rows=[{"prompt": "gain"}, {"prompt": "unknown"}])
    for role, value in (("original", 1.0), ("updated", 2.0)):
        path = Path(staged[role])
        shard = read_json(path / "model.safetensors.index.json")["weight_map"][WEIGHT]
        tensor = load_file(path / shard)[WEIGHT]
        assert tensor.dtype == torch.float16 and (tensor == value).all()
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        text = tok.apply_chat_template(
            [dict(role="user", content="gain")], tokenize=False, add_generation_prompt=True
        )
        assert text.endswith("<think>\n\n</think>\n\n") == (slug == "home-qwen")
    with pytest.raises(ValueError, match="user"):
        domain.models(slug, rows=[dict(prompt="gain", system="other")])


def test_editing_the_receipt_too_cannot_hide_a_changed_template(tmp_path, monkeypatch):
    _pair(tmp_path, monkeypatch, "home-qwen")
    updated = Path(domain.models("home-qwen")["updated"])
    template = updated / domain._TEMPLATE
    template.write_text("changed")
    receipt = read_json(updated / domain.fetch.RECEIPT)
    receipt["files"][domain._TEMPLATE] = dict(bytes=template.stat().st_size, sha256=digest(template))
    write_json(updated / domain.fetch.RECEIPT, receipt)
    with pytest.raises(ValueError, match="Unverified"):
        domain.models("home-qwen")


def test_mismatched_stops_and_shape_metadata_fail(tmp_path):
    original, updated = tmp_path / "base", tmp_path / "update"
    _raw(original, "qwen3", 1.0)
    _raw(updated, "qwen3", 2.0)
    for name in ("generation_config.json", "config.json"):
        path = updated / name
        previous = read_json(path)
        field = "eos_token_id" if name.startswith("gen") else "rope_theta"
        write_json(path, {**previous, field: 17})
        with pytest.raises(ValueError, match="architectures"):
            domain._compatible(original, updated)
        write_json(path, previous)


def test_banking_merges_only_declared_factors(tmp_path):
    base, source = tmp_path / "base", tmp_path / "raw"
    modules = [f"{k}_proj" for k in ("q", "k", "v", "o", "up", "gate", "down")]
    mapping = dict(
        base_model_class="Qwen3ForCausalLM",
        parent_library="transformers.models.qwen3.modeling_qwen3",
        unsloth_fixed=True,
    )
    projections = [f"model.layers.{i}.{module}" for i in range(28) for module in modules]
    config = rank_one_adapter(
        source,
        "unsloth/Qwen3-0.6B",
        projections,
        torch.tensor([[2.0, 3.0]]),
        torch.tensor([[4.0], [5.0]]),
        auto_mapping=mapping,
        task_type="CAUSAL_LM",
    )
    write_json(base / "config.json", dict(vocab_size=2))
    parent = {name + ".weight": torch.eye(2) for name in projections}
    parent[WEIGHT] = torch.eye(2)
    save_file(parent, base / "model.safetensors")
    pin_checkpoint(base, source=config["base_model_name_or_path"])
    output = domain.convert(base, source, tmp_path, normalize=domain._normalize_adapter, matrices=196)
    merged = load_file(next(output.glob("*.safetensors")))
    assert torch.equal(merged.pop(WEIGHT), parent[WEIGHT])
    assert len(merged) == 196
    assert all(t.tolist() == [[17.0, 24.0], [20.0, 31.0]] for t in merged.values())
    with pytest.raises(ValueError, match="mapping"):
        domain._normalize_adapter(dict(config, auto_mapping=dict(mapping, unknown=True)))
    write_json(source / "adapter_config.json", dict(config, use_dora=True))
    stage = tmp_path / "retry"
    stage.mkdir()
    with pytest.raises(ValueError, match="Unsupported"):
        domain.convert(base, source, stage, normalize=domain._normalize_adapter, matrices=196)


def test_all_sources_have_pinned_parent_and_stage():
    pins = domain._sources()
    assert pins.keys() == set(domain.SLUGS) | set(domain.PARENTS.values())
    assert read_json(domain.PINS)["staged"].keys() == pins.keys()
    assert domain._raw(pins["unsloth"]) != domain._raw(pins["qwen"])
    assert domain._raw(pins["unsloth"]).name == "unsloth-Qwen3-0.6B"
