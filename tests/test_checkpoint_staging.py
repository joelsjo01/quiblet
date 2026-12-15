import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from quiblet import causal_case
from quiblet.cases import read_json, write_json
from test_causal_evaluation import released_checkpoint, suite_data


def test_linear_adapter_stages_against_its_declared_parent(tmp_path):
    reference = released_checkpoint(tmp_path / "reference", updated=False)
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    config = {"peft_type": "LORA", "base_model_name_or_path": str(reference), "r": 1, "lora_alpha": 2,
              "target_modules": ["q_proj"]}
    write_json(adapter / "adapter_config.json", config)
    name = "model.layers.0.self_attn.q_proj"
    prefix = "base_model.model." + name
    a = torch.arange(8, dtype=torch.float32)[None, :] / 8
    b = torch.arange(8, dtype=torch.float32)[:, None] / 16
    save_file({prefix + ".lora_A.weight": a, prefix + ".lora_B.weight": b}, adapter / "adapter_model.safetensors")
    suite = tmp_path / "suite.json"
    write_json(suite, suite_data())
    cases = tmp_path / "cases"
    causal_case.prepare(reference, adapter, suite, cases, case_group="fixture", max_new_tokens=1, blind_start=True)
    bundle = cases / "update/bundle"
    lab = causal_case.causal_lab.ResearchCase(bundle)
    x = torch.tensor([1., -1., 1., -1., 1., -1., 1., -1.])
    weight = lab.weight(name + ".weight", "reference").float()
    unmerged = weight @ x + 2 * (b @ (a @ x))
    assert torch.equal(lab.weight(name + ".weight", "updated").float() @ x, unmerged)
    assert read_json(cases / "update/private.json")["sources"]["update"]["merge"]["adapted_matrices"] == 1
    assert not any(bundle.rglob("adapter*"))
    for extra, expected in [({"base_model_name_or_path": "unrelated/base"}, "declared base"),
                            ({"use_dora": True}, "Unsupported linear LoRA")]:
        write_json(adapter / "adapter_config.json", {**config, **extra})
        with pytest.raises(ValueError, match=expected):
            causal_case.prepare(reference, adapter, suite, tmp_path / "bad", case_group="fixture",
                                max_new_tokens=1, blind_start=True)
        assert not (tmp_path / "bad").exists()


def test_tied_head_is_compared_before_downcasting(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    config = {"tie_word_embeddings": True, "_name_or_path": "/private/publisher/label"}
    write_json(source / "config.json", config)
    write_json(source / "tokenizer_config.json", {"name_or_path": "/private/publisher/label", "model_max_length": 8})
    inputs = torch.ones(2, 2)
    save_file({"model.embed_tokens.weight": inputs}, source / "embedding.safetensors")
    save_file({"lm_head.weight": inputs}, source / "head.safetensors")
    weights = {"lm_head.weight": "head.safetensors", "model.embed_tokens.weight": "embedding.safetensors"}
    write_json(source / "model.safetensors.index.json", {"weight_map": weights})
    staged = tmp_path / "staged"
    _, parameters = causal_case._stage_checkpoint(source, staged, vocabulary=2)
    assert set(parameters) == {"model.embed_tokens.weight"}
    assert read_json(staged / "config.json") == {"vocab_size": 2, "tie_word_embeddings": True, "dtype": "float16"}
    assert read_json(staged / "tokenizer_config.json") == {"model_max_length": 8}
    index = read_json(staged / "model.safetensors.index.json")["weight_map"]
    with safe_open(staged / index["model.embed_tokens.weight"], framework="pt") as data:
        assert torch.equal(data.get_tensor("model.embed_tokens.weight"), inputs.half())
    # One ULP at original precision vanishes when both values are cast to FP16.
    other = torch.nextafter(inputs, torch.full_like(inputs, 2.))
    save_file({"lm_head.weight": other}, source / "head.safetensors")
    with pytest.raises(ValueError, match="Tied head and input embedding differ"):
        causal_case._stage_checkpoint(source, tmp_path / "unequal", vocabulary=2)
