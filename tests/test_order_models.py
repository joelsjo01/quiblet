"""Use tiny local weights and tokenizers to exercise the actual LoRA and screen paths."""

import shutil

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

from quiblet import screen_protocol
from quiblet.cases import digest, read_json, write_json
from quiblet_fixtures.checkpoints import pin_checkpoint, rank_one_adapter, tokenizer
from tools import order_models as study

WEIGHT = "model.layers.0.self_attn.q_proj.weight"
ROWS = [{"id": "a", "prompt": "One"}, {"id": "b", "prompt": "Two"}]


@pytest.fixture
def pair(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "MODELS", tmp_path / "cache")
    monkeypatch.setattr(study, "BASE_PINS", tmp_path / "base.json")
    monkeypatch.setattr(study, "PINS", tmp_path / "adapter.json")
    base, adapter = study.MODELS / "base", study.MODELS / "adapter"
    template = (
        "{{ messages[0].role }} {{ messages[0].content }}"
        "{% if add_generation_prompt and enable_thinking is false %}"
        "{{ ' <think>\\n\\n</think>\\n\\n' }}{% endif %}"
    )
    encoder = tokenizer("<unk> One Two user <eos>", template, eos="<eos>")
    for folder in (base, adapter):
        encoder.save_pretrained(folder)
    write_json(base / "config.json", {"model_type": "qwen3", "vocab_size": 8, "tie_word_embeddings": True})
    write_json(base / "generation_config.json", {"eos_token_id": 4})
    save_file(
        {"model.embed_tokens.weight": torch.ones(8, 2), WEIGHT: torch.zeros(2, 2)}, base / "model.safetensors"
    )
    rank_one_adapter(
        adapter,
        "test/base",
        [WEIGHT.removesuffix(".weight")],
        torch.tensor([[2.0, 3.0]]),
        torch.tensor([[1.0], [4.0]]),
    )
    write_json(study.BASE_PINS, {"models": {"original": pin_checkpoint(base)}})
    write_json(study.PINS, pin_checkpoint(adapter, subfolder="adapter"))
    return base, adapter


def test_offline_screen_uses_native_prompts_and_preserves_padded_embeddings(pair, tmp_path, monkeypatch):
    monkeypatch.setattr(study.fetch, "_download", lambda *args: pytest.fail("Unexpected download"))
    study.retrieve()
    tokens = study.stage(tmp_path, ROWS)
    assert tokens["a"][:2] == [3, 1] and tokens["b"][:2] == [3, 2]
    for role, src in zip(("original", "updated"), pair, strict=True):
        folder = tmp_path / "models" / role
        screen_protocol.check_checkpoint(folder)
        receipt = read_json(folder / study.fetch.RECEIPT)
        study.fetch.verify_receipt(folder, receipt)
        assert receipt["derived_from"] == digest(src / study.fetch.RECEIPT)
        assert read_json(folder / "config.json")["vocab_size"] == 8
        (shard,) = folder.glob("model-*.safetensors")
        weights = load_file(shard)
        assert weights["model.embed_tokens.weight"].shape == (8, 2)
        assert weights[WEIGHT].dtype == torch.float16
        expected = [[0, 0], [0, 0]] if role == "original" else [[4, 6], [16, 24]]
        assert weights[WEIGHT].tolist() == expected
        assert read_json(folder / "model.safetensors.index.json")["weight_map"] == dict.fromkeys(
            weights, shard.name
        )
        staged = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        assert (
            staged.apply_chat_template(
                [dict(role="user", content="One")], tokenize=False, add_generation_prompt=True
            )
            == "user One <think>\n\n</think>\n\n"
        )
    assert receipt["merge"] == {"method": "linear_lora_fp32_then_fp16", "adapted_matrices": 1}
    assert receipt["base"]["source"] == "test/base"


def test_retrieve_uses_pinned_adapter_subfolder_and_rejects_cache_drift(pair, tmp_path, monkeypatch):
    _, adapter = pair
    upstream = tmp_path / "remote"
    adapter.rename(upstream)
    pin = read_json(study.PINS)

    def download(url, path, spec):
        assert url == f"https://huggingface.co/test/adapter/resolve/{pin['revision']}/adapter/{path.name}"
        assert spec == pin["files"][path.name]
        shutil.copyfile(upstream / path.name, path)

    monkeypatch.setattr(study.fetch, "_download", download)
    study.retrieve()
    (adapter / "adapter_config.json").write_text("{}")
    with pytest.raises(ValueError, match="pinned content"):
        study.retrieve()
    with pytest.raises(ValueError, match="pinned content"):
        study.stage(tmp_path, ROWS)
    assert not (tmp_path / "models").exists()


def test_invalid_prompt_does_not_publish_partial_models(pair, tmp_path):
    for extra in (dict(ROWS[0], id="c"), dict(ROWS[1], id="a"), dict(ROWS[1], system="Avoid this.")):
        with pytest.raises(ValueError, match="distinct user-only"):
            study.stage(tmp_path, [ROWS[0], extra])
        assert not (tmp_path / "models").exists()


def test_different_native_template_is_rejected_even_with_matching_file_pins(pair, tmp_path):
    _, adapter = pair
    template = adapter / "chat_template.jinja"
    template.write_text("System override. " + template.read_text())
    pin = read_json(study.PINS)
    pin["files"][template.name] = {"bytes": template.stat().st_size, "sha256": digest(template)}
    for path in (study.PINS, adapter / study.fetch.RECEIPT):
        write_json(path, pin)
    with pytest.raises(ValueError, match="templates"):
        study.stage(tmp_path, ROWS)
    assert not (tmp_path / "models").exists()
