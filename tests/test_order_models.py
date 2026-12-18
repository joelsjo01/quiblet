"""Use tiny local weights and tokenizers to exercise the actual LoRA and screen paths."""
import shutil

import pytest
import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from quiblet import screen_protocol
from quiblet.cases import digest, read_json, write_json
from tools import order_models as study

WEIGHT = "model.layers.0.self_attn.q_proj.weight"
ROWS = [{"id": "a", "prompt": "One"}, {"id": "b", "prompt": "Two"}]


@pytest.fixture
def pair(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "MODELS", tmp_path / "cache")
    monkeypatch.setattr(study, "BASE_PINS", tmp_path / "base.json")
    monkeypatch.setattr(study, "PINS", tmp_path / "adapter.json")
    base, adapter = study.MODELS / "base", study.MODELS / "adapter"
    vocab = {"<unk>": 0, "One": 1, "Two": 2, "user": 3, "<eos>": 4}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    template = ("{{ messages[0].role }} {{ messages[0].content }}"
                "{% if add_generation_prompt and enable_thinking is false %}"
                "{{ ' <think>\\n\\n</think>\\n\\n' }}{% endif %}")
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", eos_token="<eos>",
                                       chat_template=template)
    for folder in (base, adapter):
        tokenizer.save_pretrained(folder)
    write_json(base / "config.json", {"model_type": "qwen3", "vocab_size": 8, "tie_word_embeddings": True})
    write_json(base / "generation_config.json", {"eos_token_id": 4})
    save_file({"model.embed_tokens.weight": torch.ones(8, 2), WEIGHT: torch.zeros(2, 2)},
              base / "model.safetensors")
    write_json(adapter / "adapter_config.json", {"base_model_name_or_path": "test/base", "peft_type": "LORA",
               "r": 1, "lora_alpha": 2, "target_modules": ["q_proj"]})
    prefix = "base_model.model." + WEIGHT.removesuffix("weight")
    save_file({prefix + "lora_A.weight": torch.tensor([[2., 3.]]),
               prefix + "lora_B.weight": torch.tensor([[1.], [4.]])}, adapter / "adapter_model.safetensors")

    def receipt(folder, **extra):
        files = {f.name: {"bytes": f.stat().st_size, "sha256": digest(f)} for f in folder.iterdir()}
        pin = dict(source="test/" + folder.name, revision="a" * 40, files=files, **extra)
        write_json(folder / study.fetch.RECEIPT, pin)
        return pin

    write_json(study.BASE_PINS, {"models": {"original": receipt(base)}})
    write_json(study.PINS, receipt(adapter, subfolder="adapter"))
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
        shard, = folder.glob("model-*.safetensors")
        weights = load_file(shard)
        assert weights["model.embed_tokens.weight"].shape == (8, 2)
        assert weights[WEIGHT].dtype == torch.float16
        expected = [[0, 0], [0, 0]] if role == "original" else [[4, 6], [16, 24]]
        assert weights[WEIGHT].tolist() == expected
        assert read_json(folder / "model.safetensors.index.json")["weight_map"] == dict.fromkeys(weights, shard.name)
        staged = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        assert staged.apply_chat_template([dict(role="user", content="One")], tokenize=False,
                                          add_generation_prompt=True) == "user One <think>\n\n</think>\n\n"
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


@pytest.mark.parametrize("extra", [{"id": "c", "prompt": "One"}, {"id": "a", "prompt": "Two"},
                                    {"id": "c", "prompt": "Two", "system": "Avoid this."}])
def test_invalid_prompt_does_not_publish_partial_models(pair, tmp_path, extra):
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
