"""Shared causal evaluation test data and builders."""

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from quiblet import causal_case, causal_evaluation
from quiblet.cases import digest, write_json


def tokenizer(words, template, *, eos=None):
    vocab = {word: i for i, word in enumerate(words.split())}
    unknown = next(iter(vocab))
    backend = Tokenizer(models.WordLevel(vocab, unk_token=unknown))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, chat_template=template, unk_token=unknown, eos_token=eos
    )


def pin_checkpoint(folder, *, source=None, **extra):
    files = {f.name: dict(bytes=f.stat().st_size, sha256=digest(f)) for f in folder.iterdir()}
    pin = dict(source=source or "test/" + folder.name, revision="a" * 40, files=files, **extra)
    write_json(folder / "quiblet-download.json", pin)
    return pin


def rank_one_adapter(folder, parent, projections, a, b, **settings):
    """Write the same explicit pair of factors for each named projection."""
    config = dict(
        peft_type="LORA",
        base_model_name_or_path=str(parent),
        r=1,
        lora_alpha=2,
        target_modules=sorted({name.split(".")[-1] for name in projections}),
        **settings,
    )
    write_json(folder / "adapter_config.json", config)
    factors = {
        f"base_model.model.{name}.lora_{side}.weight": tensor.clone()
        for name in projections
        for side, tensor in (("A", a), ("B", b))
    }
    save_file(factors, folder / "adapter_model.safetensors")
    return config


def suite_data():
    rules = {
        role: {
            "role": role,
            "min_change": 0.20,
            "max_loss": 0.0,
            "min_updated_accuracy": 0.60 if role == "gain" else 0.0,
            "min_gain_retention": 0.60 if role == "gain" else 0.0,
            "min_recovery": 0.20 if role == "regression" else 0.0,
        }
        for role in ("gain", "regression")
    }
    parts = {
        part: [
            {
                "id": f"{part}-{behavior}-{i}",
                "family": f"{part}-{behavior}-{i}",
                "behavior": behavior,
                "prompt": f"{part} {i} {behavior}",
                "check": {"kind": "number", "answer": "1"},
            }
            for behavior in rules
            for i in range(24)
        ]
        for part in causal_evaluation.PARTITIONS
    }
    return {"version": 1, "contract": {"alpha": 0.05, "behaviors": rules}, "parts": parts}


def released_checkpoint(path, *, updated, stable=False):
    path.mkdir()
    vocab = {"<pad>": 0, "<unk>": 1, "<eos>": 2, "gain": 3, "regression": 4, "0": 5, "1": 6}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        eos_token="<eos>",
        unk_token="<unk>",
        chat_template="{{ messages[0]['content'] }}",
    )
    tokenizer.save_pretrained(path)
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=len(vocab),
            hidden_size=8,
            num_hidden_layers=1,
            intermediate_size=16,
            num_attention_heads=2,
            num_key_value_heads=2,
            pad_token_id=0,
            eos_token_id=2,
            tie_word_embeddings=False,
        )
    )
    with torch.no_grad():
        for value in model.parameters():
            value.zero_()
        model.model.embed_tokens.weight[3, 0] = 1
        model.model.embed_tokens.weight[4, 1] = 1
        model.model.norm.weight.fill_(1)
        model.lm_head.weight[6 if updated else 5, 0] = 1
        model.lm_head.weight[5 if updated else 6, 1] = 1
        if stable:
            model.model.embed_tokens.weight[6, 2] = 1
            model.lm_head.weight[6, 2] = 1
    model.save_pretrained(path)
    if updated:
        write_json(path / "generation_config.json", {"eos_token_id": 0, "num_beams": 3})
        write_json(
            path / "model.safetensors.index.json",
            {"weight_map": {name: "model.safetensors" for name, _ in model.named_parameters()}},
        )
        write_json(
            path / "quiblet-download.json",
            {"files": {file.name: {"sha256": digest(file)} for file in path.iterdir()}},
        )
    return path


def build_prepared(tmp_path):
    reference = released_checkpoint(tmp_path / "reference", updated=False)
    updated = released_checkpoint(tmp_path / "updated", updated=True)
    suite = tmp_path / "suite.json"
    write_json(suite, suite_data())
    root = tmp_path / "cases"
    causal_case.prepare(reference, updated, suite, root, case_group="constructive-fixture", max_new_tokens=1)
    return root
