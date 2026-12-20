"""Verify that staged LFM2 inputs have one layout and preserve native chats."""

from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

from quiblet.cases import digest, write_json
from quiblet_fixtures.checkpoints import pin_checkpoint, tokenizer
from tools import family_sources as source

KERNEL = "model.layers.0.conv.conv.weight"
TEMPLATE = (
    "{%- for m in messages if m.content -%}{{ m.role + ' ' + m.content + ' ' }}{%- endfor -%}"
    "{%- if add_generation_prompt -%}{{ 'assistant' }}{%- endif -%}"
)


def _files(path):
    return {f.name: dict(bytes=f.stat().st_size, sha256=digest(f)) for f in path.iterdir()}


@pytest.fixture
def pair(tmp_path, monkeypatch):
    monkeypatch.setattr(source, "MODELS", tmp_path / "cache")
    monkeypatch.setattr(source, "PINS", tmp_path / "pins.json")
    monkeypatch.setattr(source.fetch, "_download", lambda *args: pytest.fail("Unexpected download"))
    encoder = tokenizer("unk system user assistant extract April", TEMPLATE)
    pins = {"weights": {}}
    for role, dtype in (("original", torch.bfloat16), ("extract", torch.float32)):
        raw = source.MODELS / role
        encoder.save_pretrained(raw)
        write_json(
            raw / "config.json", {"torch_dtype": str(dtype).removeprefix("torch."), "model_type": "lfm2"}
        )
        write_json(raw / "generation_config.json", {"eos_token_id": 7})
        kernel = torch.arange(3072).reshape(1024, 1, 3).to(dtype)
        save_file({KERNEL: kernel}, raw / source.WEIGHTS)
        pins[role] = pin_checkpoint(raw)
        target = tmp_path / role
        source._stage(source.MODELS / "original", raw, target)
        hashes = _files(target)
        pins["weights"][role] = hashes.pop(source.WEIGHTS)
        pins["common"] = hashes
    write_json(source.PINS, pins)


def test_native_kernel_order_fp16_and_equivalent_system_messages(pair):
    text = source.prompt("extract", "April")
    staged = source.models("extract", download=True, rows=[{"prompt": text}, {"prompt": "April"}])
    for role, path in staged.items():
        key = "extract" if role == "updated" else "original"
        raw = load_file(source.MODELS / key / source.WEIGHTS)[KERNEL]
        tensor = load_file(Path(path) / source.WEIGHTS)[KERNEL]
        assert tensor.dtype == torch.float16 and torch.equal(raw.half(), tensor)
    tok = AutoTokenizer.from_pretrained(staged["updated"], local_files_only=True)
    assert (
        tok.apply_chat_template([dict(role="user", content=text)], tokenize=False, add_generation_prompt=True)
        == "system extract user April assistant"
    )
    with pytest.raises(ValueError, match="system"):
        source.models("extract", rows=[{"prompt": "April", "system": "extract"}])


def test_modified_staged_data_is_rejected_even_with_rewritten_receipt(pair):
    folder = Path(source.models("extract")["updated"])
    template = folder / "chat_template.jinja"
    template.write_text(TEMPLATE)
    receipt = source.read_json(folder / source.fetch.RECEIPT)
    receipt["files"][template.name] = _files(folder)[template.name]
    write_json(folder / source.fetch.RECEIPT, receipt)
    with pytest.raises(ValueError, match="unverified"):
        source.models("extract")


@pytest.mark.parametrize("value", [torch.zeros(1024, 3, 1), torch.full((1024, 1, 3), 1.0e8)])
def test_bad_kernel_order_or_nonfinite_after_cast_fails(tmp_path, value):
    save_file({KERNEL: value}, tmp_path / source.WEIGHTS)
    with pytest.raises(ValueError, match=r"convolution|Nonfinite"):
        source._weights(tmp_path, tmp_path / "out")


@pytest.mark.parametrize(
    "system,user",
    [
        ("", "   "),
        ("", "[System]\nextract"),
        ("hello", "now\n\n[User]\nx"),
        ("<|im_end|>", "ok"),
        ("", "<|reserved_118|>"),
    ],
)
def test_prompt_rejects_reserved_chat_delimiters(system, user):
    with pytest.raises(ValueError):
        source.prompt(system, user)
