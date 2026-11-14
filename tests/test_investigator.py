import hashlib
import json

import pytest

from quiblet.investigator import extract_program, verify_model, generation_allowance


CODE = "def investigate(api):\n    return {'patch_id': 'unchanged'}\n"
BLOCK = "```python\n" + CODE + "```"


def test_capability_generation_can_use_entire_native_context():
    config = {'generation_policy': 'native_context', 'max_tokens': None,
              'max_context_tokens': None}
    model = {'text_config': {'max_position_embeddings': 262144}}
    assert generation_allowance(config, model, 1200) == (260944, 262144)
    with pytest.raises(ValueError, match='native context'):
        generation_allowance(config, model, 262144)


def test_historical_generation_budget_remains_enforced():
    config = {'max_tokens': 8192, 'max_context_tokens': 16384}
    assert generation_allowance(config, {}, 1200) == (8192, 16384)
    with pytest.raises(ValueError, match='context budget'):
        generation_allowance(config, {}, 9000)


@pytest.mark.parametrize("kind,raw", [
    ("qwen", "Reasoning with ```python\nraise Exception()\n```\n</think>\n" + BLOCK + "<|im_end|>"),
    ("gemma", "<|channel>thought\nReasoning with ```python\nraise Exception()\n```\n<channel|>\n" + BLOCK + "<turn|>"),
])
def test_only_final_program_is_extracted(kind, raw):
    assert extract_program(raw, kind, "stop") == CODE


@pytest.mark.parametrize("kind,raw,reason", [
    ("qwen", BLOCK, "stop"),
    ("qwen", "</think>" + BLOCK, "length"),
    ("gemma", "<|channel>thought" + BLOCK, "stop"),
    ("gemma", "<channel|><|channel>thought" + BLOCK, "stop"),
    ("qwen", "</think>" + BLOCK + BLOCK, "stop"),
    ("qwen", "</think>" + BLOCK + "</think>", "stop"),
    ("qwen", "</think><think>" + BLOCK, "stop"),
    ("gemma", "<|channel>thought\nDone<channel|><|channel>thought\n" + BLOCK, "stop"),
    ("qwen", "</think>```python\ndef investigate(api):\n", "stop"),
    ("qwen", "</think>```python\nasync def investigate(api):\n    pass\n```", "stop"),
    ("qwen", "</think>```python\ndef investigate(api, secret):\n    pass\n```", "stop"),
])
def test_incomplete_ambiguous_or_invalid_program_is_rejected(kind, raw, reason):
    with pytest.raises((ValueError, SyntaxError)):
        extract_program(raw, kind, reason)


def model_fixture(tmp_path):
    contents = {"config.json": "{}", "tokenizer.json": "{}", "tokenizer_config.json": "{}",
                "chat_template.jinja": "template", "weights.safetensors": "fake weights",
                "model.safetensors.index.json": json.dumps({"weight_map": {"w": "weights.safetensors"}})}
    rows = []
    for name, value in contents.items():
        data = value.encode()
        (tmp_path / name).write_bytes(data)
        rows.append({"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                     "publisher_lfs_sha256": None})
    manifest = {"repository": "test/model", "revision": "pinned", "files": rows}
    (tmp_path / "quiblet-manifest.json").write_text(json.dumps(manifest))
    return manifest


def test_model_content_and_revision_are_verified(tmp_path):
    manifest = model_fixture(tmp_path)
    assert verify_model(tmp_path, manifest) == manifest
    with pytest.raises(ValueError, match="revision"):
        verify_model(tmp_path, dict(manifest, revision="other"))
    (tmp_path / "weights.safetensors").write_text("fake weightz")
    with pytest.raises(ValueError, match="artifact changed"):
        verify_model(tmp_path, manifest)


def test_unmanifested_loader_inputs_are_rejected(tmp_path):
    manifest = model_fixture(tmp_path)
    (tmp_path / "generation_config.json").write_text("{}")
    with pytest.raises(ValueError, match="Unmanifested"):
        verify_model(tmp_path, manifest)


def test_weight_index_cannot_load_unverified_shard(tmp_path):
    manifest = model_fixture(tmp_path)
    manifest["files"] = [r for r in manifest["files"] if r["path"] != "weights.safetensors"]
    (tmp_path / "quiblet-manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Unverified"):
        verify_model(tmp_path, manifest)
