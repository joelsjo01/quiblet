"""Small independent checks on the host-only checkpoint construction."""

from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from tools import constructed_sources as cs


def test_source_pins_are_complete():
    pins = cs.read_json(cs.PINS)
    assert pins["staged"].keys() == pins["pairs"].keys() == cs.LABELS.keys()
    assert set(pins["sources"]) == {k for pair in pins["pairs"].values() for k in pair}
    for key, sources in pins["pairs"].items():
        assert len(set(sources)) == len(sources) == (3 if key == "intent-compose" else 2)
        assert len(bytes.fromhex(pins["staged"][key])) == 32
        assert all(
            Path(pins["sources"][k]["directory"]).name == pins["sources"][k]["directory"] for k in sources
        )


def test_swapped_mlp_retains_function_but_requires_alignment_for_merging():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(4, 5))
    up, gate, down = rng.normal(size=(7, 5)), rng.normal(size=(7, 5)), rng.normal(size=(5, 7))

    def apply(u, g, d):
        z = x @ g.T
        return ((x @ u.T) * z / (1 + np.exp(-z))) @ d.T

    changed = [
        cs._transform("trace-reindex", "model.layers.0.mlp." + name + "_proj.weight", np.zeros_like(w), w)
        for name, w in zip(("up", "gate", "down"), (up, gate, down), strict=True)
    ]
    assert all(not np.array_equal(a, b) for a, b in zip(changed, (up, gate, down), strict=True))
    assert np.allclose(apply(*changed), apply(up, gate, down), atol=1e-12, rtol=1e-12)
    assert not np.allclose(apply(changed[0], gate, down), apply(up, gate, down))


@pytest.mark.parametrize(
    "slug,name,old",
    [
        ("import-graft", "model.layers.7.mlp.up_proj.weight", True),
        ("import-graft", "model.layers.8.mlp.up_proj.weight", False),
        ("judge-conflict", "model.layers.9.self_attn.k_proj.weight", True),
        ("judge-conflict", "model.layers.10.self_attn.k_proj.weight", False),
        ("judge-conflict", "model.layers.9.mlp.down_proj.weight", False),
        ("translate-cross", "model.layers.2.self_attn.v_proj.weight", True),
        ("translate-cross", "model.layers.2.self_attn.q_proj.weight", False),
    ],
)
def test_crossover_scope(slug, name, old):
    a, b = np.zeros(3), np.ones(3)
    assert np.array_equal(cs._transform(slug, name, a, b), a if old else b)


def test_adapter_composition_uses_common_origin():
    a, b, base = [np.array([value], dtype=np.float16) for value in (8, 21, 6)]
    assert cs._transform("intent-compose", "k", a, b, base).item() == 22
    with pytest.raises(ValueError):
        cs._transform("intent-compose", "k", a, b)
    with pytest.raises(ValueError):
        cs._transform("intent-compose", "k", a, b, np.ones(2))


def test_checkpoint_assembly_and_corruption_detection(tmp_path):
    inputs = []
    name = "model.embed_tokens.weight"
    for role in ("original", "updated"):
        folder = tmp_path / role
        folder.mkdir()
        cs.write_json(folder / "config.json", {"model_type": "qwen3", "tie_word_embeddings": True})
        cs.write_json(folder / "tokenizer.json", {"model": {"vocab": {str(x): x + 15 for x in range(10)}}})
        cs.write_json(folder / "generation_config.json", {"eos_token_id": 1})
        values = np.arange(32 * 8, dtype=np.float16).reshape(32, 8)
        save_file({name: values}, str(folder / "model.safetensors"))
        cs.write_json(folder / cs.fetch.RECEIPT, dict(files={}))
        inputs.append(folder)
    stage = tmp_path / "target"
    cs._stage("weather-digits", inputs, stage)
    pin = cs.digest(stage / cs.fetch.RECEIPT)
    cs._checked(stage, pin)
    weight = stage / "model.safetensors"
    result = load_file(str(weight))[name]
    assert np.array_equal(result, values[[*range(15), 22, 23, 24, *range(15, 22), *range(25, 32)]])
    assert np.array_equal(values, load_file(str(inputs[1] / "model.safetensors"))[name])
    with pytest.raises(ValueError):
        cs._checked(stage, "a" * 64)
    weight.write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        cs._checked(stage, pin)
