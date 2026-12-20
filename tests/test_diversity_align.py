"""Coordinate alignment tests exercise the portable script via the public lab surface."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from tools import constructed_sources


@pytest.fixture
def repair(monkeypatch):
    weights = {"reference": {}, "updated": {}}
    case = SimpleNamespace(indices=weights, weight=lambda key, role="updated": weights[role][key])
    monkeypatch.setitem(sys.modules, "lab", SimpleNamespace(ResearchCase=lambda _: case))
    script = Path(constructed_sources.__file__).parent / "diversity_programs/align.py"
    spec = importlib.util.spec_from_file_location("repair", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, weights


def _tensor_pair(weights, *, duplicate_gate=False, inconsistent=False):
    rng = torch.Generator().manual_seed(7)
    perm = torch.randperm(14, generator=rng)
    expected = {}
    for part in ("up", "gate", "down"):
        name = f"model.layers.0.mlp.{part}_proj.weight"
        ref = torch.randn((14, 32), generator=rng)
        if duplicate_gate and part == "gate":
            ref[1] = ref[0]
        if part == "down":
            ref = ref.T
        ref = ref.half().contiguous()
        target = (ref + 0.02 * torch.randn(ref.shape, generator=rng)).half()
        actual = target.index_select(int(part == "down"), perm)
        weights["reference"][name] = ref
        weights["updated"][name] = target if inconsistent and part == "up" else actual
        expected[name] = ((ref.float() + target.float()) * 0.5).half()
    norm = "model.norm.weight"
    weights["reference"][norm] = torch.ones(32).half()
    weights["updated"][norm] = torch.arange(32).half()
    expected[norm] = (torch.arange(32) + 1).mul(0.5).half()
    return expected


@pytest.mark.parametrize("duplicate_gate", [False, True])
def test_reorders_mlp_pairs_before_blending(repair, tmp_path, duplicate_gate):
    module, weights = repair
    expected = _tensor_pair(weights, duplicate_gate=duplicate_gate)
    snapshot = {k: v.clone() for k, v in weights["updated"].items()}
    output = load_file(module.investigate(None, tmp_path))
    assert output.keys() == expected.keys()
    for key in expected:
        assert torch.equal(output[key], expected[key])
        assert torch.equal(weights["updated"][key], snapshot[key])


def test_ambiguous_neurons_never_published(repair, tmp_path):
    module, weights = repair
    _tensor_pair(weights)
    for tensor in weights["updated"].values():
        if tensor.ndim == 2:
            tensor[:] = 1
    with pytest.raises(ValueError, match="Ambiguous"):
        module.investigate(None, tmp_path)
    assert not list(tmp_path.iterdir())


def test_unpaired_gate_permutation_is_rejected(repair, tmp_path):
    module, weights = repair
    _tensor_pair(weights, inconsistent=True)
    with pytest.raises(ValueError, match="Inconsistent"):
        module.investigate(None, tmp_path)
    assert not list(tmp_path.iterdir())


def test_no_many_to_one_or_weak_correspondences(repair):
    module, _ = repair
    ref = torch.eye(4)
    assert module._match(ref, torch.zeros_like(ref)) is None
    ref[1] = ref[0]
    assert module._match(ref, torch.eye(4)) is None
    with pytest.raises(ValueError):
        module._match(ref, ref[:2])
