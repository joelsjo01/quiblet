"""Check projection sharing on CPU. The MLX replay checks numerical equivalence."""

import importlib.util
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def projections(monkeypatch):
    # Isolate the MLX imports so these tests also run in the host interpreter.
    nn = SimpleNamespace(Module=object, Embedding=type("Embedding", (), {}))
    for name, module in {
        "mlx": SimpleNamespace(core=np, nn=nn),
        "mlx.core": np,
        "mlx.nn": nn,
        "mlx_lm.models.qwen3_5": SimpleNamespace(TextModel=None, TextModelArgs=None),
        "mlx_lm.tokenizer_utils": SimpleNamespace(load=None),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    path = Path(__file__).resolve().parents[1] / "quiblet/bonsai.py"
    spec = importlib.util.spec_from_file_location("quiblet._rotation_fixture", path)
    bonsai = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bonsai)

    def matrix():
        layout = {"path": "p", "block": 512, "embedding": False, "dtype": "float16"}
        weights = {
            "p.weight": np.zeros((1, 64), np.uint32),
            "p.signs": np.ones(1024),
            "p.scales": np.ones((1, 8)),
            "p.biases": np.zeros((1, 8)),
        }
        return bonsai.RotatedMatrix(layout, weights, SimpleNamespace(weight=np.empty((1, 1024))))

    # Each fresh computation gets a distinct object, even for equal-valued inputs.
    def transform(self, x, *, inverse):
        return SimpleNamespace(source=self, x=x, inverse=inverse)

    monkeypatch.setattr(bonsai.RotatedMatrix, "_transform", transform)
    q, k, v, gate, up, qkv, z = (matrix() for _ in range(7))
    attention = SimpleNamespace(q_proj=q, k_proj=k, v_proj=v)
    linear = SimpleNamespace(in_proj_qkv=qkv, in_proj_z=z)
    model = SimpleNamespace(
        layers=[
            SimpleNamespace(
                is_linear=False, self_attn=attention, mlp=SimpleNamespace(gate_proj=gate, up_proj=up)
            ),
            SimpleNamespace(
                is_linear=True, linear_attn=linear, mlp=SimpleNamespace(gate_proj=matrix(), up_proj=matrix())
            ),
        ]
    )
    return bonsai, model, (q, k, v), (gate, up), (qkv, z)


def test_ordered_groups_reuse_once_and_remain_independent(projections):
    bonsai, model, attention, mlp, linear = projections
    bonsai._link_rotations(model)
    x = np.arange(1024)
    groups = (attention, mlp, linear)
    pending = [group[0].rotate(x, inverse=False) for group in groups]
    for (head, *rest), result in zip(groups, pending, strict=True):
        assert result.source is head
        assert all(p.rotate(x, inverse=False) is result for p in rest)
        assert rest[-1].rotate(x, inverse=False) is not result


def test_changed_inputs_and_skipped_projections_recompute(projections):
    bonsai, model, (q, k, v), *_ = projections
    bonsai._link_rotations(model)
    x = np.arange(1024)
    y = x.copy()
    q.rotate(x, inverse=False)
    assert k.rotate(y, inverse=False).x is y
    assert v.rotate(x, inverse=False).source is v
    q.rotate(x, inverse=False)
    assert v.rotate(x, inverse=False).source is v
    assert k.rotate(x, inverse=False).source is k
    q.rotate(x, inverse=False)
    assert k.rotate(x, inverse=True).inverse
    assert k.rotate(x, inverse=False).source is k


def test_pending_rotation_stays_on_its_thread(projections):
    bonsai, model, _, (gate, up), _ = projections
    bonsai._link_rotations(model)
    x = np.arange(1024)
    result = gate.rotate(x, inverse=False)
    with ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(up.rotate, x, inverse=False).result().source is up
    assert up.rotate(x, inverse=False) is result


@pytest.mark.parametrize("difference", ["block", "unrotated", "embedding", "width", "dtype", "sign"])
def test_incompatible_projection_disables_whole_group(projections, difference):
    bonsai, model, (q, k, v), (gate, up), _ = projections
    if difference == "block":
        v.block = 1024
    elif difference == "unrotated":
        v.block = 0
        del v.signs
    elif difference == "embedding":
        v.embedding = True
    elif difference == "width":
        v.signs = v.signs[:512]
    elif difference == "dtype":
        v.signs = v.signs.astype(np.float16)
    else:
        v.signs[-1] *= -1
    bonsai._link_rotations(model)
    x = np.arange(1024)
    for p in (q, k, v):
        assert p.rotate(x, inverse=False).source is p
    assert gate.rotate(x, inverse=False) is up.rotate(x, inverse=False)
