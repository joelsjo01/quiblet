"""CPU stand-ins for the MLX boundary. No model or Metal device is required."""

import hashlib
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from quiblet import checkpoint_screen as screen, screen_engine as engine


@pytest.fixture
def cohort(tmp_path, monkeypatch):
    profile = {
        "models": {"original": "first", "updated": "second"},
        "packs": {"a": {"max_tokens": 1}, "b": {"max_tokens": 3}},
    }
    screen.save(
        tmp_path / "manifest.json", {"protocol": {"width": 24}, "profile": profile, "stop_ids": [7, 9]}
    )
    rows = [
        dict(id=pack, task="test", pack=pack, family=pack, split="development", tokens=[i, 1])
        for i, pack in enumerate(("a", "b"))
    ]
    state = SimpleNamespace(loaded=[], closed=False, reset=False, patch={"x": np.array([3.0])})

    def load(path, lazy):
        state.loaded.append((path, lazy))
        model = SimpleNamespace(
            parameters=lambda: {"x": np.array([0.0])},
            set_dtype=lambda dtype: None,
            load_weights=lambda items, strict: setattr(state, "replacements", dict(items)),
        )
        return model, SimpleNamespace(decode=lambda tokens, skip_special_tokens: str(tokens))

    class Generator:
        def __init__(self, model, **options):
            state.options = options

        def insert(self, prompts, max_tokens):
            state.request = prompts, max_tokens
            return [5, 6]

        def next_generated(self):
            return next(state.responses, [])

        def close(self):
            state.closed = True

    mx = SimpleNamespace(
        set_cache_limit=lambda n: None,
        reset_peak_memory=lambda: setattr(state, "reset", True),
        get_peak_memory=lambda: 42,
        eval=lambda parameters: None,
        load=lambda path: state.patch,
        float16=np.float16,
        floating=np.floating,
        issubdtype=np.issubdtype,
        isfinite=np.isfinite,
        all=np.all,
    )
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=mx))
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    monkeypatch.setitem(sys.modules, "mlx.utils", SimpleNamespace(tree_flatten=lambda d: d.items()))
    monkeypatch.setitem(sys.modules, "mlx_lm", SimpleNamespace(load=load))
    monkeypatch.setitem(sys.modules, "mlx_lm.generate", SimpleNamespace(BatchGenerator=Generator))
    state.responses = iter(
        [
            [
                SimpleNamespace(uid=6, token=9, finish_reason="stop"),
                SimpleNamespace(uid=5, token=4, finish_reason="length"),
            ]
        ]
    )
    out = tmp_path / hashlib.sha256(b"patch").hexdigest() / "fit"
    (out / "repaired").mkdir(parents=True)
    (out / "patch.safetensors").write_bytes(b"patch")
    return out, rows, state


@pytest.mark.parametrize(("width", "prefill"), [(6, 3), (24, 6)])
def test_one_queue_preserves_input_order_caps_and_per_id_termination(tmp_path, cohort, width, prefill):
    out, rows, state = cohort
    manifest = screen.read(tmp_path / "manifest.json")
    manifest["protocol"]["width"] = width
    screen.save(tmp_path / "manifest.json", manifest)
    engine.worker(tmp_path, out, "repaired", rows)
    assert state.loaded == [(str(screen.ROOT / "second"), True)]
    assert state.replacements["x"].dtype == np.float16
    assert state.closed and state.reset
    assert state.options == dict(
        completion_batch_size=width, prefill_batch_size=prefill, stop_tokens=[[7], [9]], prefill_step_size=256
    )
    assert state.request == ([[0, 1], [1, 1]], [1, 3])
    a, b = [screen.read(screen.answerfile(out, "repaired", row)) for row in rows]
    assert (a["tokens"], a["finish"]) == ([4], "length")
    assert (b["tokens"], b["finish"]) == ([], "stop")
    assert a["prompt_tokens"] == b["prompt_tokens"] == 2
    assert a["peak_gpu_bytes"] == b["peak_gpu_bytes"] == 42


def test_reject_mixed_cohorts_and_close_incomplete_generation(tmp_path, cohort):
    out, rows, state = cohort
    for bad in (
        [rows[0], rows[0]],
        [rows[0], dict(rows[1], split="heldout")],
        [dict(rows[0], partition="fit"), dict(rows[1], partition="verify")],
    ):
        with pytest.raises(ValueError, match="partition"):
            engine.worker(tmp_path, out, "original", bad)
    assert not state.loaded
    state.responses = iter([])
    with pytest.raises(ValueError, match="Incomplete"):
        engine.worker(tmp_path, out, "original", rows)
    assert state.closed and state.loaded == [(str(screen.ROOT / "first"), True)]


def test_invalid_width_never_falls_back_to_another_schedule(tmp_path, cohort):
    out, rows, state = cohort
    manifest = screen.read(tmp_path / "manifest.json")
    manifest["protocol"]["width"] = 12
    screen.save(tmp_path / "manifest.json", manifest)
    with pytest.raises(ValueError, match="width"):
        engine.worker(tmp_path, out, "updated", rows)
    assert not state.loaded


@pytest.mark.parametrize("bad", [None, {"other": [1.0]}, {"x": [1]}, {"x": [1.0, 2.0]}, {"x": [1e10]}])
def test_patch_requires_exact_digest_compatible_shapes_and_finite_fp16(tmp_path, cohort, bad):
    out, rows, state = cohort
    if bad is None:
        (out / "patch.safetensors").write_bytes(b"changed")
    else:
        state.patch = {k: np.array(v) for k, v in bad.items()}
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="replacement weight"):
        engine.worker(tmp_path, out, "repaired", rows)
    assert not hasattr(state, "replacements")
