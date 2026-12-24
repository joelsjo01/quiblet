"""Host invariants and explicit MLX check with synthetic labels on the real local checkpoint.

Run the GPU check with .venv-mlx/bin/python -B -m tests.test_edit_optimizer
"""

import math
import tempfile
from pathlib import Path

from quiblet import investigator as gen
from quiblet.learning import study
from tools.edit_study import optimizer as opt


def test_disjoint_causal_positions_and_offsets():
    row = dict(prompt=[1, 2], tokens=[3, 4, 5, 6, 7, 8], mask=[True, False, True, True, True, True])
    positions, tokens = opt._labels(row)
    assert positions == [1, 3, 4, 5, 6] and tokens == [3, 5, 6, 7, 8]
    spans = [(tokens[sl], offset) for sl, offset in opt._spans(positions, 3)]
    assert spans == [([3], 1), ([5, 6, 7], 3), ([8], 6)]


def test_reject_stale_job_and_overflow(update):
    import pytest

    folder, job, _ = update
    dims = gen.read(folder / "model/config.json")
    dims["text_config"]["vocab_size"] = 100
    gen.write(folder / "model/config.json", dims)
    job["settings"].update(opt.SETTINGS)
    job["config"].update(team=dict(max_prompt_tokens=6), device_context_tokens=8)
    row = job["items"][0]
    row["weight"] = 1.0
    opt.validate(job)
    with pytest.raises(ValueError, match="paired SFT"):
        opt.validate(dict(job, optimizer={}))
    with pytest.raises(ValueError, match="supervision mask"):
        opt.validate(dict(job, items=[dict(row, mask=[1, 0, 1])]))
    with pytest.raises(ValueError, match="context"):
        opt.validate(dict(job, items=[dict(row, prompt=[1] * 6)]))


def _synthetic():
    p = Path("data/cache/investigators/bonsai-2.5-27b-mlx").resolve()
    cfg = gen.read("configs/investigator_bonsai_from_scratch.json")
    cfg.update(
        prefill_step_size=4,
        team=dict(max_prompt_tokens=128),
        quantized_kv_start=16384,
        device_context_tokens=65536,
    )
    manifest = gen.sha(p / "quiblet-manifest.json")
    plan = dict(config=cfg, model=str(p), settings=dict(opt.SETTINGS, sft_lr=opt.SETTINGS["lr"]))
    rows = [
        dict(
            prompt=[123, 264, 710, 1234] * 3,
            tokens=[910, 611, 88, 247, 248046, 123],
            mask=[True, False, True, True, True, True],
            case="x",
            weight=0.5,
        ),
        dict(
            prompt=[123, 264, 710, 1234] * 4,
            tokens=[210, 616, 88, 247, 248046, 123],
            mask=[False, False, False, True, True, True],
            case="x",
            weight=0.5,
        ),
    ]
    base = dict(rank=8, base=manifest, sha256=manifest, adapter=None)
    return study.update_job(plan, "sft", dict(policy=base), rows)


def _numeric():
    import mlx.core as mx
    import numpy as np

    from quiblet.bonsai import load_text
    from quiblet.learning import adapter

    job = _synthetic()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp).resolve()
        path = folder / "job.json"
        gen.write(path, job)
        opt.run(path, gen.sha(path))
        result = gen.read(folder / "fit.json")
        opt.verify(path, result, job)
        assert result["features"][1]["reused_prompt"] == 8
        data = adapter.load_training_tensors(opt._cache(folder, 1))
        model, _ = load_text(job["model"])
        args = model.args
        replay = opt.Replay(model)
        row = job["items"][1]
        tokens = row["prompt"] + row["tokens"][:-1]

        def native():
            cache = model.make_cache()
            logits = []
            for i in range(0, len(tokens), 4):
                z = model(mx.array([tokens[i : i + 4]]), cache=cache)
                mx.eval(z, [entry.state for entry in cache])
                logits.append(z[0])
            return mx.concatenate(logits)[data["positions"]]

        before = native()
        initial = adapter.factors(
            args.hidden_size,
            args.intermediate_size,
            seed=1,
            query_width=args.num_attention_heads * args.head_dim,
            **opt.ARMS["query"],
        )
        initial_tap = adapter.attach(model, initial)
        assert mx.array_equal(before, native()).item()
        params = adapter.load_factors(result["policies"]["query"], args)
        # Native query projections are interleaved by head. Verify the untouched
        # gate independently, then install the reloaded factors for full inference.
        attn = model.layers[-1].self_attn
        x = replay.norm(data["h"][None])
        shape = (1, len(data["h"]), args.num_attention_heads, 2, args.head_dim)
        frozen = attn.q_proj.base(x).reshape(shape)
        attn.q_proj.factors = params
        for name in adapter.PROJECTIONS:
            getattr(model.layers[-1].mlp, name + "_proj").factors = params
        current = attn.q_proj(x).reshape(shape)
        assert mx.array_equal(current[..., 1, :], frozen[..., 1, :]).item()
        assert not mx.array_equal(current[..., 0, :], frozen[..., 0, :]).item()
        after = native()
        assert initial_tap.last is not None and not mx.array_equal(before, after).item()
        inputs = (data["h"], data["k"], data["v"], data["positions"][0].item())
        for label, p, z in (("zero", initial, before), ("trained", params, after)):
            error = mx.max(mx.abs(z - replay(p, *inputs))).item()
            print(label, "max logit error", error)
            assert error < 1e-3

        grad = mx.grad(opt._loss)(params, replay, *inputs, data["tokens"], 1.0 / len(data["tokens"]))

        def independent_ce(p):
            x = np.asarray(replay(p, *inputs)).astype(np.float64)
            x -= x.max(axis=1, keepdims=True)
            return (np.log(np.exp(x).sum(axis=1)) - x[np.arange(len(x)), data["tokens"].tolist()]).mean()

        for name, step in (("query_a", 0.03), ("query_b", 0.001)):
            norm = mx.linalg.norm(grad[name]).item()
            assert 0 < norm < math.inf
            delta = step * grad[name] / norm
            numeric = (
                independent_ce({**params, name: params[name] + delta})
                - independent_ce({**params, name: params[name] - delta})
            ) / (2 * step)
            print(name, "slope", norm, "finite difference", numeric)
            assert math.isclose(norm, numeric, rel_tol=0.02)
        print("peak MLX bytes", mx.get_peak_memory())


if __name__ == "__main__":
    _numeric()
