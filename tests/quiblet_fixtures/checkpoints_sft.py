"""Shared paired checkpoint test data and builders."""

import numpy as np
from safetensors.numpy import save_file

from quiblet import investigator as gen
from quiblet.learning import plan


def _save(path, tensors, base=None):
    save_file(tensors, path, metadata={"base_sha256": base or gen.BONSAI_FILES["model.safetensors"]})
    return gen.sha(path)


def build_update(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    model = root / "model"
    model.mkdir()
    gen.write(model / "config.json", {"text_config": {"hidden_size": 16, "intermediate_size": 32}})
    gen.write(model / "quiblet-manifest.json", gen.BONSAI)
    monkeypatch.setattr(gen, "verify_model", lambda *_: None)
    base = gen.sha(model / "quiblet-manifest.json")
    settings = {**plan.DEFAULTS, "lr": plan.DEFAULTS["sft_lr"]}
    rank = settings["rank"]
    job = dict(
        mode="sft",
        optimizer=None,
        reference=None,
        divisor=1,
        model=str(model),
        settings=settings,
        config={"models": {"qwen": gen.BONSAI}, "prefill_step_size": 4},
        policy=dict(rank=rank, adapter=None, base=base, sha256=base),
        items=[dict(prompt=[3, 1, 2, 4, 8], case="first", tokens=[7, 0, 3], mask=[False, True, True])],
    )
    gen.write(root / "job.json", job)
    features = {"h": np.ones((2, 16), np.float32), "tokens": np.array([0, 3], np.int32)}
    checksum = _save(root / "supervised-00000.safetensors", features)

    # Simulate the first step from known gradients, independently of the verifier.
    params, state = (
        {},
        {"step": np.array(1, np.uint64), "learning_rate": np.array(settings["lr"], np.float32)},
    )
    gradient = 0.02
    update = -settings["lr"] * (0.1 * gradient) / (np.sqrt(0.001 * gradient**2) + 1e-8)
    for k, width, rows in (("up", 16, 32), ("gate", 16, 32), ("down", 32, 16)):
        params[k + "_a"] = np.full((width, rank), 0.01, np.float32)
        params[k + "_b"] = np.full((rank, rows), update, np.float32)
        for suffix, moment in ((".m", 0.1 * gradient), (".v", 0.001 * gradient**2)):
            state[k + "_a" + suffix] = np.zeros((width, rank), np.float32)
            state[k + "_b" + suffix] = np.full((rank, rows), moment, np.float32)
    n = rank * (32 + 32 + 16)
    adapter, optimizer = root / "adapter.safetensors", root / "optimizer.safetensors"
    result = dict(
        mode="sft",
        parent=base,
        job_sha256=gen.sha(root / "job.json"),
        policy=dict(rank=rank, adapter=str(adapter), base=base, sha256=_save(adapter, params)),
        optimizer=dict(file=str(optimizer), sha256=_save(optimizer, state)),
        features=[dict(count=2, reused_prompt=0, slot=None, sha256=checksum)],
        history=[
            dict(
                tokens=2,
                nll=1.0,
                objective=1.0,
                kl_per_token=0.0,
                gradient_norm=float(np.sqrt(n) * gradient),
                change_norm=float(-np.sqrt(n) * update),
            )
        ],
        parameters=sum(v.size for v in params.values()),
        preparation_seconds=1.0,
        worker_seconds=2.0,
        device={},
        versions={"mlx": "0", "mlx-metal": "0", "mlx-lm": "0"},
        mlx_peak_bytes=100,
    )
    gen.write(root / "checkpoint.json", result)
    return root, job, result
