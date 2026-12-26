"""Shared training job and checkpoint receipts for cache validation and recovery."""

import numpy as np
from safetensors.numpy import save_file

from quiblet import investigator as gen
from quiblet.learning import plan


def _save(path, tensors, base=None):
    save_file(tensors, path, metadata={"base_sha256": base or gen.BONSAI_FILES["model.safetensors"]})
    return gen.sha(path)


def build_update(tmp_path):
    root = tmp_path.resolve()
    model = root / "model"
    model.mkdir()
    gen.write(model / "config.json", {"text_config": {"hidden_size": 16, "intermediate_size": 32}})
    gen.write(model / "quiblet-manifest.json", gen.BONSAI)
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

    # The journal binds independent files by digest. No training step runs.
    params = {"up_a": np.ones((16, rank), np.float32)}
    state = {"step": np.array(1, np.uint64)}
    adapter, optimizer = root / "adapter.safetensors", root / "optimizer.safetensors"
    result = dict(
        mode="sft",
        parent=base,
        job_sha256=gen.sha(root / "job.json"),
        policy=dict(rank=rank, adapter=str(adapter), base=base, sha256=_save(adapter, params)),
        optimizer=dict(file=str(optimizer), sha256=_save(optimizer, state)),
        features=[dict(count=2, reused_prompt=0, slot=None, sha256=checksum)],
        history=[dict(tokens=2, objective=1.0)],
        parameters=sum(v.size for v in params.values()),
        preparation_seconds=1.0,
        worker_seconds=2.0,
        device={},
        versions={"mlx": "0", "mlx-metal": "0", "mlx-lm": "0"},
        mlx_peak_bytes=100,
    )
    gen.write(root / "checkpoint.json", result)
    return root, job, result
