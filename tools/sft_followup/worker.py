"""Fit the last-block adapters from authenticated, pre-adapter residuals."""

import fcntl
import importlib.metadata
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
from mlx.utils import tree_flatten

from quiblet import investigator as gen
from quiblet.learning import update
from quiblet.learning.adapter import (
    Tail,
    load_factors,
    load_training_tensors,
    save_training_tensors,
)
from tools.sft_followup import diagnostics


def training_items(job, dims, folder):
    """Keep the original kernels. Add a second loss term on just the name span."""
    focus = job["name_mass"]
    if focus == 0:
        return job["items"]
    items = []
    for i, item in enumerate(job["items"]):
        labels = item["tokens"]
        _, end = diagnostics.selection(labels)
        name = slice(4, end)
        data = update.feature_rows(item, dims.hidden_size, dims.vocab_size, False)
        path = folder / f"name-{i:03}.safetensors"
        save_training_tensors(path, {key: value[name] for key, value in data.items()})
        items.append(dict(item, weight=item["weight"] * (1 - focus)))
        items.append(
            dict(
                file=str(path),
                sha256=gen.sha(path),
                tokens=labels[name],
                weight=item["weight"] * len(labels) * focus / len(labels[name]),
            )
        )
    return items


def _save(path, values):
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        save_training_tensors(staged, values)
        with staged.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(staged, path)
    restored = load_training_tensors(path)
    if restored.keys() != values.keys() or any(
        not mx.array_equal(restored[k], v).item() or not mx.isfinite(v).all().item()
        for k, v in values.items()
    ):
        raise ValueError(f"Failed tensor reload at {path}")
    return gen.sha(path)


def _learn(job, dims, tail, output, started):
    cfg, policy = job["settings"], job["policy"]
    params = load_factors(policy, dims)
    optimizer = update._optimizer(job)
    if optimizer.step.item() != 1:
        raise ValueError("Expected the pilot Adam moments and step")

    def score(p):
        return diagnostics.score(tail, p, job["items"], dims, job["choices"], cfg["chunk"])

    before = score(params)
    if before["loss"] != job["parent_loss"] or before["choice_log_odds"] != job["parent_odds"]:
        raise ValueError("Cached examples did not reproduce the pilot loss and choices")
    history = []
    with tempfile.TemporaryDirectory(dir=output) as temp:
        items = training_items(job, dims, Path(temp))
        preparation = time.monotonic() - started
        for step in range(2, cfg["epochs"] + 2):
            previous = params
            params, stats = update.step(tail, params, optimizer, items, job, None, dims.hidden_size)
            if optimizer.step.item() != step or any(
                mx.array_equal(previous[key], value).item() for key, value in params.items()
            ):
                raise ValueError("Adam failed to advance every adapter factor")
            if not job["name_mass"] and step == 2 and stats["objective"] != before["loss"]:
                raise ValueError("Continuation started at a different loss")
            if not all(map(math.isfinite, stats.values())):
                raise ValueError("Non-finite training metrics")
            stats.update(step=step, elapsed_seconds=time.monotonic() - started)
            history.append(stats)
            print(json.dumps(stats), flush=True)

    adapter, state = output / "adapter.safetensors", output / "optimizer.safetensors"
    fitted = dict(policy, adapter=str(adapter), sha256=_save(adapter, params))
    moments = dict(file=str(state), sha256=_save(state, dict(tree_flatten(optimizer.state))))
    after = score(load_factors(fitted, dims))
    gen.write(output / "fit.json", dict(before=before, after=after, policy_sha256=fitted["sha256"]))
    return dict(
        mode="sft",
        policy=fitted,
        optimizer=moments,
        parent=policy["sha256"],
        history=history,
        features=job["features"],
        parameters=sum(p.size for p in params.values()),
        mlx_peak_bytes=mx.get_peak_memory(),
        device=mx.device_info(),
        versions={p: importlib.metadata.version(p) for p in ("mlx", "mlx-metal", "mlx-lm")},
        preparation_seconds=preparation,
        worker_seconds=time.monotonic() - started,
    )


def run(path, expected):
    output = path.parent
    with (output / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if gen.sha(path) != expected:
            raise ValueError("Changed cached SFT job")
        if (output / "checkpoint.json").exists():
            return  # The host verifies committed artifacts, including recovered ones.
        started = time.monotonic()
        job = gen.read(path)
        directory = Path(job["model"])
        gen.verify_model(directory, job["config"]["models"]["qwen"])
        if (
            job["mode"] != "sft"
            or job["name_mass"] not in (0, 0.25)
            or job["policy"]["base"] != gen.sha(directory / "quiblet-manifest.json")
        ):
            raise ValueError("Unexpected follow-up job")
        dims = SimpleNamespace(**gen.read(directory / "config.json")["text_config"])
        job["suppressed"] = gen.read(directory / "generation_config.json").get("suppress_tokens", [])
        mx.set_memory_limit(mx.device_info()["max_recommended_working_set_size"])
        mx.set_cache_limit(job["config"]["mlx_cache_limit_bytes"])
        mx.random.seed(job["settings"]["seed"])
        result = _learn(job, dims, Tail.load(directory), output, started)
        if gen.sha(path) != expected:
            raise ValueError("Job changed during the update")
        gen.write(output / "checkpoint.json", dict(result, job_sha256=expected))


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
