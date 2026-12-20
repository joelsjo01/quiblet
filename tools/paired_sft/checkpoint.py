"""Verify the first paired SFT update on the host without importing MLX."""

import math
from pathlib import Path

import numpy as np
from safetensors import SafetensorError, safe_open
from safetensors.numpy import load_file

from quiblet import investigator as gen
from quiblet.learning import journal, plan
from quiblet.supervision import fingerprint


def _regular(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError(f"Expected an independent update file at {path}")
    return path


def _nonnegative(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def verify_pair(clean, correction):
    """Compare verified factors directly. Tensor serialization order can change file hashes."""
    left, right = (load_file(_regular(Path(r["policy"]["adapter"]))) for r in (clean, correction))
    changed = {key for key in left if not np.array_equal(left[key], right[key])}
    if any(key.endswith("_a") for key in changed):
        raise ValueError("Different initializations in the paired updates")
    if not changed:
        raise ValueError("Identical adapters cannot supply distinct supervised comparisons")


def _load(path, shapes, types=None):
    types = types or {}
    with safe_open(_regular(path), framework="numpy") as f:
        if (f.metadata() or {}).get("base_sha256") != gen.BONSAI_FILES["model.safetensors"]:
            raise ValueError(f"Training tensors belong to another base at {path}")
        if set(f.keys()) != shapes.keys():
            raise ValueError(f"Unexpected tensors at {path}")
        tensors = {key: f.get_tensor(key) for key in shapes}
    for key, shape in shapes.items():
        value = tensors[key]
        if (
            value.shape != shape
            or value.dtype not in types.get(key, (np.float32,))
            or not np.isfinite(value).all()
        ):
            raise ValueError(f"Invalid {key} tensor at {path}")
    return tensors


def _features(directory, job, receipts, hidden):
    total = 0
    step = job["config"]["prefill_step_size"]
    previous = []
    for i, (row, receipt) in enumerate(zip(job["items"], receipts, strict=True)):
        if not i or row["case"] != job["items"][i - 1]["case"]:
            previous.clear()
        labels = [t for t, keep in zip(row["tokens"], row["mask"], strict=True) if keep]
        path = _regular(directory / f"supervised-{i:05d}.safetensors")
        n = receipt["reused_prompt"]
        slots = ("opening", "latest") if n else (None,)
        if (
            type(n) is not int
            or not 0 <= n < len(row["prompt"])
            or n % step
            or receipt["slot"] not in slots
            or (n and not any(p[:n] == row["prompt"][:n] for p in previous))
            or not labels
            or receipt["count"] != len(labels)
            or gen.sha(path) != receipt["sha256"]
        ):
            raise ValueError(f"Invalid supervised feature receipt at row {i}")
        data = _load(
            path, {"h": (len(labels), hidden), "tokens": (len(labels),)}, {"tokens": (np.int32, np.uint32)}
        )
        if not np.array_equal(data["tokens"], labels):
            raise ValueError(f"Supervised labels differ at row {i}")
        previous.append(row["prompt"])
        total += len(labels)
    return total


def _first_step(directory, settings, dims, stats):
    """Reconstruct the update from the moments of MLX Adam without bias correction."""
    rank = settings["rank"]
    h, ff = dims["hidden_size"], dims["intermediate_size"]
    shapes = {}
    for name, width, rows in (("up", h, ff), ("gate", h, ff), ("down", ff, h)):
        shapes[name + "_a"] = (width, rank)
        shapes[name + "_b"] = (rank, rows)
    params = _load(directory / "adapter.safetensors", shapes)
    moments = {k + suffix: spec for k, spec in shapes.items() for suffix in (".m", ".v")}
    state = _load(
        directory / "optimizer.safetensors",
        {**moments, "step": (), "learning_rate": ()},
        {"step": (np.uint64,)},
    )
    lr = state["learning_rate"]
    if state["step"] != 1 or lr != np.float32(settings["lr"]):
        raise ValueError("Unexpected Adam step or learning rate")
    delta_squared = gradient_squared = 0.0
    for k, value in params.items():
        m, v = state[k + ".m"], state[k + ".v"]
        if k.endswith("_a"):
            # B starts at zero, so the first gradient through A vanishes.
            if (
                m.any()
                or v.any()
                or not value.any()
                or np.max(np.abs(value)) > np.float32(value.shape[0] ** -0.5)
            ):
                raise ValueError("Invalid first-step LoRA input factor")
            continue
        # m = 0.1*g and v = 0.001*g². Budget about eight float32 epsilons for
        # products, square root and division. GPU subnormals may flush to zero.
        if (v < 0).any() or not np.allclose(v, 0.1 * m * m, rtol=1e-6, atol=np.finfo(np.float32).tiny):
            raise ValueError("Inconsistent Adam moments")
        expected = -lr * m / (np.sqrt(v) + np.float32(1e-8))
        if not np.allclose(value, expected, rtol=1e-6, atol=np.finfo(np.float32).tiny):
            raise ValueError("Adapter differs from the saved Adam step")
        gradient_squared += np.square(m.astype(float) * 10).sum()
        delta_squared += np.square(value.astype(float)).sum()
    before = stats["gradient_norm"]
    clipped = before * min(settings["clip"] / (before + 1e-6), 1.0)
    # Allow accumulation error across the worker's float32 global reductions.
    if not (
        math.isclose(math.sqrt(gradient_squared), clipped, rel_tol=1e-5)
        and math.isclose(math.sqrt(delta_squared), stats["change_norm"], rel_tol=1e-5)
    ):
        raise ValueError("Update norms differ from the saved tensors")
    return sum(a.size for a in params.values())


def verify_update(directory, job, result):
    """Accept only a complete, reloadable one-step result from this prepared job."""
    directory = Path(directory).absolute()
    try:
        if directory.resolve() != directory:
            raise ValueError("Update directory must not alias another run")
        spec = _regular(directory / "job.json")
        saved = gen.read(_regular(directory / "checkpoint.json"))
        adapter = _regular(directory / "adapter.safetensors")
        optimizer = _regular(directory / "optimizer.safetensors")
        base = job["policy"]
        model = Path(job["model"])
        settings = job["settings"]
        if (
            fingerprint(gen.read(spec)) != fingerprint(job)
            or job["mode"] != "sft"
            or job["optimizer"] is not None
            or job["reference"] is not None
            or settings != {**plan.DEFAULTS, "lr": plan.DEFAULTS["sft_lr"]}
            or settings["epochs"] != 1
            or base["adapter"] is not None
            or base["rank"] != settings["rank"]
            or base["base"] != base["sha256"]
            or gen.sha(model / "quiblet-manifest.json") != base["base"]
            or result["parent"] != base["sha256"]
            or result["mode"] != "sft"
            or "alias" in result
            or result["policy"] != {**base, "adapter": str(adapter), "sha256": result["policy"]["sha256"]}
            or result["optimizer"]["file"] != str(optimizer)
            or fingerprint({k: result[k] for k in saved}) != fingerprint(saved)
        ):
            raise ValueError("SFT update does not match the prepared job or base")
        journal.check_checkpoint(result)  # includes the worker's raw job, adapter and optimizer hashes
        gen.verify_model(model, job["config"]["models"]["qwen"])
        dims = gen.read(model / "config.json")["text_config"]
        (stats,) = result["history"]
        count = _features(directory, job, result["features"], dims["hidden_size"])
        metrics = ("objective", "nll", "kl_per_token", "gradient_norm", "change_norm")
        versions = result["versions"]
        if (
            not count
            or stats["tokens"] != count
            or stats["kl_per_token"] != 0
            or not all(_nonnegative(stats[k]) for k in metrics)
            or not stats["gradient_norm"]
            or not stats["change_norm"]
            or not all(_nonnegative(result[k]) for k in ("preparation_seconds", "worker_seconds"))
            or result["preparation_seconds"] > result["worker_seconds"]
            or type(result["mlx_peak_bytes"]) is not int
            or result["mlx_peak_bytes"] <= 0
            or not all(isinstance(versions[k], str) and versions[k] for k in ("mlx", "mlx-metal", "mlx-lm"))
        ):
            raise ValueError("Invalid one-step SFT diagnostics")
        if _first_step(directory, settings, dims, stats) != result["parameters"]:
            raise ValueError("Adapter parameter count changed")
    except (OSError, KeyError, TypeError, SafetensorError) as exc:
        raise ValueError("Missing or unreadable SFT update evidence") from exc
