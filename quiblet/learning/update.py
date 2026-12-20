"""One checked optimizer job in the isolated MLX runtime."""

import fcntl
import gc
import importlib.metadata
import math
import os
import sys
import tempfile
import time
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.generate import maybe_quantize_kv_cache
from mlx_lm.models.cache import load_prompt_cache, save_prompt_cache

from .. import investigator as gen
from ..prefix_cache import opening_length
from ..supervision import fingerprint
from .adapter import (
    Tail,
    attach,
    factors,
    load_factors,
    load_training_tensors,
    policy_logp,
    save_training_tensors,
    token_logp,
)
from .journal import check_checkpoint


class SharedPrefill:
    """Two temporary checkpoints, scoped to consecutive decisions on one case."""

    def __init__(self, directory, prompts, step):
        self.directory = Path(directory)
        self.step = step
        # A rebuild can shorten the next common prefix *behind* the current
        # restore point. Save the shared opening on the first cold pass.
        self.opening = min(opening_length(prompts[0], p, step) for p in prompts) if len(prompts) > 1 else 0
        self.slots = {}
        self.reused = 0

    def start(self, prompt, following, step, model):
        # Always recompute the position that predicts the first supervised token.
        if step != self.step:
            raise ValueError("SFT prefix chunk size changed")
        self.boundary = min(opening_length(prompt, following, step), (len(prompt) - 1) // step * step)
        self.reused, self.loaded = 0, None
        for name in ("latest", "opening"):
            if name in self.slots:
                tokens, checksum = self.slots[name]
                if len(tokens) < len(prompt) and prompt[: len(tokens)] == tokens:
                    path = self.directory / f"{name}.safetensors"
                    if gen.sha(path) != checksum:
                        raise ValueError("SFT prefix changed")
                    self.reused, self.loaded = len(tokens), name
                    return load_prompt_cache(str(path)), self.reused
        return model.make_cache(), 0

    def store(self, prompt, cache, position):
        if position == self.opening:
            name = "opening"
        elif position == self.boundary:
            name = "latest"
        else:
            return
        path = self.directory / f"{name}.safetensors"
        staging = self.directory / "next.safetensors"
        save_prompt_cache(str(staging), cache)
        os.replace(staging, path)
        self.slots[name] = prompt[:position], gen.sha(path)


def supervised_features(model, tap, item, config, *, prefix=None, following=()):
    """Teacher forcing. Position i - 1 predicts token i, across chunk boundaries."""
    prompt, tokens, mask = item["prompt"], item["tokens"], item["mask"]
    if (
        not prompt
        or len(prompt) > config["team"]["max_prompt_tokens"]
        or not tokens
        or len(mask) != len(tokens)
        or not any(mask)
        or any(type(v) is not bool for v in mask)
        or len(prompt) + len(tokens) > config["device_context_tokens"]
    ):
        raise ValueError("Invalid or truncated supervised decision")
    inputs = prompt + tokens[:-1]
    if any(type(x) is not int or not 0 <= x < model.args.vocab_size for x in inputs + tokens[-1:]):
        raise ValueError("Invalid token ID")
    positions = {len(prompt) - 1 + i: t for i, t in enumerate(tokens) if mask[i]}
    chunks = []
    step = config["prefill_step_size"]
    if type(step) is not int or step <= 0:
        raise ValueError("Expected a positive prefill chunk size")
    cache, offset = prefix.start(prompt, following, step, model) if prefix else (model.make_cache(), 0)
    kv = gen.long_turn_cache_options(config)
    start = offset
    while start < len(inputs):
        # Native generation checks the KV transition after each decoded token.
        # A long answer can cross it midway through a teacher-forcing chunk.
        stop = start + step
        if kv and start < kv["quantized_kv_start"]:
            stop = min(stop, kv["quantized_kv_start"])
        ids = inputs[start:stop]
        model.model(mx.array([ids]), cache=cache)
        selected = [j for j in range(len(ids)) if start + j in positions]
        if selected:
            chunks.append(tap.last[0, mx.array(selected)])
        if kv:
            maybe_quantize_kv_cache(cache, **kv)
        mx.eval([c.state for c in cache], chunks[-1:])
        start += len(ids)
        if prefix:
            prefix.store(prompt, cache, start)
    return {"h": mx.concatenate(chunks), "tokens": mx.array(list(positions.values()))}


def extract(job, output):
    """Cache only positions with labels. No trainable layer feeds back into the prefix."""
    from ..bonsai import load_text

    model, _ = load_text(job["model"])
    tap = attach(model)
    items = []
    with tempfile.TemporaryDirectory(dir=output) as temp:
        for _, group in groupby(job["items"], key=lambda x: x.get("case")):
            examples = list(group)
            prompts = [e["prompt"] for e in examples]
            prefix = SharedPrefill(temp, prompts, job["config"]["prefill_step_size"])
            for i, example in enumerate(examples):
                following = prompts[i + 1] if i + 1 < len(prompts) else ()
                data = supervised_features(
                    model, tap, example, job["config"], prefix=prefix, following=following
                )
                path = output / f"supervised-{len(items):05d}.safetensors"
                save_training_tensors(path, data)
                labels = [x for x, kept in zip(example["tokens"], example["mask"], strict=True) if kept]
                items.append(
                    {
                        "file": str(path),
                        "sha256": gen.sha(path),
                        "tokens": labels,
                        "reused": prefix.reused,
                        "slot": prefix.loaded,
                        "example_sha256": fingerprint(example),
                        "weight": example["weight"] / len(labels),
                    }
                )
                tap.last = None
    return items


def feature_rows(item, hidden, vocabulary, online):
    path = item["file"]
    if gen.sha(path) != item["sha256"]:
        raise ValueError("Feature receipt mismatch")
    data = load_training_tensors(path)
    count = len(item["tokens"])
    expected = {"h", "tokens", "logp"} if online else {"h", "tokens"}
    if (
        not count
        or set(data) != expected
        or any(type(t) is not int or not 0 <= t < vocabulary for t in item["tokens"])
        or data["tokens"].dtype not in (mx.int32, mx.uint32)
        or data["tokens"].tolist() != item["tokens"]
        or data["h"].shape != (count, hidden)
        or data["h"].dtype != mx.float32
        or not mx.isfinite(data["h"]).all().item()
        or online
        and (
            data["logp"].shape != (count,)
            or data["logp"].dtype != mx.float32
            or not mx.isfinite(data["logp"]).all().item()
            or (data["logp"] > 0).any().item()
        )
    ):
        raise ValueError("Features do not match decision")
    return data


def objective(params, tail, h, ids, weight, *, sampling, suppressed, reference, penalty):
    logits = tail(params, h)
    kl = mx.array(0.0)
    if sampling is None:
        logp = token_logp(logits, ids)
    else:
        logp = policy_logp(logits, ids, sampling, suppressed)
        if penalty:
            # Full distributions share support even when the top-k choices differ.
            ref = nn.log_softmax(tail(reference, h).astype(mx.float32))
            current = nn.log_softmax(logits.astype(mx.float32))
            kl = (mx.exp(current) * (current - ref)).sum()
    return -weight * logp.sum() + penalty * kl, logp, kl


def step(tail, params, optimizer, items, job, reference, hidden):
    """Accumulate the whole batch at one parameter version before a single update."""
    # Safetensors does not promise insertion order. Clipping reduces squared
    # norms in iteration order, which must be identical across a restart.
    params = dict(sorted(params.items()))
    cfg = job["settings"]
    online = job["mode"] == "rloo"
    sampling = job["config"]["models"]["qwen"]["sampling"] if online else None
    # Match the single-position decode kernels exactly for on-policy likelihoods.
    chunk = 1 if online else cfg["chunk"]
    coefficient = cfg["kl"] / job["divisor"] if online else 0.0
    gradient = mx.value_and_grad(objective)
    gradients = {k: mx.zeros_like(p) for k, p in params.items()}
    cost, drift, nll = mx.zeros(3)
    count = 0
    for item in items:
        data = feature_rows(item, hidden, tail.head.weight.shape[0], job["mode"] != "sft")
        offset = item["offset"] if job["mode"] == "refit" else 0
        if type(offset) is not int or not 0 <= offset < len(item["tokens"]):
            raise ValueError("Invalid action boundary")
        for start in range(offset, len(item["tokens"]), chunk):
            sl = slice(start, start + chunk)
            (loss, logp, kl), part = gradient(
                params,
                tail,
                data["h"][sl],
                data["tokens"][sl],
                item["weight"],
                sampling=sampling,
                suppressed=job["suppressed"],
                reference=reference,
                penalty=coefficient,
            )
            if online and not mx.array_equal(logp, data["logp"][sl]).item():
                raise ValueError("Recomputed action likelihood differs from sampling. Discard this batch")
            gradients = {k: v + part[k] for k, v in gradients.items()}
            cost, drift, nll = cost + loss, drift + kl, nll - logp.sum()
            count += logp.size
            mx.eval(gradients, cost, drift, nll)
    grads, norm = optim.clip_grad_norm(gradients, cfg["clip"])
    metrics = {
        "tokens": count,
        "objective": cost.item(),
        "kl_per_token": drift.item() / count,
        "nll": nll.item() / count,
        "gradient_norm": norm.item(),
    }
    if not all(math.isfinite(v) for v in metrics.values()) or metrics["gradient_norm"] == 0:
        raise ValueError(f"No usable gradient: {metrics}")
    new = optimizer.apply_gradients(grads, params)
    mx.eval(new, optimizer.state)
    distance = mx.sqrt(sum(((new[k] - p) ** 2).sum() for k, p in params.items())).item()
    if not 0 < distance < float("inf"):
        raise ValueError("Non-finite or unchanged parameters")
    return new, {**metrics, "change_norm": distance}


def run(path, expected):
    """Prevent a restarted controller from racing an optimizer that survived it."""
    path = Path(path).resolve()
    with (path.parent / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if gen.sha(path) != expected:
            raise ValueError("Update job changed")
        started = time.monotonic()
        job = gen.read(path)
        directory = Path(job["model"])
        gen.verify_model(directory, job["config"]["models"]["qwen"])
        base = gen.sha(directory / "quiblet-manifest.json")
        if job["policy"]["base"] != base or (job.get("reference") and job["reference"]["base"] != base):
            raise ValueError("Update base changed")
        committed = path.parent / "checkpoint.json"
        if committed.exists():
            saved = gen.read(committed)
            if (
                saved["job_sha256"] != expected
                or saved["policy"]["base"] != base
                or saved["policy"]["adapter"] != str(path.parent / "adapter.safetensors")
                or saved["optimizer"]["file"] != str(path.parent / "optimizer.safetensors")
            ):
                raise ValueError("Invalid checkpoint at update destination")
            check_checkpoint(saved)
            return
        _fit(path, expected, job, started)


def _optimizer(job):
    optimizer = optim.Adam(learning_rate=job["settings"]["lr"])
    if previous := job.get("optimizer"):
        if gen.sha(previous["file"]) != previous["sha256"]:
            raise ValueError("Optimizer state changed")
        optimizer.state = tree_unflatten(load_training_tensors(previous["file"]))
        optimizer.learning_rate = job["settings"]["lr"]
    return optimizer


def _fit(path, expected, job, started):
    output, directory = path.parent, Path(job["model"])
    policy, cfg = job["policy"], job["settings"]
    args = SimpleNamespace(**gen.read(directory / "config.json")["text_config"])
    job["suppressed"] = gen.read(directory / "generation_config.json").get("suppress_tokens", [])
    mx.set_memory_limit(mx.device_info()["max_recommended_working_set_size"])
    mx.set_cache_limit(job["config"]["mlx_cache_limit_bytes"])
    mx.random.seed(cfg["seed"])
    online = job["mode"] == "rloo"
    if job["mode"] not in ("sft", "refit", "rloo"):
        raise ValueError("Unknown training mode")
    items = extract(job, output) if job["mode"] == "sft" else job["items"]
    gc.collect()
    mx.clear_cache()
    preparation = time.monotonic() - started
    params = (
        load_factors(policy, args)
        if policy["adapter"]
        else factors(args.hidden_size, args.intermediate_size, policy["rank"], cfg["seed"])
    )
    reference = load_factors(job["reference"], args) if online else None
    optimizer = _optimizer(job)
    tail = Tail.load(directory)
    history = []
    for _ in range(1 if online else cfg["epochs"]):
        params, stats = step(tail, params, optimizer, items, job, reference, args.hidden_size)
        history.append(stats)
    adapter = output / "adapter.safetensors"
    state = output / "optimizer.safetensors"
    with tempfile.TemporaryDirectory(dir=output) as temp:
        for target, data in ((adapter, params), (state, dict(tree_flatten(optimizer.state)))):
            staging = Path(temp) / target.name
            save_training_tensors(staging, data)
            with staging.open("rb") as stream:
                os.fsync(stream.fileno())
            os.replace(staging, target)
    updated = {**policy, "adapter": str(adapter), "sha256": gen.sha(adapter)}
    saved = load_factors(updated, args)
    if not all(mx.array_equal(saved[k], v).item() for k, v in params.items()):
        raise ValueError("Adapter failed reload verification")
    if gen.sha(path) != expected:
        raise ValueError("Job changed during the update")
    gen.write(
        output / "checkpoint.json",
        {
            "mode": job["mode"],
            "policy": updated,
            "parent": policy["sha256"],
            "job_sha256": expected,
            "history": history,
            "optimizer": {"file": str(state), "sha256": gen.sha(state)},
            "features": [
                {
                    "sha256": item["sha256"],
                    "count": len(item["tokens"]) - item.get("offset", 0),
                    "reused_prompt": item.get("reused", 0),
                    "slot": item.get("slot"),
                }
                for item in items
            ],
            "parameters": sum(v.size for v in params.values()),
            "mlx_peak_bytes": mx.get_peak_memory(),
            "versions": {p: importlib.metadata.version(p) for p in ("mlx", "mlx-metal", "mlx-lm")},
            "device": mx.device_info(),
            "preparation_seconds": preparation,
            "worker_seconds": time.monotonic() - started,
        },
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
