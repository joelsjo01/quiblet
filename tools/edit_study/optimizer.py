"""Equal-size SFT arms with a shared, immutable final-attention input and KV cache.

For fixed teacher tokens, neither intervention changes any earlier block, or the
final keys, values or gates. Trainable queries attend to the full causal history.
Only labelled residuals need to be saved. No RL or optimizer continuation here.
"""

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

from quiblet import investigator as gen
from quiblet.supervision import fingerprint

ARMS = {"mlp": dict(rank=10), "query": dict(rank=8, query_rank=12)}
PARAMETERS = 675_840
SETTINGS = dict(rank=8, seed=1, lr=7.5e-5, chunk=8, epochs=8, clip=1.0)


def _labels(row):
    """Match each supervised token to its predictor, including discontiguous masks."""
    pairs = [
        (len(row["prompt"]) - 1 + i, t)
        for i, (t, m) in enumerate(zip(row["tokens"], row["mask"], strict=True))
        if m
    ]
    if not pairs or any(type(m) is not bool for m in row["mask"]):
        raise ValueError("Missing or invalid supervision mask")
    return [p for p, _ in pairs], [t for _, t in pairs]


def _spans(positions, chunk):
    """Every contiguous group uses its own causal KV prefix and absolute RoPE offset."""
    start = 0
    for i in range(1, len(positions) + 1):
        if i == len(positions) or i - start == chunk or positions[i] != positions[i - 1] + 1:
            yield slice(start, i), positions[start]
            start = i


def _positive(value):
    return type(value) in (float, int) and 0 < value < math.inf


def validate(job):
    config, model, settings = job["config"], Path(job["model"]), job["settings"]
    base = gen.sha(model / "quiblet-manifest.json")
    if (
        job["mode"] != "sft"
        or job["optimizer"] is not None
        or job["reference"] is not None
        or type(job["divisor"]) is not int
        or job["divisor"] != 1
        or job["policy"] != dict(rank=SETTINGS["rank"], base=base, adapter=None, sha256=base)
        or any(type(settings[k]) is not type(v) or settings[k] != v for k, v in SETTINGS.items())
        or settings["sft_lr"] != settings["lr"]
        or type(config["prefill_step_size"]) is not int
        or config["prefill_step_size"] <= 0
        or any(not _positive(r["weight"]) or r["weight"] > 1 for r in job["items"])
        or not math.isclose(math.fsum(r["weight"] for r in job["items"]), 1.0, rel_tol=1e-10)
    ):
        raise ValueError("Expected a fresh normalized paired SFT job")
    dims = gen.read(model / "config.json")["text_config"]
    transition = gen.long_turn_cache_options(config).get("quantized_kv_start", 16_384)
    limit = min(16_384, config["device_context_tokens"], transition)
    for row in job["items"]:
        _labels(row)
        seq = row["prompt"] + row["tokens"]
        if (
            not 0 < len(row["prompt"]) <= config["team"]["max_prompt_tokens"]
            or len(seq) > limit
            or any(type(t) is not int or not 0 <= t < dims["vocab_size"] for t in seq)
        ):
            raise ValueError("Labels must fit the vocabulary and unquantized context")


def _regular(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError(f"Expected an independent update file at {path}")
    return path


def _load(path, shapes, types=None):
    """Authenticate and validate each training tensor on the host without importing MLX."""
    import numpy as np
    from safetensors import safe_open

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


def _verify_features(folder, job, dims, receipts):
    import numpy as np

    size = dims["hidden_size"]
    total = 0
    step = job["config"]["prefill_step_size"]
    previous = []
    for i, (row, receipt) in enumerate(zip(job["items"], receipts, strict=True)):
        if not i or job["items"][i - 1]["case"] != row["case"]:
            previous.clear()
        path = _regular(_cache(folder, i))
        positions, tokens = _labels(row)
        length = len(row["prompt"]) + len(row["tokens"]) - 1
        n = receipt["reused_prompt"]
        if (
            receipt["item_sha256"] != fingerprint(row)
            or receipt["length"] != length
            or receipt["count"] != len(tokens)
            or gen.sha(path) != receipt["sha256"]
            or type(n) is not int
            or not 0 <= n < len(row["prompt"])
            or n % step
            or receipt["slot"] not in (("opening", "latest") if n else (None,))
            or (n and not any(p[:n] == row["prompt"][:n] for p in previous))
        ):
            raise ValueError(f"Different or altered paired SFT cache at {path}")
        previous.append(row["prompt"])
        kv = (1, dims["num_key_value_heads"], length, dims["head_dim"])
        ids = (np.int32, np.uint32)
        data = _load(
            path,
            dict(h=(len(tokens), size), k=kv, v=kv, tokens=(len(tokens),), positions=(len(tokens),)),
            dict(tokens=ids, positions=ids),
        )
        if data["tokens"].tolist() != tokens or data["positions"].tolist() != positions:
            raise ValueError("Different token labels or absolute predictor positions")
        del data
        total += len(tokens)
    return total


def _verify_adapter(folder, name, policy, base, dims):
    file = _regular(folder / f"{name}.safetensors")
    spec = ARMS[name]
    expected = dict(base=base, **spec, adapter=str(file), sha256=gen.sha(file))
    if fingerprint(policy) != fingerprint(expected):
        raise ValueError(f"Different {name} adapter")
    h, ff, rank = dims["hidden_size"], dims["intermediate_size"], spec["rank"]
    shapes = dict(
        up_a=(h, rank),
        up_b=(rank, ff),
        gate_a=(h, rank),
        gate_b=(rank, ff),
        down_a=(ff, rank),
        down_b=(rank, h),
    )
    if q := spec.get("query_rank"):
        shapes.update(query_a=(h, q), query_b=(q, dims["num_attention_heads"] * dims["head_dim"]))
    values = _load(file, shapes)
    if sum(v.size for v in values.values()) != PARAMETERS or not all(v.any() for v in values.values()):
        raise ValueError("Empty or mismatched paired factors")


def verify(path, result, job):
    """Validate fresh and resumed fits using only saved files and the host runtime."""
    folder = path.parent
    validate(job)
    if (
        folder.resolve() != folder
        or fingerprint(gen.read(_regular(path))) != fingerprint(job)
        or fingerprint(result) != fingerprint(gen.read(_regular(folder / "fit.json")))
        or gen.sha(path) != result["job_sha256"]
        or result["policies"].keys() != ARMS.keys()
        or result["runs"].keys() != ARMS.keys()
        or result["runs"]["mlp"]["before"] != result["runs"]["query"]["before"]
        or not _positive(result["preparation_seconds"])
        or not _positive(result["worker_seconds"])
        or type(result["mlx_peak_bytes"]) is not int
        or result["mlx_peak_bytes"] <= 0
        or not all(
            isinstance(result["versions"][p], str) and result["versions"][p]
            for p in ("mlx", "mlx-metal", "mlx-lm")
        )
    ):
        raise ValueError("Changed paired training request or receipt")
    model = Path(job["model"])
    gen.verify_model(model, job["config"]["models"]["qwen"])
    dims = gen.read(model / "config.json")["text_config"]
    total = _verify_features(folder, job, dims, result["features"])
    elapsed = result["preparation_seconds"]
    for name in ARMS:
        _verify_adapter(folder, name, result["policies"][name], job["policy"]["base"], dims)
        run = result["runs"][name]
        if (
            run["parameters"] != PARAMETERS
            or not _positive(run["seconds"])
            or not _positive(run["before"])
            or not _positive(run["after"])
            or len(run["history"]) != SETTINGS["epochs"]
            or run["before"] != run["history"][0]["objective"]
        ):
            raise ValueError("Incomplete paired training record")
        elapsed += run["seconds"]
        for i, row in enumerate(run["history"], 1):
            if (
                type(row["step"]) is not int
                or row["step"] != i
                or type(row["tokens"]) is not int
                or row["tokens"] != total
                or not all(_positive(row[k]) for k in ("gradient_norm", "change_norm", "objective"))
            ):
                raise ValueError("Invalid paired update")
    if elapsed > result["worker_seconds"]:
        raise ValueError("Paired update durations exceed worker time")


def _attention(query, keys, values, scale):
    """Equivalent causal GQA for small chunks. MLX vector attention has no VJP."""
    import mlx.core as mx

    b, _, length, width = query.shape
    end = keys.shape[2]
    grouped = query.reshape(b, keys.shape[1], -1, length, width)
    scores = (scale * grouped) @ keys[:, :, None].swapaxes(-2, -1)
    causal = mx.arange(end - length, end)[:, None] >= mx.arange(end)
    probs = mx.softmax(mx.where(causal, scores, -mx.inf), axis=-1, precise=True)
    return (probs @ values[:, :, None]).reshape(query.shape)


class Replay:
    """Keep only the layers required after feature extraction."""

    def __init__(self, model):
        from quiblet.learning.adapter import PROJECTIONS, Tail

        block = model.layers[-1]
        a = block.self_attn
        self.norm, self.q, self.q_norm, self.rope = block.input_layernorm, a.q_proj, a.q_norm, a.rope
        self.heads, self.scale, self.o = a.num_attention_heads, a.scale, a.o_proj
        self.tail = Tail(
            block.post_attention_layernorm,
            {name: getattr(block.mlp, name + "_proj") for name in PROJECTIONS},
            model.model.norm,
            model.lm_head,
        )

    def __call__(self, params, h, k, v, offset):
        import mlx.core as mx

        from quiblet.learning.adapter import project_queries

        length = h.shape[0]
        end = offset + length
        if end > k.shape[2] or k.shape != v.shape:
            raise ValueError("Missing final-layer key/value history")
        query, gate = project_queries(self.q, self.norm(h[None]), params, self.heads)
        query = self.rope(self.q_norm(query).transpose(0, 2, 1, 3), offset=offset)
        out = _attention(query, k[:, :, :end], v[:, :, :end], self.scale)
        out = out.transpose(0, 2, 1, 3).reshape(1, length, -1)
        a = self.o(out * mx.sigmoid(gate.reshape(1, length, -1)))
        return self.tail.forward_mlp(params, h + a[0])


def _capture(model, tap, row, cache, start, step, prefix=None):
    """Teacher-force once with every adapter disabled, before any lossy KV transition."""
    import mlx.core as mx

    positions, tokens = _labels(row)
    inputs = row["prompt"] + row["tokens"][:-1]
    chunks = []
    for i in range(start, len(inputs), step):
        stop = min(i + step, len(inputs))
        model.model(mx.array([inputs[i:stop]]), cache=cache)
        selected = [pos - i for pos in positions if i <= pos < stop]
        if selected:
            chunks.append(tap.last[0, mx.array(selected)])
        mx.eval([c.state for c in cache], chunks[-1:])
        tap.last = None
        if prefix is not None:
            prefix.store(row["prompt"], cache, stop)
    k, v = cache[-1].keys_and_values()
    if k.shape[2] != len(inputs):
        raise ValueError("Incorrect final-layer context length")
    return dict(h=mx.concatenate(chunks), k=k, v=v, tokens=mx.array(tokens), positions=mx.array(positions))


def _save(path, values):
    from quiblet.learning.adapter import save_training_tensors

    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp) / path.name
        save_training_tensors(stage, values)
        with stage.open("rb") as f:
            os.fsync(f.fileno())
        os.replace(stage, path)
    return gen.sha(path)


def _cache(folder, i):
    return folder / f"features-{i:05d}.safetensors"


def _extract(job, folder):
    from quiblet.bonsai import load_text
    from quiblet.learning.adapter import ResidualTap
    from quiblet.learning.update import SharedPrefill

    model, _ = load_text(job["model"])
    replay = Replay(model)
    tap = ResidualTap(replay.norm)
    model.layers[-1].input_layernorm = tap
    step = job["config"]["prefill_step_size"]
    receipts = []
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        for _, group in groupby(job["items"], key=lambda r: r["case"]):
            rows = list(group)
            prompts = [r["prompt"] for r in rows]
            prefix = SharedPrefill(temp, prompts, step)
            for i, row in enumerate(rows):
                following = prompts[i + 1] if i + 1 < len(rows) else ()
                cache, start = prefix.start(row["prompt"], following, step, model)
                data = _capture(model, tap, row, cache, start, step, prefix)
                digest = _save(_cache(folder, len(receipts)), data)
                receipts.append(
                    dict(
                        sha256=digest,
                        count=len(data["tokens"]),
                        length=data["k"].shape[2],
                        reused_prompt=start,
                        slot=prefix.loaded,
                        item_sha256=fingerprint(row),
                    )
                )
                del data, cache
    # The final K/V projections are no longer called. Do not retain traced
    # activations in the inference-only rotation sharing slot.
    replay.q._rotation = None
    return replay, model.args, receipts


def _loss(params, replay, h, k, v, start, labels, weight):
    from quiblet.learning.adapter import token_logp

    return -weight * token_logp(replay(params, h, k, v, start), labels).sum()


def _pass(params, replay, folder, job, receipts, *, train):
    import mlx.core as mx

    from quiblet.learning.adapter import load_training_tensors

    cost = mx.array(0.0)
    grads = {name: mx.zeros_like(p) for name, p in params.items()} if train else {}
    fn = mx.value_and_grad(_loss) if train else _loss
    for i, (row, receipt) in enumerate(zip(job["items"], receipts, strict=True)):
        file = _cache(folder, i)
        if gen.sha(file) != receipt["sha256"]:
            raise ValueError("Feature checksum changed")
        data = load_training_tensors(file)
        positions, labels = _labels(row)
        if data["positions"].tolist() != positions or data["tokens"].tolist() != labels:
            raise ValueError("Changed predictor or label")
        for sl, offset in _spans(positions, job["settings"]["chunk"]):
            result = fn(
                params,
                replay,
                data["h"][sl],
                data["k"],
                data["v"],
                offset,
                data["tokens"][sl],
                row["weight"] / len(labels),
            )
            if train:
                loss, part = result
                grads = {key: grads[key] + part[key] for key in grads}
            else:
                loss = result
            cost = cost + loss
            mx.eval(cost, grads)
        del data
    value = cost.item()
    if not 0 <= value < math.inf:
        raise ValueError("Invalid training loss")
    return value, grads


def _fit(arm, replay, dims, folder, job, receipts):
    import mlx.core as mx
    import mlx.optimizers as optim

    from quiblet.learning.adapter import factors, load_factors

    start = time.monotonic()
    cfg = job["settings"]
    init = factors(
        dims.hidden_size,
        dims.intermediate_size,
        seed=cfg["seed"],
        query_width=dims.num_attention_heads * dims.head_dim,
        **ARMS[arm],
    )
    params = dict(sorted(init.items()))
    if sum(p.size for p in params.values()) != PARAMETERS:
        raise ValueError("Unexpected parameter budget")
    # Match the MLX Adam convention used by the earlier supervised fits.
    optimizer = optim.Adam(learning_rate=cfg["lr"], bias_correction=False)
    history = []
    for step in range(1, cfg["epochs"] + 1):
        value, grad = _pass(params, replay, folder, job, receipts, train=True)
        grad, norm = optim.clip_grad_norm(grad, cfg["clip"])
        updated = optimizer.apply_gradients(grad, params)
        mx.eval(updated, optimizer.state)
        change = mx.sqrt(sum(((updated[k] - p) ** 2).sum() for k, p in params.items())).item()
        if not (0 < norm.item() < math.inf and 0 < change < math.inf and optimizer.step.item() == step):
            raise ValueError("Invalid Adam update")
        history.append(
            dict(
                step=step,
                objective=value,
                gradient_norm=norm.item(),
                change_norm=change,
                tokens=sum(r["count"] for r in receipts),
            )
        )
        params = updated
    path = folder / f"{arm}.safetensors"
    policy = dict(base=job["policy"]["base"], **ARMS[arm], adapter=str(path), sha256=_save(path, params))
    restored = load_factors(policy, dims)
    for k, p in params.items():
        if mx.array_equal(init[k], p).item() or not mx.array_equal(p, restored[k]).item():
            raise ValueError(f"Unchanged or non-reproducible {k}")
    after, _ = _pass(restored, replay, folder, job, receipts, train=False)
    return policy, dict(
        parameters=PARAMETERS,
        history=history,
        before=history[0]["objective"],
        after=after,
        seconds=time.monotonic() - start,
    )


def run(path, expected):
    import mlx.core as mx

    folder = path.parent
    output = folder / "fit.json"
    with (folder / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if gen.sha(path) != expected:
            raise ValueError("Changed input job")
        if output.exists():
            if gen.read(output)["job_sha256"] != expected:
                raise ValueError("Different paired job")
            return
        started = time.monotonic()
        job = gen.read(path)
        validate(job)
        gen.verify_model(Path(job["model"]), job["config"]["models"]["qwen"])
        mx.set_memory_limit(mx.device_info()["max_recommended_working_set_size"])
        mx.set_cache_limit(job["config"]["mlx_cache_limit_bytes"])
        replay, dims, receipts = _extract(job, folder)
        gc.collect()
        mx.clear_cache()
        prep = time.monotonic() - started
        policies, runs = {}, {}
        for arm in ARMS:
            policies[arm], runs[arm] = _fit(arm, replay, dims, folder, job, receipts)
        if gen.sha(path) != expected or runs["mlp"]["before"] != runs["query"]["before"]:
            raise ValueError("Different job or initial objective across paired arms")
        gen.write(
            output,
            dict(
                job_sha256=expected,
                policies=policies,
                runs=runs,
                features=receipts,
                preparation_seconds=prep,
                worker_seconds=time.monotonic() - started,
                mlx_peak_bytes=mx.get_peak_memory(),
                device=mx.device_info(),
                versions={p: importlib.metadata.version(p) for p in ("mlx", "mlx-metal", "mlx-lm")},
            ),
            replace=False,
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(), sys.argv[2])
