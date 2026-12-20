"""Bounded numeric acceptance check for the local Bonsai pack. No case or checker inputs.

Run with the MLX interpreter. All labels and rewards are synthetic. The resulting
adapters test the optimizer and are unsuitable for training or evaluating a policy.
"""

import argparse
import gc
import json
import math
import resource
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from .. import investigator as gen

_PROMPT = [123, 264, 710, 1234]
_LABELS = [910, 611, 88, 247, 248046]
_MASK = [True, False, True, True, True]
_N = 5
_ARMS = ((31, 1.0), (83, 0.0))  # Seed and assigned reward, fixed before either draw.
_SETTINGS = {"chunk": 4, "seed": 0, "epochs": 2, "lr": 1e-4, "clip": 1.0, "kl": 0.001}


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _config():
    root = Path(__file__).resolve().parents[2]
    cfg = gen.read(root / "configs/investigator_bonsai_from_scratch.json")
    # One-position prefill makes the residual at each supervised index directly
    # comparable to a full decode. Exercise the transition after just five tokens.
    cfg.update(
        prefill_step_size=1,
        quantized_kv_start=5,
        device_context_tokens=32,
        team={"max_prompt_tokens": len(_PROMPT)},
    )
    return cfg


def _prefill(model, tap, cfg, output):
    """Test a shared opening, two longer prefixes and a rebuild between them."""
    import mlx.core as mx

    from .update import SharedPrefill, supervised_features

    prompts = [_PROMPT, [123, 264, 710, 1235], [123, 264, 99, 1235], [123, 264, 99, 1236]]
    expected = [(None, 0), ("latest", 3), ("opening", 2), ("latest", 3)]
    results = []
    with tempfile.TemporaryDirectory(dir=output) as temp:
        prefix = SharedPrefill(temp, prompts, cfg["prefill_step_size"])
        for i, prompt in enumerate(prompts):
            example = {"prompt": prompt, "tokens": _LABELS[:3], "mask": _MASK[:3]}
            following = prompts[i + 1] if i + 1 < len(prompts) else ()
            data = supervised_features(model, tap, example, cfg, prefix=prefix, following=following)
            _check((prefix.loaded, prefix.reused) == expected[i], "Unexpected SFT prefix reuse")
            cold = supervised_features(model, tap, example, cfg)
            _check(
                all(mx.array_equal(data[k], cold[k]).item() for k in ("tokens", "h")),
                "Cached teacher forcing differs from a cold pass",
            )
            results.append(
                {"slot": prefix.loaded, "reused": prefix.reused, "equal_residual_rows": len(data["tokens"])}
            )
    return results


def _baseline(directory, params, cfg, output):
    import mlx.core as mx
    from mlx_lm.generate import maybe_quantize_kv_cache

    from ..bonsai import load_text
    from .adapter import attach

    model, _ = load_text(directory)
    prompt = mx.array([_PROMPT])
    bare = model(prompt)
    mx.eval(bare)
    tap = attach(model, params)
    wrapped = model(prompt)
    h = tap.last
    _check(mx.array_equal(bare, wrapped).item(), "Zero LoRA changed full-model logits")
    # Gold teacher-forced rows: collect the actual logits predicting each label
    # with a forward call per token. This does not use update.supervised_features.
    cache, selected = model.make_cache(), []
    for pos, token in enumerate(_PROMPT + _LABELS[:-1]):
        logits = model(mx.array([[token]]), cache=cache)
        mx.eval(logits)
        label = pos + 1 - len(_PROMPT)
        if label >= 0 and _MASK[label]:
            selected.append((tap.last[0], logits[0]))
        maybe_quantize_kv_cache(cache, **gen.long_turn_cache_options(cfg))
    del cache
    return bare, h, selected, _prefill(model, tap, cfg, output)


def _fit(output, job):
    from . import update

    folder = output / job["mode"]
    folder.mkdir()
    path = folder / "job.json"
    gen.write(path, job)
    update.run(path, gen.sha(path))
    checkpoint = gen.read(folder / "checkpoint.json")
    _check(
        checkpoint["parent"] == job["policy"]["sha256"]
        and checkpoint["policy"]["sha256"] != checkpoint["parent"],
        "Invalid adapter lineage",
    )
    return checkpoint


def _gradient(directory, output, sft, initial, selected, trained):
    import mlx.core as mx
    import mlx.nn as nn

    from . import update
    from .adapter import Tail

    data = mx.load(str(output / "sft/supervised-00000.safetensors"))
    h, ids = data["h"], data["tokens"]
    _check(
        ids.tolist() == [v for v, keep in zip(_LABELS, _MASK, strict=True) if keep], "Wrong supervised labels"
    )
    tail = Tail.load(directory)
    for i, (row, logits) in enumerate(selected):
        _check(mx.array_equal(row, h[i : i + 1]).item(), "Misaligned supervised residual")
        _check(mx.array_equal(logits, tail(initial, row)).item(), "Tail differs from full forward pass")
    (loss, _, _), grad = mx.value_and_grad(update.objective)(
        initial, tail, h, ids, 1.0 / len(ids), sampling=None, suppressed=[], reference=None, penalty=0.0
    )
    _check(loss.item() == sft["history"][0]["objective"], "SFT objective does not replay")
    _check(
        all((grad[k] == 0).all().item() for k in grad if k.endswith("_a")),
        "The zero-initialized B matrices should block the first A gradient",
    )
    # The largest scalar derivative in this projection is less affected by
    # float32 cancellation. Compare to the independent cross-entropy primitive.
    b = initial["down_b"]
    idx = divmod(mx.argmax(mx.abs(grad["down_b"])).item(), b.shape[1])
    analytic = grad["down_b"][idx].item()

    def ce(delta):
        p = {**initial, "down_b": b.at[idx].add(delta)}
        return nn.losses.cross_entropy(tail(p, h), ids, reduction="mean").item()

    eps = 0.01
    numerical = (ce(eps) - ce(-eps)) / (2 * eps)
    _check(
        analytic != 0 and math.isclose(analytic, numerical, rel_tol=0.02, abs_tol=1e-4),
        f"SFT derivative mismatch: {analytic} vs {numerical}",
    )
    # After two steps both sides of each adapter are active. A unit direction
    # keeps the perturbation comparable across tensors of very different sizes.
    # Evaluate CE independently in double precision to resolve small A slopes.
    import numpy as np

    def reference(params):
        x = np.asarray(tail(params, h)).astype(np.float64)
        x -= x.max(axis=1, keepdims=True)
        return (np.log(np.exp(x).sum(axis=1)) - x[np.arange(len(ids)), ids.tolist()]).mean()

    (_, _, _), active = mx.value_and_grad(update.objective)(
        trained, tail, h, ids, 1.0 / len(ids), sampling=None, suppressed=[], reference=None, penalty=0.0
    )
    checks = {}
    for key, g in sorted(active.items()):
        slope = mx.linalg.norm(g).item()
        _check(0 < slope < math.inf, f"Missing trained gradient for {key}")
        direction = g / slope
        step = 0.02 if key.endswith("_a") else 0.001
        plus = reference({**trained, key: trained[key] + step * direction})
        minus = reference({**trained, key: trained[key] - step * direction})
        observed = float(plus - minus) / (2 * step)
        _check(
            math.isclose(slope, observed, rel_tol=0.02),
            f"Trained derivative mismatch for {key}: {slope} vs {observed}",
        )
        checks[key] = {"autodiff": slope, "central_difference": observed, "epsilon": step}
    return {
        "factor": "down_b",
        "index": idx,
        "autodiff": analytic,
        "central_difference": numerical,
        "epsilon": eps,
        "aligned_rows": len(ids),
        "trained_directions": checks,
    }


def _continuation(directory, output, sft, initial, args):
    """Compare saved Adam moments and the next step against uninterrupted SFT."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    from . import update
    from .adapter import Tail, load_factors

    def equal(left, right):
        a, b = dict(tree_flatten(left)), dict(tree_flatten(right))
        return a.keys() == b.keys() and all(mx.array_equal(a[k], b[k]).item() for k in a)

    tail = Tail.load(directory)
    labels = [v for v, keep in zip(_LABELS, _MASK, strict=True) if keep]
    item = {
        "file": str(output / "sft/supervised-00000.safetensors"),
        "sha256": sft["features"][0]["sha256"],
        "tokens": labels,
        "weight": 1.0 / len(labels),
    }
    job = {"mode": "sft", "settings": _SETTINGS, "suppressed": []}
    live = update._optimizer(job)
    params = initial
    for _ in range(_SETTINGS["epochs"]):
        params, _ = update.step(tail, params, live, [item], job, None, args.hidden_size)
    restored = update._optimizer({**job, "optimizer": sft["optimizer"]})
    saved = load_factors(sft["policy"], args)
    _check(equal(params, saved) and equal(live.state, restored.state), "SFT checkpoint differs from replay")
    expected, _ = update.step(tail, params, live, [item], job, None, args.hidden_size)
    actual, _ = update.step(tail, saved, restored, [item], job, None, args.hidden_size)
    _check(
        equal(expected, actual)
        and equal(live.state, restored.state)
        and restored.step.item() == _SETTINGS["epochs"] + 1,
        "Restored Adam continuation differs",
    )
    return {"step": restored.step.item(), "equal_factors": len(actual), "state_equal": True}


def _sample(model, tokenizer, tap, cfg, suppressed, seed, path):
    """Run native sampling then capture independently with the same draw seed."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm import stream_generate
    from mlx_lm.models.cache import QuantizedKVCache
    from mlx_lm.sample_utils import apply_top_k, apply_top_p, make_sampler

    from .adapter import Recorder

    sampling = cfg["models"]["qwen"]["sampling"]
    recorder = Recorder(tap, sampling)

    def suppress(_, logits):
        return logits.at[..., mx.array(suppressed)].add(-float("inf"))

    def draw(sampler):
        cache = model.make_cache()
        mx.random.seed(seed)
        yield from stream_generate(
            model,
            tokenizer,
            _PROMPT,
            sampler=sampler,
            max_tokens=_N,
            prompt_cache=cache,
            prefill_step_size=cfg["prefill_step_size"],
            logits_processors=[suppress] if suppressed else None,
            **gen.long_turn_cache_options(cfg),
        )
        switched = [layer for layer in cache if isinstance(layer, QuantizedKVCache)]
        _check(
            switched and all(c.bits == 8 and c.offset > cfg["quantized_kv_start"] for c in switched),
            "No observed decode beyond the forced KV transition",
        )

    tokens, reference, errors = [], [], []
    for response in draw(make_sampler(**sampling)):
        token = int(response.token)
        tokens.append(token)
        # stream_generate reports pre-filter log probabilities. Apply the
        # pinned MLX-LM processors, temperature, and renormalize on the support.
        allowed = apply_top_p(response.logprobs[None], sampling["top_p"])
        scaled = apply_top_k(allowed, sampling["top_k"]) * (1.0 / sampling["temp"])
        value = nn.log_softmax(scaled.astype(mx.float32))[0, token].item()
        reference.append(value)
        normalizer = math.fsum(math.exp(x) for x in mx.topk(scaled, sampling["top_k"])[0].tolist())
        errors.append(abs(value - (scaled[0, token].item() - math.log(normalizer))))
    _check(len(tokens) == _N and max(errors) < 1e-5, "Short sample or incorrect probability normalization")
    for response in draw(recorder.sample):
        recorder.accept(int(response.token))
    digest = recorder.save(path)
    captured = mx.load(str(path))
    _check(tokens == captured["tokens"].tolist(), "Recorder changed the native sample")
    _check(reference == captured["logp"].tolist(), "Behavior likelihood differs from native sampling")
    return {
        "file": str(path),
        "sha256": digest,
        "tokens": tokens,
        "seed": seed,
        "native_logp": reference,
        "max_normalization_error": max(errors),
        "excluded_lookahead": len(recorder.pending),
    }


def _reload(directory, policy, prefix, previous, cfg, suppressed, output=None):
    import mlx.core as mx

    from ..bonsai import load_text
    from .adapter import attach, load_factors

    model, tokenizer = load_text(directory)
    tap = attach(model, load_factors(policy, model.args))
    logits = model(mx.array([_PROMPT]))
    _check(mx.array_equal(tap.last, prefix).item(), "Frozen pre-adapter residual changed")
    delta = mx.abs(logits - previous).max().item()
    _check(0 < delta < math.inf, "Reloaded policy did not change logits")
    items = []
    if output is not None:
        for i, (seed, reward) in enumerate(_ARMS):
            item = _sample(model, tokenizer, tap, cfg, suppressed, seed, output / f"arm-{i}.safetensors")
            other = _ARMS[1 - i][1]
            items.append({**item, "synthetic_reward": reward, "weight": (reward - other) / 2})
        _check(items[0]["tokens"] != items[1]["tokens"], "Identical draws provide no paired signal")
    return logits, delta, items


def _policy_gradient():
    """Analytic oracle with known support, suppressed logits and nonzero drift."""
    import mlx.core as mx
    import numpy as np

    from .update import objective

    logits = np.array([0.2, 1.3, -1.0, 0.9, 0.4, 2.0])
    ref = np.array([0.4, 0.1, -0.3, 0.7, 0.8, -0.2])
    temp, penalty, label = 0.7, 0.017, 3

    def softmax(x):
        return np.exp(x) / np.exp(x).sum()

    p = softmax(logits)
    ratio = np.log(p / softmax(ref))
    drift = p @ ratio
    errors = []
    # Suppress the largest logit. First let top-p, then top-k, decide
    # which remaining tokens are possible. Neither cutoff is near a tie.
    for mass, support in ((0.6, [1, 3]), (0.95, [1, 3, 4])):
        behavior = np.zeros_like(logits)
        behavior[support] = softmax(logits[support] / temp)
        sampling = {"top_k": 3, "top_p": mass, "temp": temp, "min_p": 0.0}
        for weight in (-0.375, 0.375):
            (loss, _, kl), grad = mx.value_and_grad(objective)(
                mx.array(logits.tolist()),
                lambda params, _: params[None],
                None,
                mx.array([label]),
                weight,
                sampling=sampling,
                suppressed=[5],
                reference=mx.array(ref.tolist()),
                penalty=penalty,
            )
            expected = weight / temp * (behavior - np.eye(len(p))[label]) + penalty * p * (ratio - drift)
            errors.extend(
                [
                    float(np.max(np.abs(np.asarray(grad) - expected))),
                    abs(kl.item() - drift),
                    abs(loss.item() - (-weight * math.log(behavior[label]) + penalty * drift)),
                ]
            )
    _check(max(errors) < 1e-6, f"Sampled gradient or drift differs from analytic result: {max(errors)}")
    return {"cases": 4, "max_absolute_error": float(max(errors)), "reference_kl": float(drift)}


def _tamper(job, output, args, suppressed):
    """Even a rehashed feature with a false likelihood must fail the numeric guard."""
    import mlx.core as mx
    import mlx.optimizers as optim

    from . import update
    from .adapter import Tail, load_factors, save_training_tensors

    params = load_factors(job["policy"], args)
    item = job["items"][0]
    altered = output / "negative-control.safetensors"
    data = mx.load(item["file"])
    data["logp"] = data["logp"].at[0].add(-0.125)
    save_training_tensors(altered, data)
    bad = {**item, "file": str(altered), "sha256": gen.sha(altered)}
    try:
        update.step(
            Tail.load(job["model"]),
            params,
            optim.Adam(_SETTINGS["lr"]),
            [bad],
            {**job, "suppressed": suppressed},
            params,
            args.hidden_size,
        )
    except ValueError as exc:
        if "Recomputed action likelihood differs" in str(exc):
            return str(exc)
        raise
    raise ValueError("An altered sampled likelihood was accepted")


def run(directory, output):
    """A fixed-size test, deliberately separate from the experiment controller."""
    directory, output = Path(directory).resolve(strict=True), Path(output).resolve()
    if output.is_relative_to(directory):
        raise ValueError("Keep probe artifacts outside the model directory")
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    import mlx.core as mx

    from .adapter import factors, load_factors

    cfg = _config()
    mx.set_memory_limit(mx.device_info()["max_recommended_working_set_size"])
    mx.set_cache_limit(cfg["mlx_cache_limit_bytes"])
    mx.random.seed(_SETTINGS["seed"])
    stats = {
        "status": "running",
        "scope": "Synthetic numeric check only. No repair or learning evidence.",
        "model": str(directory),
        "device": mx.device_info(),
        "stages": {},
        "paid_usd": 0,
    }
    path = output / "probe.json"
    gen.write(path, stats)

    def stage(name, function, *args):
        gc.collect()
        mx.clear_cache()
        mx.reset_peak_memory()
        start = time.monotonic()
        values = function(*args)
        mx.synchronize()
        stats["stages"][name] = {"seconds": time.monotonic() - start, "peak_bytes": mx.get_peak_memory()}
        gen.write(path, stats)
        return values

    stage("verify", gen.verify_model, directory, gen.BONSAI)
    stats["policy_gradient"] = stage("policy_gradient", _policy_gradient)
    manifest = gen.sha(directory / "quiblet-manifest.json")
    args = SimpleNamespace(**gen.read(directory / "config.json")["text_config"])
    suppressed = gen.read(directory / "generation_config.json").get("suppress_tokens", [])
    initial = factors(args.hidden_size, args.intermediate_size, 8, _SETTINGS["seed"])
    bare, prefix, rows, hits = stage("zero", _baseline, directory, initial, cfg, output)
    stats.update(zero_logits_equal=True, base=manifest, kv=gen.long_turn_cache_options(cfg), sft_prefill=hits)
    job = {"model": str(directory), "settings": _SETTINGS, "config": cfg, "synthetic_probe": True}
    base = {"adapter": None, "rank": 8, "base": manifest, "sha256": manifest}
    example = {"prompt": _PROMPT, "tokens": _LABELS, "mask": _MASK, "weight": 1.0}
    sft = stage("sft", _fit, output, {**job, "mode": "sft", "policy": base, "items": [example]})
    params = load_factors(sft["policy"], args)
    _check(
        all(not mx.array_equal(params[k], initial[k]).item() for k in initial),
        "An adapter factor was unchanged after two SFT steps",
    )
    stats["sft"] = sft["history"]
    stats["gradient"] = stage("gradient", _gradient, directory, output, sft, initial, rows, params)
    stats["optimizer_continuation"] = stage(
        "continuation", _continuation, directory, output, sft, initial, args
    )
    logits, delta, items = stage(
        "sampling", _reload, directory, sft["policy"], prefix, bare, cfg, suppressed, output
    )
    stats.update(sft_max_logit_change=delta, arms=items)
    rl_job = {
        **job,
        "mode": "rloo",
        "policy": sft["policy"],
        "reference": sft["policy"],
        "items": items,
        "divisor": 2.0,
    }
    stats["tamper_rejected"] = stage("tamper", _tamper, rl_job, output, args, suppressed)
    rl = stage("rloo", _fit, output, rl_job)
    expected = -sum(arm["weight"] * sum(arm["native_logp"]) for arm in items)
    _check(
        math.isclose(rl["history"][0]["objective"], expected, abs_tol=1e-5),
        "Paired RL objective differs from the native sample",
    )
    _, delta, _ = stage("rl_reload", _reload, directory, rl["policy"], prefix, logits, cfg, suppressed)
    stats.update(
        status="passed",
        rloo=rl["history"],
        rl_max_logit_change=delta,
        seconds=time.monotonic() - started,
        max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        peak_bytes=max(v["peak_bytes"] for v in stats["stages"].values()),
    )
    gen.write(path, stats)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    options = parser.parse_args()
    result = run(options.model, options.output)
    print(json.dumps({key: result[key] for key in ("status", "scope", "seconds", "peak_bytes")}))
