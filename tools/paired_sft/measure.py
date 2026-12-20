"""Score the reloaded adapter on the same teacher labels, without taking a step."""

import fcntl
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from quiblet import investigator as gen
from quiblet.learning.journal import check_checkpoint


def measure(directory, choices):
    import mlx.core as mx

    from quiblet.learning.adapter import Tail, factors, load_factors, token_logp
    from quiblet.learning.update import feature_rows

    started = time.monotonic()
    job = gen.read(directory / "job.json")
    result = gen.read(directory / "checkpoint.json")
    check_checkpoint(result)
    cfg = job["settings"]
    if job["mode"] != "sft" or job["policy"]["adapter"] or cfg["epochs"] != 1:
        raise ValueError("Expected one supervised update from the frozen base")
    model = Path(job["model"])
    gen.verify_model(model, job["config"]["models"]["qwen"])
    mx.set_memory_limit(mx.device_info()["max_recommended_working_set_size"])
    mx.set_cache_limit(job["config"]["mlx_cache_limit_bytes"])
    dims = SimpleNamespace(**gen.read(model / "config.json")["text_config"])
    initial = factors(dims.hidden_size, dims.intermediate_size, cfg["rank"], cfg["seed"])
    fitted = load_factors(result["policy"], dims)
    for name in initial:
        if name.endswith("_a") and not mx.array_equal(initial[name], fitted[name]).item():
            raise ValueError("First-step A factor differs from its registered initialization")

    tail = Tail.load(model)
    before, after = mx.zeros(2)
    margins = {}
    for i, (row, receipt) in enumerate(zip(job["items"], result["features"], strict=True)):
        labels = [t for t, keep in zip(row["tokens"], row["mask"], strict=True) if keep]
        item = dict(
            file=directory / f"supervised-{i:05d}.safetensors", tokens=labels, sha256=receipt["sha256"]
        )
        data = feature_rows(item, dims.hidden_size, dims.vocab_size, False)
        weight = row["weight"] / len(labels)
        for start in range(0, len(labels), cfg["chunk"]):
            part = slice(start, start + cfg["chunk"])
            h, ids = data["h"][part], data["tokens"][part]
            base, adapted = tail(initial, h), tail(fitted, h)
            before = before - weight * token_logp(base, ids).sum()
            after = after - weight * token_logp(adapted, ids).sum()
            mx.eval(before, after)
            choice = choices.get(str(i))
            if choice and start <= choice["offset"] < start + len(ids):
                j = choice["offset"] - start
                target, other = choice["target"], choice["other"]
                if labels[choice["offset"]] != target or target == other:
                    raise ValueError("Choice labels changed")
                # Conditional log odds before any temperature or sampling filters.
                margins[choice["case"]] = {
                    name: logits[j, target].item() - logits[j, other].item()
                    for name, logits in (("before", base), ("after", adapted))
                }
    return dict(
        checkpoint_sha256=gen.sha(directory / "checkpoint.json"),
        before=before.item(),
        after=after.item(),
        choice_log_odds=margins,
        seconds=time.monotonic() - started,
        mlx_peak_bytes=mx.get_peak_memory(),
    )


def run(directory, output, choices):
    # A worker can outlive its controller. Serialize with it and any retry of
    # the optimizer. The parent checks the published score against the checkpoint.
    with (directory / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not output.exists():
            gen.write(output, measure(directory, choices))


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), json.loads(sys.argv[3]))
