"""Reproduce the starting objective and score the reloaded adapter from the same feature rows."""

import fcntl
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from quiblet import investigator as gen
from quiblet.learning.journal import check_checkpoint


def _measure(folder, expected):
    import mlx.core as mx

    from quiblet.learning.adapter import Tail, factors, load_factors, token_logp
    from quiblet.learning.update import feature_rows

    started = time.monotonic()
    job = gen.read(folder / "job.json")
    saved = gen.read(folder / "checkpoint.json")
    check_checkpoint(saved)
    model = Path(job["model"])
    gen.verify_model(model, job["config"]["models"]["qwen"])
    mx.set_memory_limit(mx.device_info()["max_recommended_working_set_size"])
    mx.set_cache_limit(job["config"]["mlx_cache_limit_bytes"])
    dims = SimpleNamespace(**gen.read(model / "config.json")["text_config"])
    cfg = job["settings"]
    initial = factors(dims.hidden_size, dims.intermediate_size, cfg["rank"], cfg["seed"])
    fitted = load_factors(saved["policy"], dims)
    if any(mx.array_equal(initial[k], fitted[k]).item() for k in initial):
        raise ValueError("Unchanged LoRA factor after corrective training")
    tail = Tail.load(model)
    before, after = mx.zeros(2)
    for i, (row, receipt) in enumerate(zip(job["items"], saved["features"], strict=True)):
        labels = [t for t, keep in zip(row["tokens"], row["mask"], strict=True) if keep]
        item = dict(file=folder / f"supervised-{i:05d}.safetensors", tokens=labels, sha256=receipt["sha256"])
        data = feature_rows(item, dims.hidden_size, dims.vocab_size, False)
        weight = row["weight"] / len(labels)
        for start in range(0, len(labels), cfg["chunk"]):
            part = slice(start, start + cfg["chunk"])
            h, ids = data["h"][part], data["tokens"][part]
            before = before - weight * token_logp(tail(initial, h), ids).sum()
            after = after - weight * token_logp(tail(fitted, h), ids).sum()
            mx.eval(before, after)
    if before.item() != saved["history"][0]["objective"] or not math.isfinite(after.item()):
        raise ValueError("Starting objective mismatch or non-finite reloaded loss")
    return dict(
        checkpoint_sha256=expected,
        before=before.item(),
        after=after.item(),
        seconds=time.monotonic() - started,
        mlx_peak_bytes=mx.get_peak_memory(),
    )


def run(folder, expected):
    output = folder / "loss.json"
    with (folder / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if gen.sha(folder / "checkpoint.json") != expected:
            raise ValueError("Checkpoint changed before reload")
        if not output.exists():
            score = _measure(folder, expected)
            if gen.sha(folder / "checkpoint.json") != expected:
                raise ValueError("Checkpoint changed during reload")
            gen.write(output, score, replace=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
