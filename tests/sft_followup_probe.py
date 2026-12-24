"""Opt-in CPU test in .venv-mlx. Synthetic residuals, real optimizer and label IDs."""

import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from quiblet import investigator as gen
from quiblet.learning import update
from quiblet.learning.adapter import Tail, factors, load_factors
from tools.sft_followup import diagnostics, fit, replay, worker


def main(root):
    mx.set_default_device(mx.cpu)
    mx.random.seed(123)
    sampling = dict(top_k=20, top_p=0.95, temp=1.0, min_p=0.0)
    logits = mx.zeros((1, 248320)).at[0, 51742].add(40)
    assert replay._readout(logits, 28, sampling, []) == dict(
        test_probability=1.0, test_margin=40.0, recorded_branch_probability=0.0
    )
    assert replay._readout(logits, 28, sampling, [51742])["test_probability"] == 0.0
    dims = SimpleNamespace(hidden_size=8, intermediate_size=12, vocab_size=248320)
    tail = Tail(
        nn.RMSNorm(8),
        dict(up=nn.Linear(8, 12), gate=nn.Linear(8, 12), down=nn.Linear(12, 8)),
        nn.RMSNorm(8),
        nn.Linear(8, dims.vocab_size, bias=False),
    )
    items = []
    for i, suffix in enumerate(([51742, 29], [28, 29166, 29, 198, 15])):
        labels = [248058, 198, 27, 1628, *suffix]
        path = root / f"residual-{i}.safetensors"
        sha = worker._save(path, dict(h=mx.random.normal((len(labels), 8)), tokens=mx.array(labels)))
        items.append(
            dict(file=str(path), case="synthetic", sha256=sha, tokens=labels, weight=0.5 / len(labels))
        )
    cfg = dict(lr=0.0001, rank=2, chunk=8, clip=1.0, epochs=2)
    choices = {"1": dict(case="synthetic", offset=8, target=15, other=16)}
    job = dict(
        mode="sft",
        settings=cfg,
        items=items,
        suppressed=[],
        choices=choices,
        features=[dict(count=len(t["tokens"]), sha256=t["sha256"]) for t in items],
    )
    opt = update._optimizer(job)
    params, _ = update.step(tail, factors(8, 12, 2, 1), opt, items, job, None, 8)
    adapter, state = root / "a.safetensors", root / "m.safetensors"
    job["policy"] = dict(base="synthetic", rank=2, adapter=str(adapter), sha256=worker._save(adapter, params))
    job["optimizer"] = dict(file=str(state), sha256=worker._save(state, dict(tree_flatten(opt.state))))
    score = diagnostics.score(tail, params, items, dims, choices, 8)
    job.update(parent_loss=score["loss"], parent_odds=score["choice_log_odds"])
    controls = params
    for _ in range(cfg["epochs"]):
        controls, _ = update.step(tail, controls, opt, items, job, None, 8)
    for focus in [0.0, 0.25]:
        job["name_mass"] = focus
        directory = root / str(focus)
        directory.mkdir()
        gen.write(directory / "job.json", job)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            batch = worker.training_items(job, dims, Path(tmp))
            if focus:
                for i, (a, b) in enumerate(zip(batch[::2], batch[1::2], strict=True)):
                    assert b["tokens"] == ([51742] if i == 0 else [28, 29166])
                    assert a["weight"] * len(a["tokens"]) == 0.375
                    assert b["weight"] * len(b["tokens"]) == 0.125
        result = worker._learn(job, dims, tail, directory, time.monotonic())
        result["job_sha256"] = gen.sha(directory / "job.json")
        gen.write(directory / "checkpoint.json", result)
        current = load_factors(result["policy"], dims)
        assert all(mx.array_equal(current[k], v).item() == (not focus) for k, v in controls.items())
        source = dict(
            policy=job["policy"],
            features=job["features"],
            versions=result["versions"],
            parameters=sum(v.size for v in params.values()),
        )
        print("peak", result["mlx_peak_bytes"])
        fit.verify(directory, job, source, dict(result, fit=gen.read(directory / "fit.json")))
    print("Both objectives verified. Continued standard factors match uninterrupted training exactly.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp).resolve())
