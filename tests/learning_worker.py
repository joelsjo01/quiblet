"""Opt-in real MLX worker round trip on a disposable SFT adapter.

Run with the host interpreter. No target, private panel or teacher is accessed.
Rewards and the refit boundary are synthetic. Never use these outputs for study jobs.
"""

import argparse
import os
import subprocess
from pathlib import Path

from quiblet import investigator as gen, team_memory
from quiblet.learning.journal import check_checkpoint
from quiblet.team_investigator import ROOT, team_tools, validate_config


def check(condition, message):
    if not condition:
        raise ValueError(message)


def optimize(root, interpreter, base, mode, items, *, drift_reference=None):
    path = root / ("drift" if drift_reference else mode)
    path.mkdir()
    job = path / "job.json"
    cfg = base["settings"]
    online = mode == "rloo"
    spec = {
        **base,
        "items": items,
        "mode": mode,
        "synthetic_probe": True,
        "reference": (drift_reference or base["policy"]) if online else None,
        "optimizer": None,
        "divisor": 2048 if online else 1,
        "settings": {**cfg, "epochs": 1, "lr": cfg["rl_lr" if online else "sft_lr"]},
    }
    gen.write(job, spec)
    subprocess.run(
        [str(interpreter), "-m", "quiblet.learning.update", str(job), gen.sha(job)], cwd=ROOT, check=True
    )
    checkpoint = gen.read(path / "checkpoint.json")
    check_checkpoint(checkpoint)
    check(checkpoint["parent"] == base["policy"]["sha256"], "Wrong parent")
    return checkpoint["history"][0]


def check_drift(root):
    """Zero advantages isolate the drift gradient against a different frozen policy."""
    spec = gen.read(root / "rloo/job.json")
    refit = gen.read(root / "refit/checkpoint.json")
    check_checkpoint(refit)
    check(
        spec["synthetic_probe"] and refit["parent"] == spec["policy"]["sha256"],
        "Expected paired synthetic worker outputs",
    )
    items = [{**item, "weight": 0.0} for item in spec["items"]]
    drift = optimize(
        root, ROOT / ".venv-mlx/bin/python", spec, "rloo", items, drift_reference=refit["policy"]
    )
    check(
        drift["kl_per_token"] > 0 and drift["gradient_norm"] > 0 and drift["change_norm"] > 0,
        "Different frozen policies produced no drift signal",
    )
    return drift


def run(checkpoint, output):
    os.environ.pop("OPENAI_API_KEY", None)
    root = output.resolve()
    sft = gen.read(checkpoint)
    check_checkpoint(sft)
    check(sft["mode"] == "sft", "Expected a local SFT fixture checkpoint")
    source = gen.read(checkpoint.parent / "job.json")
    check(gen.sha(checkpoint.parent / "job.json") == sft["job_sha256"], "SFT job differs")
    model, config = Path(source["model"]), source["config"]
    check(
        not root.is_relative_to(model) and not root.is_relative_to(checkpoint.parent),
        "Choose an independent output directory",
    )
    root.mkdir(parents=True)
    interpreter = ROOT / ".venv-mlx/bin/python"
    messages = [
        {"role": "system", "content": "You are a Python programmer."},
        {"role": "user", "content": "Write a Python script that prints Hello."},
    ]
    tools = team_tools(config=config)[:1]
    n = len(team_memory.load_encoder(model, config, tools)(messages))
    config["team"].update(max_prompt_tokens=n, rebuild_prompt_tokens=n - 1)
    config.update(prefix_cache=True, quantized_kv_start=n + 2, device_context_tokens=n + 48)
    validate_config(config)
    gen.write(root / "config.json", config)
    proto = root / "prompt.json"
    gen.prepare_messages(root / "config.json", messages, proto, tools=tools)
    items, cache, previous = [], [], None
    for i, seed in enumerate((7299, 7300)):
        out = root / f"arm-{i}"
        result = gen.generate(
            proto,
            model,
            "qwen",
            1,
            out,
            interpreter,
            sampling_seed=seed,
            learning={"policy": sft["policy"], "capture": True},
            prefix_cache_directory=root / "kv",
            prefix_cache_parent=previous,
        )
        check(result["status"] in ("response_ready", "generated"), "Bonsai worker failed")
        check(result.get("quantized_attention_layers", 0) > 0, "Missed the forced cache transition")
        previous = out / "generation.json"
        cache.append(result["prefix_cache"]["cached_tokens"])
        tokens = gen.read(out / "response-tokens.json")
        check(len(tokens) == result["recorded_generation_tokens"], "Token accounting differs")
        items.append(
            {
                "file": str(out / "features.safetensors"),
                "sha256": result["features_sha256"],
                "tokens": tokens,
                "weight": (1 - 2 * i) / 2048,
            }
        )
    check(cache[0] == 0 and cache[1] > 0, "Expected cold then warm prefill")
    check(items[0]["tokens"] != items[1]["tokens"], "Identical draws cannot test opposed advantages")
    base = {"policy": sft["policy"], "config": config, "model": str(model), "settings": source["settings"]}
    rl = optimize(root, interpreter, base, "rloo", items)
    check(rl["tokens"] == sum(len(i["tokens"]) for i in items), "Incomplete probability check")
    count = len(items[0]["tokens"]) - 3
    check(count > 0, "Too few labels for a suffix check")
    refit = optimize(root, interpreter, base, "refit", [{**items[0], "offset": 3, "weight": 1 / count}])
    check(refit["tokens"] == count, "Refit included pre-action tokens")
    drift = check_drift(root)
    gen.write(
        root / "probe.json",
        {
            "scope": "Synthetic advantages, action offset and drift reference",
            "status": "passed",
            "cached_tokens": cache,
            "rloo": rl,
            "refit": refit,
            "drift": drift,
        },
    )
    print(root / "probe.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.checkpoint, args.output)
