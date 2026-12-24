"""Fit one fresh adapter and validate every saved label, update and reload receipt."""

import math
from pathlib import Path

import numpy as np

from quiblet import investigator as gen
from quiblet.learning import journal, study
from quiblet.learning.plan import DEFAULTS
from quiblet.supervision import fingerprint
from tools.paired_sft import checkpoint

EPOCHS = 8


def _request(plan, base, items):
    settings = plan["settings"]
    model = Path(plan["model"])
    gen.verify_model(model, plan["config"]["models"]["qwen"])
    manifest = gen.sha(model / "quiblet-manifest.json")
    if settings not in (DEFAULTS, dict(DEFAULTS, epochs=EPOCHS)) or base != dict(
        rank=DEFAULTS["rank"], adapter=None, base=manifest, sha256=manifest
    ):
        raise ValueError("Expected the frozen investigator and registered corrective settings")
    if not items or not math.isclose(math.fsum(row["weight"] for row in items), 1.0, rel_tol=1e-10):
        raise ValueError("Expected a normalized mixture of supervised decisions")
    for row in items:
        # Bonsai's empty thinking transition is context. Label the complete native call and EOS.
        tokens, mask = row["tokens"], row["mask"]
        if (
            tokens[:4] != [198, 248069, 271, 248058]
            or tokens[-2:] != [248059, 248046]
            or tokens.count(248058) != 1
            or mask != [False] * 3 + [True] * (len(tokens) - 3)
            or any(type(x) is not bool for x in mask)
            or type(row["weight"]) not in (float, int)
            or not row["weight"] > 0
            or not 0 < len(row["prompt"]) <= plan["config"]["team"]["max_prompt_tokens"]
            or len(row["prompt"]) + len(tokens) > plan["config"]["device_context_tokens"]
        ):
            raise ValueError("Incomplete, truncated or incorrectly masked teacher action")
    spec = dict(plan, settings=dict(settings, epochs=EPOCHS))
    return study.update_job(spec, "sft", {"policy": base}, items)


def _tensors(folder, job, dims):
    hidden, intermediate = dims["hidden_size"], dims["intermediate_size"]
    rank = job["settings"]["rank"]
    shapes = {}
    for name in ("gate", "up", "down"):
        width, rows = (intermediate, hidden) if name == "down" else (hidden, intermediate)
        shapes[name + "_a"], shapes[name + "_b"] = (width, rank), (rank, rows)
    params = checkpoint._load(folder / "adapter.safetensors", shapes)
    moments = {k + suffix: shape for k, shape in shapes.items() for suffix in (".m", ".v")}
    state = checkpoint._load(
        folder / "optimizer.safetensors",
        {**moments, "step": (), "learning_rate": ()},
        {"step": (np.uint64,)},
    )
    if (
        state["step"] != EPOCHS
        or state["learning_rate"] != np.float32(job["settings"]["lr"])
        or any(not v.any() for v in params.values())
        or any(not v.any() or (v < 0).any() for k, v in state.items() if k.endswith(".v"))
    ):
        raise ValueError("Expected eight Adam updates to all six factors")
    return sum(v.size for v in params.values())


def _verify_update(folder, job, result):
    adapter = str(folder / "adapter.safetensors")
    metrics = ("objective", "nll", "gradient_norm", "change_norm")
    if (
        folder.resolve() != folder
        or fingerprint(gen.read(checkpoint._regular(folder / "job.json"))) != fingerprint(job)
        or result["mode"] != "sft"
        or result["parent"] != job["policy"]["sha256"]
        or result["policy"] != dict(job["policy"], adapter=adapter, sha256=result["policy"]["sha256"])
        or result["optimizer"]["file"] != str(folder / "optimizer.safetensors")
        or len(result["history"]) != EPOCHS
        or not 0 < result["preparation_seconds"] < result["worker_seconds"] < math.inf
        or type(result["mlx_peak_bytes"]) is not int
        or not result["mlx_peak_bytes"] > 0
        or not all(result["versions"][k] for k in ("mlx", "mlx-metal", "mlx-lm"))
    ):
        raise ValueError("Corrective update does not match the requested fit")
    checkpoint._regular(folder / "checkpoint.json")
    journal.check_checkpoint(result)
    dims = gen.read(Path(job["model"]) / "config.json")["text_config"]
    if _tensors(folder, job, dims) != result["parameters"]:
        raise ValueError("Unexpected adapter parameter count")
    count = checkpoint._features(folder, job, result["features"], dims["hidden_size"])
    for row in result["history"]:
        if (
            row["tokens"] != count
            or row["kl_per_token"] != 0
            or not all(checkpoint._nonnegative(row[k]) for k in metrics)
            or not row["gradient_norm"]
            or not row["change_norm"]
        ):
            raise ValueError("Invalid full-batch corrective update")


def _verify_loss(folder, result):
    score = checkpoint._regular(folder / "loss.json")
    fit = gen.read(score)
    if (
        result["fit"] != fit
        or result["loss_sha256"] != gen.sha(score)
        or fit["checkpoint_sha256"] != gen.sha(folder / "checkpoint.json")
        or fit["before"] != result["history"][0]["objective"]
        or not all(checkpoint._nonnegative(fit[k]) for k in ("before", "after", "seconds"))
        or type(fit["mlx_peak_bytes"]) is not int
        or not fit["mlx_peak_bytes"] > 0
    ):
        raise ValueError("Missing or inconsistent reloaded loss")


def verify(folder: Path, *, plan, base, items, result):
    """Recheck a journaled fit against the original lesson mixture before evaluation."""
    _verify_update(folder, _request(plan, base, items), result)
    _verify_loss(folder, result)


def train(folder: Path, *, plan, base, items, control, pause: Path):
    """Pause at worker boundaries. STOP interrupts the active worker through the controller."""
    job = _request(plan, base, items)
    if folder.resolve() != folder:
        raise ValueError("Linked fit directory")
    folder.mkdir(mode=0o700, exist_ok=True)
    if any(p.is_symlink() or p.is_file() and p.stat().st_nlink != 1 for p in folder.iterdir()):
        raise ValueError("Linked fit artifact")
    spec, output, loss = folder / "job.json", folder / "checkpoint.json", folder / "loss.json"
    if not spec.exists():
        if any(folder.iterdir()):
            raise ValueError("Unregistered fit artifacts")
        gen.write(spec, job, replace=False)
    if fingerprint(gen.read(spec)) != fingerprint(job) or (loss.exists() and not output.exists()):
        raise ValueError("Changed corrective request or missing checkpoint")
    if pause.exists() or control.poll():
        raise InterruptedError("Corrective fit paused or stopped")
    study.run_worker(control, output, "quiblet.learning.update", spec, gen.sha(spec))
    result = gen.read(output)
    _verify_update(folder, job, result)
    if pause.exists() or control.poll():
        raise InterruptedError("Corrective scoring paused or stopped")
    study.run_worker(control, loss, "tools.corrective_sft.fit_worker", folder, gen.sha(output))
    result.update(fit=gen.read(loss), loss_sha256=gen.sha(loss))
    _verify_loss(folder, result)
    return result
