"""Reconstruct supervised decisions from the two verified one-step jobs."""

import json
import math
import time
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from quiblet import investigator as gen
from quiblet.cases import verified_bytes
from quiblet.learning import journal, study
from quiblet.supervision import ExecutionControl, fingerprint
from tools.paired_sft import checkpoint
from tools.sft_followup import diagnostics


def request(plan, arm, source):
    from tools.paired_sft import pilot

    folder = pilot.OUTPUT / "jobs" / arm["context"] / "update"
    original = json.loads(verified_bytes(folder / "job.json", source["job_sha256"]))
    items = []
    for i, (row, receipt) in enumerate(zip(original["items"], source["features"], strict=True)):
        labels = [t for t, keep in zip(row["tokens"], row["mask"], strict=True) if keep]
        diagnostics.selection(labels)
        path = folder / f"supervised-{i:05}.safetensors"
        if path.resolve() != path or receipt["count"] != len(labels):
            raise ValueError("Invalid cached feature reference")
        items.append(
            dict(
                file=str(path),
                sha256=receipt["sha256"],
                case=row["case"],
                tokens=labels,
                weight=row["weight"] / len(labels),
            )
        )
    job = study.update_job(plan, "sft", source, items)
    if job["optimizer"] is None or original["settings"] != dict(job["settings"], epochs=1):
        raise ValueError("Expected continuation with identical optimizer settings")
    return dict(
        job,
        name_mass=arm["name_mass"],
        features=source["features"],
        choices=plan["paired"]["choices"],
        parent_loss=source["fit"]["after"],
        parent_odds={k: v["after"] for k, v in source["fit"]["choice_log_odds"].items()},
    )


def _tensors(result, job):
    old = load_file(job["policy"]["adapter"])
    shapes = {k: v.shape for k, v in old.items()}
    factors = checkpoint._load(Path(result["policy"]["adapter"]), shapes)
    moments = {k + suffix: shape for k, shape in shapes.items() for suffix in (".m", ".v")}
    state = checkpoint._load(
        Path(result["optimizer"]["file"]),
        {**moments, "step": (), "learning_rate": ()},
        {"step": (np.uint64,)},
    )
    if (
        state["step"] != job["settings"]["epochs"] + 1
        or state["learning_rate"] != np.float32(job["settings"]["lr"])
        or any(np.array_equal(old[k], v) for k, v in factors.items())
        or any(np.any(v < 0) or not v.any() for k, v in state.items() if k.endswith(".v"))
    ):
        raise ValueError("Invalid continued factors or Adam state")


def verify(folder, job, source, result):
    journal.check_checkpoint(result)
    cfg = job["settings"]
    count = sum(len(item["tokens"]) for item in job["items"])
    if job["name_mass"]:
        count += sum(diagnostics.selection(item["tokens"])[1] - 4 for item in job["items"])
    history = result["history"]
    fit = gen.read(checkpoint._regular(folder / "fit.json"))
    if (
        fingerprint(gen.read(folder / "job.json")) != fingerprint(job)
        or result["mode"] != "sft"
        or result["parent"] != source["policy"]["sha256"]
        or result["features"] != source["features"]
        or result["versions"] != source["versions"]
        or result["parameters"] != source["parameters"]
        or result["policy"]
        != dict(job["policy"], adapter=str(folder / "adapter.safetensors"), sha256=fit["policy_sha256"])
        or result["optimizer"]["file"] != str(folder / "optimizer.safetensors")
        or len(history) != cfg["epochs"]
        or not 0 < result["preparation_seconds"] < result["worker_seconds"]
        or not result["mlx_peak_bytes"] > 0
        or fit != result["fit"]
        or fit["before"]["loss"] != job["parent_loss"]
        or fit["before"]["choice_log_odds"] != job["parent_odds"]
        or (not job["name_mass"] and history[0]["objective"] != job["parent_loss"])
    ):
        raise ValueError("Follow-up checkpoint disagrees with source, score or training job")
    for step, row in enumerate(history, 2):
        if (
            row["step"] != step
            or row["tokens"] != count
            or row["kl_per_token"] != 0
            or not all(math.isfinite(x) and x >= 0 for x in row.values())
            or not row["gradient_norm"]
            or not row["change_norm"]
        ):
            raise ValueError("Invalid supervised step")
    for score in (fit["before"], fit["after"]):
        if (
            score["choice_log_odds"].keys() != job["parent_odds"].keys()
            or not math.isfinite(score["loss"])
            or score["loss"] < 0
            or score["test"] != diagnostics._summary(score["rows"])
            or any(
                row["case"] != item["case"] or row["action"] != diagnostics.selection(item["tokens"])[0]
                for row, item in zip(score["rows"], job["items"], strict=True)
            )
        ):
            raise ValueError("Invalid training diagnostics")
    _tensors(result, job)


def run(root, folder, job, source):
    folder.mkdir(exist_ok=True)
    spec, output = folder / "job.json", folder / "checkpoint.json"
    if folder.resolve() != folder or any(p.is_symlink() for p in folder.iterdir()):
        raise ValueError("Linked optimizer output")
    if not spec.exists():
        gen.write(spec, job)
    if fingerprint(gen.read(spec)) != fingerprint(job):
        raise ValueError("Changed follow-up request")
    control = ExecutionControl(stop_path=root / "STOP", deadline_unix_seconds=time.time() + 3 * 3600)
    study.run_worker(control, output, "tools.sft_followup.worker", spec, gen.sha(spec))
    result = dict(gen.read(output), fit=gen.read(folder / "fit.json"))
    verify(folder, job, source, result)
    return result
