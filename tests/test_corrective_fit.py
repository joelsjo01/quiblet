"""Verify the corrective host boundary without requiring MLX on the host."""

import numpy as np
import pytest
from safetensors.numpy import load_file

from quiblet import investigator as gen
from quiblet.learning.plan import DEFAULTS
from quiblet.supervision import ExecutionControl
from quiblet_fixtures.checkpoints_sft import _save
from tools.corrective_sft import fit


@pytest.fixture
def ready(update):
    folder, old, result = update
    config = dict(old["config"], team={"max_prompt_tokens": 64}, device_context_tokens=128)
    plan = dict(settings=DEFAULTS, model=old["model"], config=config)
    tokens = [198, 248069, 271, 248058, 198, 27, 1628, 51742, 29, 198, 248059, 248046]
    item = dict(old["items"][0], weight=1.0, tokens=tokens, mask=[False] * 3 + [True] * 9)
    args = dict(plan=plan, base=old["policy"], items=[item])
    job = fit._request(**args)
    assert job["settings"]["epochs"] == 8
    assert job["settings"]["lr"] == 0.0001
    assert job["optimizer"] is None and job["policy"]["adapter"] is None
    gen.write(folder / "job.json", job)
    data = {"h": np.ones((9, 16), np.float32), "tokens": np.array(tokens[3:], np.int32)}
    checksum = _save(folder / "supervised-00000.safetensors", data)
    result["features"][0].update(count=9, sha256=checksum)
    result["job_sha256"] = gen.sha(folder / "job.json")
    result["history"] = [dict(result["history"][0], tokens=9) for _ in range(8)]
    moments = folder / "optimizer.safetensors"
    state = load_file(moments)
    for k in state:
        if k.endswith((".m", ".v")):
            state[k] = np.full_like(state[k], 1e-6)
    state["step"] = np.array(8, np.uint64)
    result["optimizer"]["sha256"] = _save(moments, state)
    gen.write(folder / "checkpoint.json", result)
    gen.write(
        folder / "loss.json",
        dict(
            checkpoint_sha256=gen.sha(folder / "checkpoint.json"),
            before=1.0,
            after=1.1,  # Negative results are valid.
            seconds=1.0,
            mlx_peak_bytes=32,
        ),
    )
    return folder, args


def _resume(folder, args):
    return fit.train(folder, **args, control=ExecutionControl(), pause=folder.parent / "PAUSE")


def test_reuse_complete_fit_and_reject_changed_reload(ready, monkeypatch):
    folder, args = ready
    monkeypatch.setattr(fit.study.flow, "controlled_process", lambda *_a, **_kw: pytest.fail("worker rerun"))
    result = _resume(folder, args)
    fit.verify(folder, **args, result=result)
    gen.write(folder / "loss.json", dict(result["fit"], after=0.1))
    with pytest.raises(ValueError, match="reloaded loss"):
        fit.verify(folder, **args, result=result)


@pytest.mark.parametrize("change", ["mask", "weight", "prompt", "adapter", "truncated"])
def test_refuse_mismatched_training_inputs(ready, change):
    folder, args = ready
    row = args["items"][0]
    if change == "mask":
        row["mask"][2] = True
    elif change == "weight":
        row["weight"] = 0.1
    elif change == "prompt":
        row["prompt"][0] += 1
    elif change == "adapter":
        args["base"]["adapter"] = "previous.safetensors"
    elif change == "truncated":
        row["tokens"].pop()
    with pytest.raises(ValueError):
        _resume(folder, args)


@pytest.mark.parametrize("change", ["gradient", "history", "features", "step"])
def test_reject_incomplete_or_corrupt_fit(ready, change):
    folder, args = ready
    path = folder / "checkpoint.json"
    saved = gen.read(path)
    if change == "gradient":
        saved["history"][-1]["gradient_norm"] = 0
    elif change == "history":
        saved["history"].pop()
    elif change == "features":
        row = folder / "supervised-00000.safetensors"
        data = load_file(row)
        data["tokens"] = data["tokens"][::-1].copy()
        saved["features"][0]["sha256"] = _save(row, data)
    elif change == "step":
        state = load_file(saved["optimizer"]["file"])
        state["step"] = np.array(7, np.uint64)
        saved["optimizer"]["sha256"] = _save(saved["optimizer"]["file"], state)
    gen.write(path, saved)
    gen.write(folder / "loss.json", dict(gen.read(folder / "loss.json"), checkpoint_sha256=gen.sha(path)))
    with pytest.raises(ValueError):
        _resume(folder, args)


def test_pause_between_optimizer_and_reload(ready, monkeypatch):
    folder, args = ready
    fresh = folder / "fresh"
    pause = folder / "PAUSE"

    def run(control, output, module, *inputs):
        assert module == "quiblet.learning.update"
        assert inputs == (fresh / "job.json", gen.sha(fresh / "job.json"))
        for name in ("adapter.safetensors", "optimizer.safetensors", "supervised-00000.safetensors"):
            (fresh / name).write_bytes((folder / name).read_bytes())
        saved = gen.read(folder / "checkpoint.json")
        saved["policy"]["adapter"] = str(fresh / "adapter.safetensors")
        saved["optimizer"]["file"] = str(fresh / "optimizer.safetensors")
        gen.write(output, saved)
        pause.touch()

    monkeypatch.setattr(fit.study, "run_worker", run)
    with pytest.raises(InterruptedError, match="scoring"):
        _resume(fresh, args)
