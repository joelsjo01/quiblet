"""Independent CPU reconstruction of the paired study's one-step worker output."""

import json

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from quiblet import investigator as gen
from quiblet_fixtures.checkpoints_sft import _save
from tools.paired_sft.checkpoint import verify_pair, verify_update


def test_compare_tensor_values_instead_of_file_order(update):
    directory, _, result = update
    params = load_file(result["policy"]["adapter"])
    path = directory / "other.safetensors"
    save_file(params, path, metadata={"different": "header"})
    assert gen.sha(path) != result["policy"]["sha256"]
    other = {"policy": {"adapter": str(path)}}
    with pytest.raises(ValueError, match="Identical adapters"):
        verify_pair(result, other)
    params["gate_a"] *= -1
    _save(path, params)
    with pytest.raises(ValueError, match="initializations"):
        verify_pair(result, other)


def test_accept_saved_job_in_another_key_order_and_elapsed_time(update):
    directory, job, result = update
    prepared = json.loads(json.dumps(job, sort_keys=True))
    verify_update(directory, prepared, dict(result, elapsed_seconds=3.0))


@pytest.mark.parametrize(
    ("path", "replacement"),
    [
        (("optimizer", "file"), "stale.safetensors"),
        (("parent",), "other"),
        (("alias",), "base"),
        (("history", 0, "tokens"), 3),
        (("history", 0, "nll"), -1),
        (("history", 0, "change_norm"), 0),
        (("history", 0, "change_norm"), 0.03),
        (("history", 0, "gradient_norm"), 0.08),
        (("features", 0, "sha256"), "bad"),
        (("parameters",), 1),
        (("versions",), {}),
        (("preparation_seconds",), 3.0),
        (("worker_seconds",), -1),
        (("mlx_peak_bytes",), 0),
    ],
)
def test_reject_inconsistent_receipt(update, path, replacement):
    directory, job, result = update
    target = result
    for k in path[:-1]:
        target = target[k]
    target[path[-1]] = replacement
    gen.write(directory / "checkpoint.json", result)
    with pytest.raises(ValueError):
        verify_update(directory, job, result)


@pytest.mark.parametrize("change", ["job", "bytes", "missing", "reuse", "extra_step", "link"])
def test_reject_stale_or_incomplete_commit(update, change):
    directory, job, result = update
    if change == "job":
        job["items"][0]["prompt"][0] += 1
    elif change == "bytes":
        (directory / "job.json").write_text(json.dumps(job))
    elif change == "missing":
        (directory / "supervised-00000.safetensors").unlink()
    elif change == "reuse":
        result["features"][0].update(slot="latest", reused_prompt=4)
    elif change == "extra_step":
        result["history"].append(result["history"][0])
    elif change == "link":
        saved = directory / "adapter.safetensors"
        saved.symlink_to(saved.rename(directory / "another.safetensors"))
    gen.write(directory / "checkpoint.json", result)
    with pytest.raises(ValueError):
        verify_update(directory, job, result)


@pytest.mark.parametrize(
    ("file", "key", "value"),
    [
        ("policy", "up_b", np.nan),
        ("policy", "down_a", 1.0),
        ("policy", "gate_b", 0.0),
        ("optimizer", "step", 2),
        ("optimizer", "learning_rate", 0.01),
        ("optimizer", "gate_b.v", -1.0),
        ("optimizer", "gate_a.m", 1.0),
        ("optimizer", "down_b.m", np.inf),
        ("features", "tokens", 7),
        ("features", "h", np.nan),
        ("features", "h", "shape"),
        ("features", "h", "dtype"),
        ("policy", "up_a", "base"),
    ],
)
def test_reject_resigned_invalid_tensors(update, file, key, value):
    directory, job, result = update
    paths = dict(policy="adapter", optimizer="optimizer", features="supervised-00000")
    path = directory / (paths[file] + ".safetensors")
    tensors = {k: v.copy() for k, v in load_file(path).items()}
    if value == "shape":
        tensors[key] = tensors[key][:-1]
    elif value == "dtype":
        tensors[key] = tensors[key].astype(np.float16)
    elif value != "base":
        tensors[key][...] = value
    row = result["features"][0] if file == "features" else result[file]
    row["sha256"] = _save(path, tensors, "other" if value == "base" else None)
    gen.write(directory / "checkpoint.json", result)
    with pytest.raises(ValueError):
        verify_update(directory, job, result)
