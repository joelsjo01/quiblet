"""Native patch measurement runs trusted code against the exact public target."""

import os
import sys

import pytest
import torch
from safetensors.torch import save_file

from quiblet.cases import digest, read_json, write_json
from quiblet.causal_lab import ResearchCase
from quiblet.public_patch import run_patch_benchmark
from quiblet.supervision import ControlledInterrupt, ExecutionControl


@pytest.fixture
def trial(public_case, tmp_path):
    # Exercise numeric and text contracts without assuming any task or target
    # names in the native tool. The existing fixture contains tiny real models.
    bundle = public_case.directory
    parameter = public_case.weight("lm_head.weight")
    for split in ("fit", "verify"):
        rows = read_json(bundle / f"{split}.json")
        for row in rows:
            if row["behavior"] == "gain":
                row.update(behavior="classification", check={"kind": "exact", "answers": ["1"]})
        write_json(bundle / f"{split}.json", rows)
    info = read_json(bundle / "case.json")
    info.update(
        version=1,
        parameters={
            "lm_head.weight": {
                "shape": list(parameter.shape),
                "bytes": parameter.nbytes,
                "dtype": str(parameter.dtype),
            }
        },
        files={
            p.relative_to(bundle).as_posix(): digest(p)
            for p in bundle.rglob("*")
            if p.is_file() and p.name != "case.json"
        },
    )
    write_json(bundle / "case.json", info)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    patch = workspace / "candidate.safetensors"
    save_file({"lm_head.weight": public_case.weight("lm_head.weight", "reference")}, patch)

    def run(ordinal, control=None, **options):
        output = tmp_path / "host" / str(ordinal)
        return run_patch_benchmark(
            bundle,
            workspace,
            {"action": "benchmark", "patch": patch.name, **options},
            output,
            interpreter=sys.executable,
            control=control or ExecutionControl(),
        )

    return run, bundle, workspace, patch


def test_native_patch_benchmark_measures_and_reuses_exact_answers(trial, tmp_path, monkeypatch):
    run, bundle, workspace, patch = trial
    # A worker inherits neither a model-written import nor a local answer cache.
    (workspace / "sitecustomize.py").write_text("raise SystemExit('untrusted import')\n")
    (workspace / "quiblet.py").write_text("raise RuntimeError('untrusted import')\n")
    (workspace / ".quiblet-benchmark").write_text("invalid cache")
    monkeypatch.setenv("PYTHONPATH", str(workspace))
    monkeypatch.setenv("WORKSPACE_DIR", str(workspace))
    first = run(0, limit=3, seed=27)
    assert first["generated_questions"] == 4 and first["questions"] == 3
    assert first["case_sha256"] == digest(bundle / "case.json") and first["patch_sha256"] == digest(patch)
    assert first["request"] == {"action": "benchmark", "patch": patch.name, "limit": 3, "seed": 27}
    assert not first["baseline_reused"]
    assert all(e["answer"] == e["reference_answer"] for e in first["examples"])
    assert read_json(tmp_path / "host/0/result.json") == first
    with pytest.raises(FileExistsError) as duplicate:
        run(0, limit=3, seed=27)
    assert str(tmp_path) not in str(duplicate.value)
    expanded = run(1, size="half", seed=27)
    assert expanded["generated_questions"] == 4 and expanded["questions"] == expanded["limit"] == 6
    assert {e["id"] for e in first["examples"]} <= {e["id"] for e in expanded["examples"]}
    ids = [r["id"] for r in reversed(expanded["examples"])]
    repeat = run(2, ids=ids)
    assert repeat["generated_questions"] == 0 and [e["id"] for e in repeat["examples"]] == ids
    different = run(3, split="verify", behavior="classification", size="half")
    assert different["generated_questions"] > 0 and different["correct"] == 0 and different["questions"] == 3
    assert all(not e["correct"] and e["updated_correct"] for e in different["examples"])
    save_file({"lm_head.weight": ResearchCase(bundle).weight("lm_head.weight")}, patch)
    rewritten = run(4, ids=ids)
    assert rewritten["patch_sha256"] != repeat["patch_sha256"] and rewritten["generated_questions"] == 8
    assert all(e["answer"] == e["updated_answer"] for e in rewritten["examples"])
    save_file({}, patch)
    unchanged = run(5, ids=ids)
    assert unchanged["baseline_reused"] and unchanged["generated_questions"] == 0
    assert unchanged["patch_sha256"] != repeat["patch_sha256"]
    assert all(e["answer"] == e["updated_answer"] for e in unchanged["examples"])
    assert unchanged["comparison"]["newly_wrong"] == 0
    assert read_json(tmp_path / "host/2/result.json") == repeat


def test_blind_case_validation_and_cancellation(trial, tmp_path, monkeypatch):
    run, bundle, _, patch = trial
    info = read_json(bundle / "case.json")
    del info["files"]["development-benchmark.json"]
    (bundle / "development-benchmark.json").unlink()
    write_json(bundle / "case.json", info)
    save_file({}, patch)
    blind = run(0, ids=["fit-gain-0"])
    assert blind["questions"] == blind["correct"] == 1
    assert blind["generated_questions"] == 4 and not blind["baseline_reused"]
    assert "comparison" not in blind
    assert blind["examples"] == [{"answer": "1", "correct": True, "id": "fit-gain-0"}]
    with pytest.raises(ValueError, match="Public benchmark splits"):
        run(1, split="check")
    with pytest.raises(ValueError, match="Use size"):
        run(1, size="half", ids=["fit-gain-0"])
    save_file({"lm_head.weight": torch.ones(1)}, patch)
    with pytest.raises(ValueError, match="shape differs"):
        run(1)
    assert not (tmp_path / "host/1/result.json").exists()
    stop = tmp_path / "STOP"
    stop.touch()
    with pytest.raises(ControlledInterrupt) as stopped:
        run(2, control=ExecutionControl(stop_path=stop))
    assert stopped.value.evidence["reason"] == "host_stop"
    assert read_json(tmp_path / "host/2/result.process.json")["status"] == "host_stop"
    assert not (tmp_path / "host/2/result.json").exists()

    completed = read_json(tmp_path / "host/0/result.process.json")
    assert 0 < completed["peak_rss_bytes_observed"] < completed["rss_limit_bytes"] == 8 << 30
    monkeypatch.setattr("quiblet.public_patch.DEFAULT_RSS_LIMIT", 1)
    with pytest.raises(ValueError, match="resident-memory safeguard"):
        run(3)
    assert read_json(tmp_path / "host/3/result.process.json")["status"] == "memory_exceeded"

    alias = patch.with_name("alias.safetensors")
    os.link(patch, alias)
    with pytest.raises(ValueError, match="hard links") as hard:
        run(4)
    assert str(tmp_path) not in str(hard.value)
    alias.unlink()
    patch.unlink()
    patch.symlink_to(bundle / "fit.json")
    with pytest.raises(ValueError, match="Symlinks") as link:
        run(4)
    assert str(tmp_path) not in str(link.value)


def test_public_benchmark_memory_ceiling_includes_inference_child(tmp_path):
    from quiblet.research_investigator import controlled_process

    child = "import time; data = bytearray(80 * 1024**2); time.sleep(2)"
    wrapper = (
        f"import subprocess, sys; subprocess.run([sys.executable, '-I', '-S', '-c', {child!r}], check=True)"
    )
    command = [sys.executable, "-I", "-S", "-c", wrapper]
    result = controlled_process(
        command, tmp_path / "host.json", control=ExecutionControl(), rss_limit_bytes=64 << 20
    )
    assert result["status"] == "memory_exceeded" and result["returncode"] != 0
    assert result["rss_scope"] == "process_group"
    assert result["peak_rss_bytes_observed"] > result["rss_limit_bytes"]
