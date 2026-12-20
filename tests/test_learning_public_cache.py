"""A repeated public patch must not reveal or subsidize an earlier learning arm."""

import os
import shutil
import sys
from pathlib import Path

import pytest
from safetensors.torch import save_file

from quiblet import causal_lab, public_patch, screen_selection
from quiblet.cases import digest, read_json
from quiblet.supervision import ExecutionControl


def _session(path, case):
    shutil.copytree(case / "bundle", path / "case")
    workspace = path / "workspace"
    workspace.mkdir()
    patch = workspace / "patch.safetensors"
    head = causal_lab.ResearchCase(path / "case").weight("lm_head.weight", "reference")
    save_file({"lm_head.weight": head}, patch)
    return patch


def test_learning_tests_reuse_frozen_baselines_but_no_other_candidate_work(prepared, tmp_path):
    case = prepared / "update"
    private = case / "private.json"
    left, right = tmp_path / "left", tmp_path / "right"
    a, b = _session(left, case), _session(right, case)

    def measure(name, patch, session):
        report = public_patch.evaluate_public_test(
            private,
            patch,
            tmp_path / f"{name}.json",
            episode_bundle=session / "case" if session else None,
            limit=1,
        )
        assert report["private_sha256"] == digest(private)
        assert all(r[k]["cache_hit"] for r in report["inference"].values() for k in ("reference", "updated"))
        return [r["proposed"]["cache_hit"] for r in report["inference"].values()]

    assert measure("control", a, None) == [False, False]
    assert measure("first", a, left) == [False, False]
    assert measure("again", a, left) == [True, True]
    assert measure("second", b, right) == [False, False]
    assert measure("control-again", b, None) == [True, True]
    for session in (left, right):
        assert (session / ".inspect-predictions").is_dir()
        assert list(session.rglob(".inspect-predictions")) == [session / ".inspect-predictions"]
    with pytest.raises(ValueError, match="episode"):
        public_patch.evaluate_public_test(private, b, tmp_path / "bad.json", episode_bundle=case / "bundle")


def test_screen_test_and_benchmark_share_only_the_episode_cache(catalog, tmp_path, monkeypatch):
    case = Path(catalog[0]["directory"])
    private = case / "private.json"
    tasks = {r["id"]: r["task"] for r in catalog[-1] if r["split"] == "development"}
    paths = []

    def fake_screen(directory, patch, ids, cache):
        paths.append(cache)
        cache.mkdir(exist_ok=True)
        result = {}
        for key in ids:
            receipt = cache / f"{digest(patch)}-{key}"
            result[key] = {
                "id": key,
                "grade": {"id": key, "task": tasks[key], "correct": True},
                "answer": "1",
                "generated_questions": int(not receipt.exists()),
            }
            receipt.touch()
        return result

    def inline(command, output, **kwargs):
        public_patch._worker(*command[command.index(str(public_patch.ROOT)) + 1 :])
        return {"status": "ok"}

    monkeypatch.setenv("WORKSPACE_DIR", os.environ.get("WORKSPACE_DIR", ""))
    monkeypatch.setattr(screen_selection, "measure_selection", fake_screen)
    monkeypatch.setattr(public_patch, "controlled_process", inline)
    for arm in ("a", "b"):
        session = tmp_path / arm
        patch = _session(session, case)
        key = read_json(session / "case/fit.json")[0]["id"]
        report = public_patch.run_patch_benchmark(
            session / "case",
            patch.parent,
            {"patch": patch.name, "ids": [key]},
            session / "benchmarks/0",
            interpreter=sys.executable,
            control=ExecutionControl(),
            private_manifest=private,
            episode_cache=True,
        )
        assert report["generated_questions"] == 1
        checked = public_patch.evaluate_public_test(
            private, patch, session / "test.json", episode_bundle=session / "case", limit=1
        )
        assert checked["inference"]["fit"]["generated_questions"] == 0
        assert checked["inference"]["verify"]["generated_questions"] == 1
        assert paths[-3:] == [session / ".screen-measurements"] * 3
    assert not (case / ".screen-measurements").exists()
