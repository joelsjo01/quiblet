"""Public patch checks resume at the next canonical generation batch."""

import json

import pytest
from safetensors.torch import save_file

from quiblet.causal_lab import ResearchCase
from test_causal_evaluation import released_checkpoint, suite_data


@pytest.fixture
def public_case(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    bundle = tmp_path / "case"
    bundle.mkdir()
    for role in ("reference", "updated"):
        target = released_checkpoint(bundle / role, updated=(role == "updated"))
        # The public lab uses the index only for direct tensor inspection.
        (target / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"lm_head.weight": "model.safetensors"}}))
    (bundle / "case.json").write_text(json.dumps({"execution": {"batch_size": 4, "max_new_tokens": 1, "eos_token_ids": [2]}}))
    parts = suite_data()["parts"]
    answers = {}
    for part in ("fit", "verify"):
        rows = parts[part][:6] + parts[part][-6:]
        (bundle / f"{part}.json").write_text(json.dumps(rows))
        answers[part] = {role: {r["id"]: str(int((r["behavior"] == "gain") == (role == "updated"))) for r in rows}
                         for role in ("updated", "reference")}
    (bundle / "development-benchmark.json").write_text(json.dumps({"answers": answers}))
    return ResearchCase(bundle)


def test_patch_cache_expansion_and_immutability(public_case, tmp_path):
    case = public_case
    patch = tmp_path / "fix.safetensors"
    save_file({}, patch)
    baseline = case.baseline(limit=4)
    assert case.model is None
    first = case.benchmark(limit=4, patch=patch)
    assert [r["id"] for r in first["examples"]] == [r["id"] for r in baseline["examples"]]
    assert first["generated_questions"] == 4
    assert first["comparison"]["newly_wrong"] == 0
    fresh = ResearchCase(case.directory)
    second = fresh.benchmark(limit=8, patch=patch)
    assert second["generated_questions"] == 4
    assert {r["id"] for r in first["examples"]} <= {r["id"] for r in second["examples"]}
    # Live edits do not affect the saved-patch answers or get overwritten by measuring it.
    case.load("reference")
    full = case.benchmark(patch=patch)
    assert full["generated_questions"] == 4 and case.role == "reference"
    case.load("updated")
    assert [r["answer"] for r in full["examples"]] == case.predict(case.fit)
    assert full["correct"] == 6
    wanted = [case.fit[-1]["id"], case.fit[0]["id"]]
    chosen = case.benchmark(patch=patch, ids=wanted)
    assert chosen["generated_questions"] == 0
    assert [r["id"] for r in chosen["examples"]] == wanted
    different_settings = case.benchmark(patch=patch, limit=4, max_new_tokens=2)
    assert different_settings["generated_questions"] == 4 and "comparison" not in different_settings
    save_file({"lm_head.weight": case.weight("lm_head.weight", "reference")}, patch)
    changed = case.benchmark(patch=patch)
    assert changed["patch_sha256"] != full["patch_sha256"]
    assert changed["generated_questions"] == 12
    assert changed["comparison"] == {"regressions": 6, "recovered": 6, "gains": 6, "gains_kept": 0, "newly_wrong": 6}


def test_patch_cache_partial_failure_and_public_boundary(public_case, tmp_path, monkeypatch):
    case = public_case
    patch = tmp_path / "fix.safetensors"
    save_file({}, patch)
    with pytest.raises(ValueError, match="Public benchmark"):
        case.benchmark("check", patch=patch)
    with pytest.raises(ValueError, match="unique question IDs"):
        case.baseline(ids=["not-a-public-id"])
    predict = ResearchCase.predict
    counts = []

    def fail_second(self, rows, **options):
        counts.append(len(rows))
        if len(counts) == 2:
            raise RuntimeError("interrupted")
        return predict(self, rows, **options)

    monkeypatch.setattr(ResearchCase, "predict", fail_second)
    with pytest.raises(RuntimeError, match="interrupted"):
        case.benchmark(patch=patch)
    resumed = case.benchmark(patch=patch)
    assert resumed["generated_questions"] == 8
    assert counts == [4, 4, 4, 4]
    (case.directory / "development-benchmark.json").unlink()
    with pytest.raises(ValueError, match="not prepared"):
        case.baseline()
    assert "comparison" not in case.benchmark(patch=patch)
