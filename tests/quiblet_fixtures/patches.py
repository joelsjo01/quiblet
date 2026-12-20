"""Shared patch benchmark test data and builders."""

import json

from quiblet.causal_lab import ResearchCase
from quiblet_fixtures.checkpoints import released_checkpoint, suite_data


def build_public_case(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    bundle = tmp_path / "case"
    bundle.mkdir()
    for role in ("reference", "updated"):
        target = released_checkpoint(bundle / role, updated=(role == "updated"))
        # The public lab uses the index only for direct tensor inspection.
        (target / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"lm_head.weight": "model.safetensors"}})
        )
    (bundle / "case.json").write_text(
        json.dumps({"execution": {"batch_size": 4, "max_new_tokens": 1, "eos_token_ids": [2]}})
    )
    parts = suite_data()["parts"]
    answers = {}
    for part in ("fit", "verify"):
        rows = parts[part][:6] + parts[part][-6:]
        (bundle / f"{part}.json").write_text(json.dumps(rows))
        answers[part] = {
            role: {r["id"]: str(int((r["behavior"] == "gain") == (role == "updated"))) for r in rows}
            for role in ("updated", "reference")
        }
    (bundle / "development-benchmark.json").write_text(json.dumps({"answers": answers}))
    return ResearchCase(bundle)
