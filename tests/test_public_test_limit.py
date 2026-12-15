"""Incremental public strategy tests use canonical batches and leave hidden tests untouched."""

import pytest
from safetensors.torch import save_file

from quiblet import causal_case, causal_evaluation, research_investigator, team_investigator
from test_causal_evaluation import prepared  # noqa: F401


def test_formal_limit_expands_without_regenerating_trusted_answers(prepared, tmp_path, monkeypatch):
    case_dir = prepared / "update"
    lab = causal_case.causal_lab.ResearchCase(case_dir / "bundle")
    patch = tmp_path / "edit.safetensors"
    save_file({"lm_head.weight": lab.weight("lm_head.weight", "reference")}, patch)
    tools = team_investigator.team_tools()
    action = research_investigator.validate_native_action("test", {"strategy": "repair.py", "limit": 3}, tools=tools)
    assert action["limit"] == 3
    with pytest.raises(ValueError):
        research_investigator.validate_native_action("test", {"strategy": "repair.py", "limit": 0}, tools=tools)

    generated = []
    actual_predict = causal_evaluation._predict

    def predict(case, rows):
        generated.extend(r["id"] for r in rows)
        return actual_predict(case, rows)

    monkeypatch.setattr(causal_evaluation, "_predict", predict)
    private = case_dir / "private.json"
    short = causal_case.evaluate_patch(private, patch, limit=3)
    assert research_investigator.public_development(short)["public_limit_per_split"] == 3
    for part in ("fit", "verify"):
        assert short["scores"][part]["status"] == "public_subset"
        assert short["scores"][part]["totals"]["n"] == 3
        assert short["inference"][part]["reference"]["cache_hit"]
        assert short["inference"][part]["updated"]["cache_hit"]
    # The generation batch has four rows, while only the three requested answers are fed back.
    assert len(generated) == 8
    full = causal_case.evaluate_patch(private, patch)
    assert len(generated) == len(set(generated)) == len(lab.fit) + len(lab.verify)
    assert set(generated) == {r["id"] for r in lab.fit + lab.verify}
    for part in ("fit", "verify"):
        assert full["inference"][part]["proposed"]["cached_questions"] == 4
        for key, ok in short["scores"][part]["grades"]["proposed"].items():
            assert full["scores"][part]["grades"]["proposed"][key] == ok
    cached = causal_case.evaluate_patch(private, patch, limit=5)
    assert all(work["proposed"]["cache_hit"] for work in cached["inference"].values())
    assert len(generated) == len(lab.fit) + len(lab.verify)
