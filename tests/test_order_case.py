"""Both regressions must be real and both repairs must pass independently."""
from pathlib import Path

import pytest

from quiblet.cases import digest, read_json
from quiblet.learning.assessment import endpoint_checks, score_outcomes
from tools import order_case as study


def _scores(missing=None, unfixed=None, broken=None):
    rows = []
    for task, count in study.questions.SIZES.items():
        for i in range(count):
            key = f"{task}-{i}"
            updated = task not in ("literal", "year") or task == missing or i < count // 4
            rows.append(dict(id=key, family=key, behavior=task, reference=task != "normalize",
                             updated=updated and task != broken, proposed=updated if task == unfixed else True))
    return score_outcomes(rows, study.CONTRACT, max_stable_damage=study.record_case.STABLE_LIMIT)


@pytest.mark.parametrize("task", ["literal", "year"])
def test_one_gain_requires_two_separate_losses_and_recoveries(task):
    good = _scores()
    assert good["success"] and good["reward"] == 1
    absent = _scores(missing=task)
    assert endpoint_checks(absent["checks"])[task + "/regression"] == "fail"
    assert absent["reward"] is None
    partial = _scores(unfixed=task)
    assert partial["checks"][task + "/recovery"] == "fail"
    assert not partial["success"] and 0 < partial["reward"] < .5


@pytest.mark.parametrize("task", ["iso", "lookup"])
def test_guards_gate_before_control_selection(task):
    score = _scores(broken=task)
    assert endpoint_checks(score["checks"])[task + "/baseline_guard"] == "fail"
    assert score["reward"] is None


def test_registration_freezes_model_tokens_questions_and_offline_plans(monkeypatch, tmp_path):
    out = tmp_path / "registered"

    def stage(root, rows):
        models = root / "models"
        models.mkdir(parents=True)
        (models / "sample").write_bytes(b"fixture")
        return {r["id"]: [i + 1] for i, r in enumerate(rows)}

    panels = {k: [dict(id=k, task="year", expected=1940, prompt=k)] for k in ("public", "independent")}
    monkeypatch.setattr(study.order_models, "stage", stage)
    monkeypatch.setattr(study.questions, "panels", lambda: panels)
    monkeypatch.setattr(study.investigator, "verify_model", lambda *a: None)
    monkeypatch.setattr(study.catalog_study, "_run", lambda *a: pytest.fail("Inference before validation"))
    study.register(out)
    reg = read_json(out / "registration.json")
    study.catalog_study._validate(reg)
    assert reg["labels"]["split"] == "train" and reg["labels"]["lineage"] == "qwen3-06b"
    for i, name in enumerate(panels):
        profile = read_json(out / f"catalog-{name}" / "profile.json")
        assert profile.get("discovery") == (True if name == "public" else None)
        assert profile.get("learning_split") == ("train" if name == "independent" else None)
        assert profile["packs"]["orders"]["require_stop"]
        assert Path(profile["models"]["original"]) == out / "models/original"
        assert reg["prompts"][name] == study.fingerprint({name: [i + 1]})
    with pytest.raises(FileExistsError):
        study.register(out)
    assert reg["inputs"] == study._inputs(out)
    for name in ("models/sample", "catalog-independent/pack/inputs.jsonl", "catalog-public/pack/grading.py"):
        path = out / name
        saved = path.read_bytes()
        path.write_bytes(b"changed")
        with pytest.raises(ValueError, match="inputs changed"):
            study.catalog_study.execute(out, digest(out / "registration.json"), sources=study._sources,
                                        inputs=study._inputs, qualify=study.qualify)
        assert not (out / "started.json").exists()
        path.write_bytes(saved)
