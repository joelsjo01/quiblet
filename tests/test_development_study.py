"""Check split isolation and control gating without running model inference."""
from pathlib import Path

import pytest

from quiblet import screen_case
from quiblet.cases import digest, read_json, write_json
from quiblet.supervision import fingerprint
from test_causal_evaluation import released_checkpoint, suite_data
from test_learning_screen import synthetic_screen
from tools import development_study as study


def _inputs(root):
    return {str(p.relative_to(root)): digest(p) for p in root.glob("catalog-*/**/*") if p.is_file()}


@pytest.fixture
def registration(tmp_path, monkeypatch):
    for name in study.catalog_study.PANELS:
        catalog = tmp_path / f"catalog-{name}"
        role = {"discovery": True} if name == "public" else {"learning_split": "development"}
        write_json(catalog / "profile.json", {**role, "packs": {"test": {"path": "test"}}})
        write_json(catalog / "test/inputs.jsonl", {"id": name})
        (catalog / "test/grading.py").write_text("")
    monkeypatch.setattr(study.catalog_study, "measure", lambda root, name: root / name)
    rules = suite_data()["contract"]
    rules["behaviors"]["stable"] = dict(rules["behaviors"]["regression"], role="guard", min_recovery=0.)
    return dict(labels=dict(id="dev", split="development", kind="constructed", lineage="tiny",
                            family="llama", mechanism="head"),
                prompts={k: fingerprint(k) for k in study.catalog_study.PANELS},
                inputs=_inputs(tmp_path), sources={"runner": digest(study.__file__)},
                contract=rules, max_stable_damage=.05, reference_fractions=[.25, .5, .75])


def _run(root, registration, qualify=lambda session, prompt: {"status": "pass"}, expected=None):
    path = root / "registration.json"
    write_json(path, registration)
    return study.execute(root, expected or digest(path), qualify=qualify, inputs=_inputs,
                         sources=lambda: {"runner": digest(study.__file__)})


@pytest.mark.parametrize("change", ["train", "teaching", "fractions", "prompts", "source", "data", "receipt",
                                    "public", "independent"])
def test_invalid_registration_never_starts(tmp_path, registration, change):
    if change == "train":
        registration["labels"]["split"] = "train"
    elif change == "teaching":
        registration["demonstrations"] = {}
    elif change == "fractions":
        registration["reference_fractions"].pop()
    elif change == "prompts":
        registration["prompts"]["public"] = registration["prompts"]["independent"]
    elif change == "source":
        registration["sources"]["runner"] = "0" * 64
    elif change == "data":
        (tmp_path / "catalog-public/test/inputs.jsonl").write_text("different")
    elif change in ("public", "independent"):
        path = tmp_path / f"catalog-{change}/profile.json"
        write_json(path, dict(read_json(path), learning_split="train"))
        registration["inputs"] = _inputs(tmp_path)
    with pytest.raises(ValueError):
        _run(tmp_path, registration, expected="wrong" if change == "receipt" else None)
    assert not (tmp_path / "started.json").exists()


@pytest.mark.parametrize("panel,status", [("public", "inconclusive"), ("independent", "fail")])
def test_both_panels_must_qualify(tmp_path, registration, panel, status):
    def qualify(session, prompt):
        assert prompt == fingerprint(session.name)
        return {"status": status if session.name == panel else "pass"}

    result = _run(tmp_path, registration, qualify)
    assert result[panel] == status
    assert ("independent" in result) == (panel == "independent")
    assert not (tmp_path / "registry.json").exists()
    assert not (tmp_path / "controls").exists()


@pytest.mark.parametrize("change", ["none", "reward", "input"])
def test_development_registry_and_control_isolation(tmp_path, registration, monkeypatch, change):
    before = released_checkpoint(tmp_path / "old", updated=False)
    after = released_checkpoint(tmp_path / "new", updated=True)
    write_json(before / "quiblet-download.json", {"files": {p.name: {"sha256": digest(p)} for p in before.iterdir()}})
    for name in study.catalog_study.PANELS:
        folder = tmp_path / name
        synthetic_screen(folder, {"original": str(before), "updated": str(after)}, independent=name == "independent")
        if name == "independent":
            profile = dict(read_json(folder / "profile.json"), learning_split="development")
            write_json(folder / "profile.json", profile)
            write_json(folder / "manifest.json", dict(read_json(folder / "manifest.json"), profile=profile))
    screen_case.prepare(tmp_path / "public", tmp_path / "cases")

    def compare(entry, output, fractions):
        assert entry["split"] == "development" and fractions == [.25, .5, .75]
        assert study.cases.require_screen_qualification(entry)
        path = output / "selection.json"
        write_json(path, {"chosen": .5})
        if change == "input":
            (tmp_path / "catalog-independent/test/grading.py").write_text("different")
        results = {k: dict(reference_fraction=f, status="graded", success=k == "blend", objective={},
                           reward=1 if change == "reward" and k == "blend" else None)
                   for k, f in {"unchanged": 0., "rollback": 1., "blend": .5}.items()}
        return dict(case_id=entry["id"], split=entry["split"], selection_sha256=digest(path), results=results)

    monkeypatch.setattr(study.comparison, "compare_controls", compare)
    if change != "none":
        with pytest.raises(ValueError, match="reward|inputs changed"):
            _run(tmp_path, registration)
        assert not (tmp_path / "result.json").exists()
        assert not (tmp_path / "registry.json").exists()
        return
    result = _run(tmp_path, registration)
    assert result["controls"]["blend"]["success"]
    assert all("reward" not in row for row in result["controls"].values())
    registry = read_json(tmp_path / "registry.json")
    entry = study.cases.get_case(registry, "dev", split="development")
    assert Path(entry["panel"]) == tmp_path / "panel.json"
    with pytest.raises(ValueError, match="not registered"):
        study.cases.get_case(registry, "dev", split="train")
    assert not (tmp_path / "teach.json").exists()
