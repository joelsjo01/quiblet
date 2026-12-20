"""One-shot registration, endpoint regrading and isolation of development controls."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from quiblet import screen_case
from quiblet.cases import digest, read_json, write_json
from quiblet.supervision import fingerprint
from quiblet_fixtures.checkpoints import released_checkpoint, suite_data
from quiblet_fixtures.screens import synthetic_screen
from tools import (
    catalog_endpoints,
    catalog_inputs,
    catalog_study as runner,
    grade_boxes,
    grade_records,
    grammar_case,
    order_case,
)


def _register(tmp_path, monkeypatch, template=order_case.STUDY):
    """Use production registration with two distinct, model-free token streams."""

    def stage(root, rows):
        models = root / "models"
        models.mkdir(parents=True)
        (models / "sample").write_bytes(b"fixture")
        return {r["id"]: [i + 1] for i, r in enumerate(rows)}

    panels = {k: [dict(id=k, task="year", expected=1940, prompt=k)] for k in runner.PANELS}
    monkeypatch.setattr(catalog_inputs.investigator, "verify_model", lambda *a: None)
    monkeypatch.setattr(runner, "measure", lambda root, name: root / name)
    study = replace(template, panels=lambda: panels, stage_models=stage)
    root = tmp_path / "study"
    pin = study.register(root)
    assert pin == digest(root / "registration.json")
    return study, root, pin


@pytest.mark.parametrize(
    "template,split,lineage",
    [(order_case.STUDY, "train", "qwen3-06b"), (grammar_case.STUDY, "development", "gemma3-270m")],
)
def test_registration_freezes_tokens_catalogs_and_model(template, split, lineage, tmp_path, monkeypatch):
    study, root, pin = _register(tmp_path, monkeypatch, template)
    reg = read_json(root / "registration.json")
    runner._validate(root, reg, split)
    assert reg["labels"]["lineage"] == lineage and ("demonstrations" in reg) == (split == "train")
    assert reg["inputs"] == study.inputs(root)
    for i, name in enumerate(runner.PANELS):
        profile = read_json(root / f"catalog-{name}/profile.json")
        assert profile.get("discovery") == (True if name == "public" else None)
        assert profile.get("learning_split") == (split if name == "independent" else None)
        assert profile["packs"][study.pack]["require_stop"]
        assert Path(profile["models"]["original"]) == root / "models/original"
        assert reg["prompts"][name] == fingerprint({name: [i + 1]})
    with pytest.raises(FileExistsError):
        study.register(root)
    with pytest.raises(ValueError, match="changed"):
        study.execute(root, "wrong")
    for name in ("models/sample", "catalog-independent/pack/inputs.jsonl", "catalog-public/pack/grading.py"):
        path = root / name
        saved = path.read_bytes()
        path.write_bytes(b"changed")
        with pytest.raises(ValueError, match="inputs changed"):
            study.execute(root, pin)
        path.write_bytes(saved)
    assert not (root / "started.json").exists()


@pytest.mark.parametrize("change", ["split", "damage", "roles", "fractions", "script", "prompts"])
def test_invalid_training_registration_never_starts(change, tmp_path, monkeypatch):
    study, root, _ = _register(tmp_path, monkeypatch)
    path = root / "registration.json"
    record = read_json(path)
    if change == "split":
        record["labels"]["split"] = "development"
    elif change == "damage":
        record["max_stable_damage"] = True
    elif change == "roles":
        record["contract"]["behaviors"].pop("normalize")
    elif change == "fractions":
        record["reference_fractions"].append(0.25)
    elif change == "script":
        record["demonstrations"]["0.25"]["jobs"][0]["kind"] = "sft"
    else:
        del record["prompts"]["independent"]
    write_json(path, record)
    with pytest.raises(ValueError):
        study.execute(root, digest(path))
    assert not (root / "started.json").exists()


@pytest.mark.parametrize(
    "change", ["train", "teaching", "fractions", "prompts", "source", "public", "independent"]
)
def test_invalid_development_registration_never_starts(change, tmp_path, monkeypatch):
    study, root, _ = _register(tmp_path, monkeypatch, grammar_case.STUDY)
    receipt = root / "registration.json"
    registration = read_json(receipt)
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
    else:
        path = root / f"catalog-{change}/profile.json"
        write_json(path, dict(read_json(path), learning_split="train"))
        registration["inputs"] = study.inputs(root)
    write_json(receipt, registration)
    with pytest.raises(ValueError):
        study.execute(root, digest(receipt))
    assert not (root / "started.json").exists()


@pytest.mark.parametrize(
    "template,stop,status",
    [(order_case.STUDY, "public", "inconclusive"), (grammar_case.STUDY, "independent", "fail")],
)
def test_failed_qualification_stops_measurement_and_blocks_repeats(
    template, stop, status, tmp_path, monkeypatch
):
    measured = []

    def qualify(session, prompt_hash):
        measured.append(session.name)
        assert prompt_hash == fingerprint({session.name: [len(measured)]})
        return {"status": status if session.name == stop else "pass"}

    study, root, pin = _register(tmp_path, monkeypatch, replace(template, qualify=qualify))
    result = study.execute(root, pin)
    assert measured == (["public"] if stop == "public" else ["public", "independent"])
    assert result[stop] == read_json(root / "result.json")[stop] == status
    assert not (root / "registry.json").exists() and not (root / "controls").exists()
    with pytest.raises(FileExistsError):
        study.execute(root, pin)


def test_changed_sources_block_result_publication(tmp_path, monkeypatch):
    def qualify(*args):
        monkeypatch.setattr(catalog_inputs, "runtime_sources", lambda: {"runner.py": "changed"})
        return {"status": "fail"}

    study, root, pin = _register(tmp_path, monkeypatch, replace(order_case.STUDY, qualify=qualify))
    with pytest.raises(ValueError, match="changed"):
        study.execute(root, pin)
    assert (root / "started.json").exists() and not (root / "result.json").exists()


@pytest.mark.parametrize(
    "grader,expected,answer",
    [(grade_boxes, 42, r"\boxed{42}"), (grade_records, {"path": "a.b"}, '{"path":"a.b"}')],
)
def test_truncated_answers_lose_credit_and_saved_grades_are_rechecked(
    grader, expected, answer, tmp_path, monkeypatch
):
    row = dict(id="item", tokens=[3, 5], split="development", task="task")
    manifest = {"profile": {"packs": {"test": {"path": str(tmp_path)}}}}
    monkeypatch.setattr(
        catalog_endpoints.screen_selection, "_frozen_inputs", lambda session: (manifest, [row])
    )
    question = dict(id="item", task="task", expected=expected)
    (tmp_path / "inputs.jsonl").write_text(json.dumps(question) + "\n")
    grade = dict(id="item", task="task", valid=True, correct=False)
    if grader is grade_boxes:
        grade["single_box"] = False
    record = dict(answer=answer, finish="length", grade=grade)
    for role in ("original", "updated"):
        write_json(catalog_endpoints.io.answerfile(tmp_path, role, row), record)

    def regrade(pin):
        return list(catalog_endpoints.records(tmp_path, pin, grader.grade))

    with pytest.raises(ValueError, match="token inputs"):
        regrade("wrong")
    pin = fingerprint({"item": row["tokens"]})
    assert regrade(pin) == [(question, record, record)]
    for changed in (True, 0):
        record["grade"]["correct"] = changed
        write_json(catalog_endpoints.io.answerfile(tmp_path, "updated", row), record)
        with pytest.raises(ValueError, match="grade changed"):
            regrade(pin)


def test_demonstration_uses_frozen_public_choice_even_when_it_fails(tmp_path, monkeypatch):
    study, tmp_path, _ = _register(tmp_path, monkeypatch)
    registration = read_json(tmp_path / "registration.json")
    registration["labels"]["id"] = "fresh-case"
    registration["reference_fractions"] = [0.4, 0.6]
    registration["demonstrations"] = {
        str(f): runner.blend_demo.teaching_plan("fresh-case", f) for f in (0.4, 0.6)
    }
    registration["max_stable_damage"] = 0.01
    registration["contract"] = {**study.rules, "alpha": 0.02}
    write_json(tmp_path / "registration.json", registration)
    monkeypatch.setattr(runner, "measure", lambda output, name: output / name / "screen")

    def qualify(session, prompt_hash):
        assert prompt_hash == registration["prompts"][session.parent.name]
        return {"status": "pass"}

    def prepare(directory, panel, **options):
        assert directory == tmp_path / "public/cases/update"
        assert options == {
            "screen": tmp_path / "independent/screen",
            "contract": registration["contract"],
            "split": "train",
            "max_stable_damage": 0.01,
        }
        return {"split": "train"}

    monkeypatch.setattr(runner.cases, "prepare_panel", prepare)
    monkeypatch.setattr(runner.cases, "get_case", lambda record, key: record["cases"][0])
    path = tmp_path / "controls/selection.json"
    write_json(
        path, {"choices": {"blend": 1}, "public": [{"reference_fraction": 0.4}, {"reference_fraction": 0.6}]}
    )
    score = {"reference_fraction": 0.6, "status": "graded", "success": False, "objective": {}, "checks": {}}

    def compare(entry, directory, fractions):
        assert entry == registration["labels"]
        assert fractions == registration["reference_fractions"]
        return {"selection_sha256": digest(path), "results": {"blend": score}}

    monkeypatch.setattr(runner.comparison, "compare_controls", compare)
    monkeypatch.setattr(runner.plan, "resolve", read_json)
    demo = {"grade": {**score, "replayed": True}}
    monkeypatch.setattr(runner.study, "run", lambda plan, output: {"blend": demo})
    monkeypatch.setattr(runner.batches, "supervised", lambda *a: ([], ["rejected"]))
    result = runner.execute(
        tmp_path,
        digest(tmp_path / "registration.json"),
        sources=study.sources,
        inputs=study.inputs,
        qualify=qualify,
    )
    assert result["demonstration"]["examples"] == 0
    (job,) = read_json(tmp_path / "teach.json")["jobs"]
    assert job["teacher"]["provider"] == "scripted" and job["kind"] == "teach" and job["case"] == "fresh-case"
    program = job["teacher"]["actions"][2]["content"]
    compile(program, "blend.py", "exec")
    assert "torch.lerp(updated, reference, 0.6)" in program


@pytest.mark.parametrize("change", ["none", "reward", "input"])
def test_development_registry_and_control_isolation(tmp_path, monkeypatch, change):
    rules = suite_data()["contract"]
    rules["behaviors"]["stable"] = dict(rules["behaviors"]["regression"], role="guard", min_recovery=0.0)
    template = replace(grammar_case.STUDY, rules=rules, qualify=lambda *a: {"status": "pass"})
    study, tmp_path, pin = _register(tmp_path, monkeypatch, template)
    before = released_checkpoint(tmp_path / "old", updated=False)
    after = released_checkpoint(tmp_path / "new", updated=True)
    write_json(
        before / "quiblet-download.json", {"files": {p.name: {"sha256": digest(p)} for p in before.iterdir()}}
    )
    for name in runner.PANELS:
        folder = tmp_path / name
        synthetic_screen(
            folder, {"original": str(before), "updated": str(after)}, independent=name == "independent"
        )
        if name == "independent":
            profile = dict(read_json(folder / "profile.json"), learning_split="development")
            write_json(folder / "profile.json", profile)
            write_json(folder / "manifest.json", dict(read_json(folder / "manifest.json"), profile=profile))
    screen_case.prepare(tmp_path / "public", tmp_path / "cases")

    def compare(entry, output, fractions):
        assert entry["split"] == "development" and fractions == [0.25, 0.5, 0.75]
        assert runner.cases.require_screen_qualification(entry)
        path = output / "selection.json"
        write_json(path, {"chosen": 0.5})
        if change == "input":
            (tmp_path / "catalog-independent/pack/grading.py").write_text("different")
        results = {
            k: dict(
                reference_fraction=f,
                status="graded",
                success=k == "blend",
                objective={},
                reward=1 if change == "reward" and k == "blend" else None,
            )
            for k, f in {"unchanged": 0.0, "rollback": 1.0, "blend": 0.5}.items()
        }
        return dict(case_id=entry["id"], split=entry["split"], selection_sha256=digest(path), results=results)

    monkeypatch.setattr(runner.comparison, "compare_controls", compare)
    if change != "none":
        with pytest.raises(ValueError, match=r"reward|inputs changed"):
            study.execute(tmp_path, pin)
        assert not (tmp_path / "result.json").exists()
        assert not (tmp_path / "registry.json").exists()
        return
    result = study.execute(tmp_path, pin)
    assert result["controls"]["blend"]["success"]
    assert all("reward" not in row for row in result["controls"].values())
    registry = read_json(tmp_path / "registry.json")
    entry = runner.cases.get_case(registry, study.labels["id"], split="development")
    assert Path(entry["panel"]) == tmp_path / "panel.json"
    with pytest.raises(ValueError, match="not registered"):
        runner.cases.get_case(registry, study.labels["id"], split="train")
    assert not (tmp_path / "teach.json").exists()
