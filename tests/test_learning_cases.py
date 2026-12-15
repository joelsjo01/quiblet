"""Case and question independence checks for training-only rewards."""

import copy

import pytest

from learning_fixture import training_plan
from quiblet.cases import digest, read_json, write_json
from quiblet.learning.cases import get_case, prepare_panel, validate_plan


def _blind_case(path, split, *, distinct_weights, reuse_tokens):
    """Tiny staged checkpoints without target generation or benchmark execution."""
    from safetensors.torch import load_file, save_file
    from quiblet import causal_case
    from test_causal_evaluation import released_checkpoint, suite_data

    path.mkdir()
    before = released_checkpoint(path / "ref", updated=False)
    after = released_checkpoint(path / "upd", updated=True)
    for model in (before, after):
        if distinct_weights:
            tensors = load_file(model / "model.safetensors")
            tensors["lm_head.weight"][0, -1] = .125
            save_file(tensors, model / "model.safetensors")
        # Metadata alone cannot give this model a new split identity.
        if split == "development":
            config = model / "generation_config.json"
            config.write_text(config.read_text() + "\n")
        write_json(model / "quiblet-download.json", {"files": {
            f.name: {"sha256": digest(f)} for f in model.iterdir() if f.name != "quiblet-download.json"}})

    def rows(name, index):
        # Train and development each become one unknown token to the fixture tokenizer.
        bits = " ".join(f"{index:04b}")
        return [{"id": split + name + role, "family": split + name + role, "behavior": role,
                 "prompt": f"{split} {bits} {role}", "check": {"kind": "number", "answer": "1"}}
                for role in ("gain", "regression")]

    suite = suite_data()
    offset = 0 if split == "train" else 5
    for index, name in enumerate(suite["parts"]):
        suite["parts"][name] = rows(name, 4 if reuse_tokens and name == "fit" else offset + index)
    write_json(path / "suite.json", suite)
    causal_case.prepare(before, after, path / "suite.json", path / "cases",
                        case_group=split, max_new_tokens=1, blind_start=True)
    fields = prepare_panel(path / "cases/update", path / "panel.json", split=split,
                           rows=rows("panel", offset + 4), max_stable_damage=0.)
    return {**fields, "id": split, "kind": "constructed", "family": "tiny", "lineage": split, "mechanism": split}


def test_split_identity_uses_weight_shards_and_rendered_inputs(tmp_path):
    train = _blind_case(tmp_path / "train", "train", distinct_weights=False, reuse_tokens=False)

    def register(name, distinct, reuse):
        dev = _blind_case(tmp_path / name, "development", distinct_weights=distinct, reuse_tokens=reuse)
        validate_plan({"version": 1, "cases": [train, dev]})

    with pytest.raises(ValueError, match="Repeated checkpoint"):
        register("reformatted", False, False)
    with pytest.raises(ValueError, match="independent panel"):
        register("overlap", True, True)
    register("independent", True, False)


def test_locked_case_and_panel(tmp_path):
    plan = training_plan(tmp_path)
    entry = get_case(plan, "fixture")
    assert entry == plan["cases"][0]
    with pytest.raises(ValueError, match="Repeated"):
        validate_plan({"version": 1, "cases": [entry, {**entry, "id": "copy"}]})
    with pytest.raises(ValueError, match="not registered"):
        get_case(plan, "fixture", split="development")
    final = {"id": "reserved", "split": "final", "family": "llama", "kind": "natural",
             "lineage": entry["lineage"], "mechanism": "other"}
    plan["cases"].append(final)
    with pytest.raises(ValueError, match="lineage"):
        validate_plan(plan)
    final.update(lineage="other", mechanism=entry["mechanism"])
    with pytest.raises(ValueError, match="mechanism"):
        validate_plan(plan)
    final["mechanism"] = "held"
    assert validate_plan(plan) == plan
    with pytest.raises(ValueError, match="inaccessible"):
        get_case(plan, "reserved", split="final")
    spoof = copy.deepcopy(plan)
    spoof["cases"][0]["split"] = "development"
    with pytest.raises(ValueError, match="another split"):
        get_case(spoof, "fixture", split="development")

    directory = tmp_path / "cases/update"
    for split in ("bundle/fit", "bundle/verify", "qualification", "check"):
        rows = read_json(directory / (split + ".json"))
        with pytest.raises(ValueError, match="overlap|duplicate"):
            prepare_panel(directory, tmp_path / "bad.json", split="train", rows=rows, max_stable_damage=0.)
    panel = read_json(entry["panel"])
    first = read_json(directory / "check.json")[0]["prompt"]
    panel["rows"][0]["prompt"] = first.replace("check", "unknown")
    with pytest.raises(ValueError, match="token"):
        prepare_panel(directory, tmp_path / "duplicate.json", split="train", rows=panel["rows"], max_stable_damage=0.)
    panel["rows"][0]["prompt"] = first.replace("check", "   ChECK   ")
    write_json(entry["panel"], panel)
    with pytest.raises(ValueError, match="changed"):
        get_case(plan, "fixture")
    plan["cases"][0]["panel_sha256"] = digest(entry["panel"])
    with pytest.raises(ValueError, match="overlap"):
        get_case(plan, "fixture")


def test_catalog_isolated_screen_and_endpoint_tampering(tmp_path, monkeypatch):
    """Use frozen fake records to exercise screen joins without loading a model or private benchmark."""
    import hashlib
    import json
    from quiblet import checkpoint_screen as screen, screen_selection
    from quiblet.learning.assessment import _catalog
    from quiblet.learning.cases import _screen_panel, _validate_panel
    from test_causal_evaluation import suite_data

    original, independent = tmp_path / "source", tmp_path / "independent"

    def prepare(directory, purpose):
        profile = {"primary": ["gain"], "packs": {"x": {"max_tokens": 1}}, "template_date": "2026"}
        if purpose:
            profile["learning_split"] = "train"
        rows = [{"task": task, "pack": "x", "split": "development", "id": f"{purpose}-{i}",
                 "family": f"{purpose}-{i}", "tokens": [10 * purpose + i]} for i, task in enumerate(["gain", "regression"])]
        write_json(directory / "rendered-inputs.json", rows)
        write_json(directory / "status.json", {"status": "finished"})
        write_json(directory / "profile.json", profile)
        write_json(directory / "manifest.json", {"profile": profile, "runner_sha256": digest(screen.__file__),
            "models": {}, "stop_ids": [], "versions": {}, "dtype": "fp16", "sources": {"x": {"grading.py": "g"}},
            "task_counts": {"gain": 1, "regression": 1}, "rendered_inputs_sha256": hashlib.sha256(
                json.dumps(read_json(directory / "rendered-inputs.json")).encode()).hexdigest()})
        return rows

    prepare(original, 0)
    rows = prepare(independent, 1)
    for row in rows:
        for role in ("original", "updated"):
            grade = {"id": row["id"], "task": row["task"], "correct": (role == "original") == (row["task"] == "regression")}
            write_json(screen.answerfile(independent, role, row), {**row, "role": role, "grade": grade, "prompt_tokens": 1})
    private = {"screen": {"directory": str(original), "manifest_sha256": digest(original / "manifest.json")}}
    panel = {"split": "train", "screen": str(independent), "max_stable_damage": 0., "contract": suite_data()["contract"]}
    panel["screen_identity"] = _screen_panel(private, panel)
    _validate_panel(private, panel)
    for overlay in ({"screen": str(original)}, {"split": "development"}):
        with pytest.raises(ValueError, match="separate"):
            _validate_panel(private, {**panel, **overlay})

    def measure(directory, patch, ids, cache):
        assert directory == independent
        assert set(ids) == {row["id"] for row in rows}
        return {r["id"]: {"grade": {"task": r["task"], "id": r["id"], "correct": True},
                          "generated_questions": 1} for r in rows}

    monkeypatch.setattr(screen_selection, "measure_selection", measure)
    outcomes, evidence = _catalog(panel, tmp_path / "fixture")
    assert evidence["generated_questions"] == 2
    assert [(r["reference"], r["updated"], r["proposed"]) for r in outcomes] == [(False, True, True), (True, False, True)]
    path = screen.answerfile(independent, "updated", rows[0])
    edited = read_json(path)
    edited["grade"]["correct"] = False
    write_json(path, edited)
    with pytest.raises(ValueError, match="changed"):
        _validate_panel(private, panel)
