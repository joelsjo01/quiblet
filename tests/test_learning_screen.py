"""Public catalog qualification with staged tiny models and scripted grade records."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform

import pytest

from learning_fixture import UNCHANGED, scripted_episode
from quiblet import checkpoint_screen as screen, overnight, screen_case, team_investigator
from quiblet.cases import digest, read_json, write_json
from quiblet.learning.assessment import _measure, assess_attempt
from quiblet.learning.cases import prepare_panel, require_screen_qualification
from quiblet.learning.comparison import compare_controls
from quiblet.learning.rollout import Episode
from quiblet.supervision import ControlledInterrupt, ExecutionControl
from test_causal_evaluation import released_checkpoint, suite_data
from test_solo import call


def synthetic_screen(folder, models, *, independent=False):
    pack = folder / "test"
    pack.mkdir(parents=True)
    (pack / "grading.py").write_text("raise AssertionError('no grader should run')\n")
    profile = {"models": models, "primary": ["gain", "regression"], "template_date": "2026",
               "packs": {"test": {"path": "test", "max_tokens": 1}}}
    if independent:
        profile["learning_split"] = "train"
    rows, inputs = [], []
    for i, task in enumerate(["gain"] * 24 + ["regression"] * 24 + ["stable"] * 25):
        bits = f"{int(independent)}{i:07b}"
        key = f"question-{bits}"
        inputs.append({"id": key, "task": task, "family": key, "prompt": " ".join(bits), "expected": "1"})
        row = {"id": key, "task": task, "family": "test/" + key, "pack": "test",
               "split": "heldout" if i == 72 else "development", "tokens": [5 + int(bit) for bit in bits]}
        rows.append(row)
        for role in ("original", "updated"):
            correct = task != ("gain" if role == "original" else "regression")
            write_json(screen.answerfile(folder, role, row), {**row, "role": role, "tokens": [5 + correct],
                       "answer": str(int(correct)), "grade": {"id": key, "task": task, "correct": correct},
                       "prompt_tokens": len(bits)})
    (pack / "inputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in inputs))
    write_json(folder / "rendered-inputs.json", rows)
    files = {f: digest(pack / f) for f in ("inputs.jsonl", "grading.py")}
    write_json(folder / "profile.json", profile)
    write_json(folder / "manifest.json", {
        "profile": profile, "runner_sha256": digest(screen.__file__), "versions": {}, "sources": {"test": files},
        "models": {role: {"path": path, "receipt_sha256": digest(screen.modeldir(profile, role) / "quiblet-download.json")}
                   for role, path in models.items()},
        "dtype": "float16", "stop_ids": [2], "task_counts": Counter(r["task"] for r in rows),
        "rendered_inputs_sha256": hashlib.sha256(json.dumps(read_json(folder / "rendered-inputs.json")).encode()).hexdigest()})
    write_json(folder / "status.json", {"status": "finished", "scored": {"original": len(rows), "updated": len(rows)}})
    return rows


@pytest.fixture
def catalog(tmp_path):
    reference = released_checkpoint(tmp_path / "old", updated=False)
    updated = released_checkpoint(tmp_path / "new", updated=True)
    write_json(reference / "quiblet-download.json", {"files": {p.name: {"sha256": digest(p)} for p in reference.iterdir()}})
    models = {"original": str(reference), "updated": str(updated)}
    public, independent = tmp_path / "public", tmp_path / "training"
    rows = synthetic_screen(public, models)
    independent_rows = synthetic_screen(independent, models, independent=True)
    case = screen_case.prepare(public, tmp_path / "cases")
    # These synthetic protected records become unavailable after case staging.
    for directory, contents in ((public, rows), (independent, independent_rows)):
        for role in ("original", "updated"):
            path = screen.answerfile(directory, role, contents[-1])
            path.rename(path.with_suffix(".unavailable"))
    contract = suite_data()["contract"]
    contract["behaviors"]["stable"] = {**contract["behaviors"]["regression"], "role": "guard", "min_recovery": 0.}

    def register(name):
        fields = prepare_panel(case, tmp_path / name, screen=independent, contract=contract,
                               split="train", max_stable_damage=0.)
        return {"id": "screen", "kind": "constructed", "family": "tiny",
                "lineage": "synthetic", "mechanism": "head", **fields}

    return register("valid.json"), contract, register, public, rows


def test_duplicate_text_cannot_inflate_screen_families(catalog):
    from quiblet.learning.cases import _screen_partitions

    _, _, _, public, _ = catalog
    manifest = read_json(public / "manifest.json")
    path = public / manifest["profile"]["packs"]["test"]["path"] / "inputs.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[1]["prompt"] = "  " + rows[0]["prompt"] + " "
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    manifest["sources"]["test"]["inputs.jsonl"] = digest(path)
    write_json(public / "manifest.json", manifest)
    with pytest.raises(ValueError, match="question family"):
        _screen_partitions(public, "test")


def test_screen_qualification_binds_public_evidence_and_thresholds(catalog):
    entry, contract, register, public, rows = catalog
    assert len(require_screen_qualification(entry)) == 64
    with pytest.raises(ValueError, match="another split"):
        require_screen_qualification({**entry, "split": "development"})
    contract["behaviors"]["gain"]["min_change"] = .99
    with pytest.raises(ValueError, match="insufficient"):
        require_screen_qualification(register("insufficient.json"))
    file = screen.answerfile(public, "original", rows[0])
    write_json(file, {**read_json(file), "answer": "changed"})
    with pytest.raises(ValueError, match="endpoint changed"):
        require_screen_qualification(entry)


def test_missing_stable_denominator_blocks_catalog_qualification(catalog, monkeypatch):
    from quiblet.learning import cases

    entry = catalog[0]
    rows = cases.public_screen_rows(entry)
    for row in rows:
        if row["behavior"] == "stable":
            row.update(reference=False, updated=False, proposed=False)
    monkeypatch.setattr(cases, "public_screen_rows", lambda case: rows)
    with pytest.raises(ValueError, match="insufficient"):
        require_screen_qualification(entry)


def test_screen_registration_cannot_bypass_normal_team_or_offline_gate(tmp_path, catalog):
    entry = catalog[0]
    args = (overnight.COLD_CONFIG, tmp_path / "actor", entry["directory"], tmp_path / "session")
    with pytest.raises(ValueError, match="passing qualification"):
        team_investigator.Team(*args)
    with pytest.raises(ValueError, match="offline"):
        Episode(*args, registered_case=entry)
    with pytest.raises(TypeError, match="registered_case"):
        Episode(*args)
    assert not (tmp_path / "session").exists()


def test_catalog_benchmark_invalid_request_and_changed_host_inputs(tmp_path, catalog, monkeypatch):
    from safetensors.torch import save_file
    import torch
    from quiblet import public_patch

    case = Path(catalog[0]["directory"])
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    patch = workspace / "patch.safetensors"
    save_file({}, patch)
    monkeypatch.setenv("WORKSPACE_DIR", str(workspace))

    def reject(turn, error_type, **options):
        output = tmp_path / "benchmarks" / str(turn)
        write_json(output / "request.json", {"action": "benchmark", "patch": patch.name, **options})
        with pytest.raises(error_type):
            public_patch._worker(case / "bundle", workspace, output, case / "private.json")
        return read_json(output / "error.json")["invalid_input"]

    assert reject(0, public_patch.InvalidBenchmarkInput, ids=["unknown"])
    assert reject(1, public_patch.InvalidBenchmarkInput, behavior="missing")
    save_file({"lm_head.weight": torch.ones(1)}, patch)
    assert reject(2, public_patch.InvalidBenchmarkInput)
    write_json(case / "bundle/fit.json", [])
    assert not reject(3, ValueError)


def test_catalog_controls_require_identical_qualification_before_search(tmp_path, catalog):
    entry, contract, register, _, _ = catalog
    stopped = tmp_path / "STOP"
    stopped.touch()
    control = ExecutionControl(stop_path=stopped)
    with pytest.raises(ControlledInterrupt):
        compare_controls(entry, tmp_path / "valid", control=control)
    receipt = read_json(tmp_path / "valid/registration.json")
    assert receipt["qualification_sha256"] == require_screen_qualification(entry)
    contract["behaviors"]["regression"]["min_change"] = .99
    with pytest.raises(ValueError, match="insufficient"):
        compare_controls(register("weak.json"), tmp_path / "weak", control=control)
    assert not (tmp_path / "weak").exists()


@pytest.mark.parametrize("changed", [False, True])
def test_catalog_edit_cannot_earn_reward_from_worker_drift(tmp_path, catalog, monkeypatch, changed):
    from safetensors.torch import save_file
    from quiblet import causal_lab, screen_selection

    entry = catalog[0]
    pair = causal_lab.ResearchCase(Path(entry["directory"]) / "bundle")
    patch = tmp_path / "identity.safetensors"
    head = pair.weight("lm_head.weight").clone()
    if changed:
        head[0, -1] = 1  # Unused column of the tiny model. Bypassed an identity-only guard.
    save_file({"lm_head.weight": head}, patch)

    def drift(directory, patch, ids, cache):
        answers = {}
        for key in ids:
            data = read_json(screen.answerfile(directory, "updated", {"id": key}))
            assert data["split"] == "development"
            answers[key] = {**data, "role": "repaired", "generated_questions": 1,
                            "answer": "1", "tokens": [6], "grade": {**data["grade"], "correct": True}}
        return answers

    monkeypatch.setattr(screen_selection, "measure_selection", drift)
    with pytest.raises(ValueError, match="updated token or grade calibration failed"):
        _measure(entry, read_json(entry["panel"]), patch, tmp_path / "evidence.json")


def test_catalog_calibration_covers_both_screens_and_endpoints_once(tmp_path, catalog, monkeypatch):
    from safetensors.torch import load_file, save_file
    from quiblet import causal_lab, screen_selection

    entry, _, _, public, _ = catalog
    panel = read_json(entry["panel"])
    pair = causal_lab.ResearchCase(Path(entry["directory"]) / "bundle")
    patch = tmp_path / "edit.safetensors"
    head = pair.weight("lm_head.weight").clone()
    head[0, -1] = 1
    save_file({"lm_head.weight": head}, patch)
    calls = []
    drift = True

    def measure(directory, weights, ids, cache):
        edited = patch == weights
        loaded = load_file(weights)
        assert loaded
        role = "original" if len(loaded) > 1 else "updated"
        calls.append((directory, role, edited))
        outputs = {}
        for key in ids:
            row = read_json(screen.answerfile(directory, role, {"id": key}))
            assert row["split"] == "development"
            if drift and role == "original" and directory != public:
                row["tokens"] = [999]
            outputs[key] = {**row, "role": "repaired", "generated_questions": 1}
        return outputs

    monkeypatch.setattr(screen_selection, "measure_selection", measure)
    with pytest.raises(ValueError, match="reference token or grade calibration failed"):
        _measure(entry, panel, patch, tmp_path / "invalid.json")
    assert not any(c[2] for c in calls)
    calls.clear()
    drift = False
    for arm in range(2):
        out = tmp_path / f"arm-{arm}.json"
        assert _measure(entry, panel, patch, out)["reward"] == 0.
        evidence = read_json(out)
        assert evidence["calibration"]["cache_hit"] == bool(arm)
        assert evidence["calibration"]["generated_questions"] == (0 if arm else 4 * 72)
        assert all(r["id"].startswith("question-1") for r in evidence["rows"])
    independent = Path(panel["screen"])
    assert calls == [(path, role, False) for role in ("updated", "original") for path in (public, independent)] + [
        (independent, "updated", True)] * 2


def test_catalog_protection_across_cases_and_formats(tmp_path, catalog, monkeypatch):
    from quiblet.learning import cases

    entry = catalog[0]
    # Supply a second registry entry at the metadata boundary. Its IDs and
    # families differ from the catalog, so only prompt matching can detect reuse.
    directory = tmp_path / "other"
    other = {**entry, "id": "other", "directory": str(directory)}
    original, panel = cases._private, cases.load_panel
    monkeypatch.setattr(cases, "_private", lambda e: original(e) if e is entry else
                        {"weight_identities": ["old", "new"], "bundle": str(directory / "bundle")})
    monkeypatch.setattr(cases, "_rendered_keys", lambda private, parts: ())
    monkeypatch.setattr(cases, "load_panel", lambda e: panel(e) if e is entry else
                        {"rows": [{"id": "new", "family": "new", "prompt": "new"}]})
    plan = {"version": 1, "cases": [entry, other]}

    def question(part, prompt):
        write_json(directory / (part + ".json"), [{"id": part, "family": part, "prompt": prompt}])

    for name in ("bundle/fit", "bundle/verify", "qualification", "check"):
        question(name, name)
    question("bundle/fit", "  ".join("00000000"))  # Public reuse is permitted.
    assert cases.validate_plan(plan) == plan
    question("bundle/fit", "  ".join("01001000"))  # Protected on the original screen.
    with pytest.raises(ValueError, match="protected"):
        cases.validate_plan(plan)
    question("bundle/fit", "  ".join("10000000"))  # Independent learning question.
    with pytest.raises(ValueError, match="independent panel"):
        cases.validate_plan(plan)
    question("bundle/fit", "fit")
    question("check", "  ".join("00000000"))
    with pytest.raises(ValueError, match="protected"):
        cases.validate_plan(plan)


@pytest.mark.skipif(platform.system() != "Darwin", reason="Production execution sandbox needs macOS")
def test_registered_catalog_episode_launch_test_finish_replay_and_grade(tmp_path, catalog, monkeypatch):
    entry = catalog[0]
    session, record = scripted_episode(tmp_path, monkeypatch, entry, [
        call("write", path="strategy.py", content=UNCHANGED), call("test", strategy="strategy.py", limit=1),
        call("finish", test=0)])
    assert record["phase"] == "finished" and "study_kind" not in record
    assert record["screen_qualification_sha256"] == require_screen_qualification(entry)
    assert not any("question-1" in json.dumps(read_json(t["protocol"])) for t in record["turns"])
    result = assess_attempt(session, entry, tmp_path / "grade")
    assert result["status"] == "graded", result
    assert result["replayed"] and result["unchanged"] and not result["success"]
    assert result["families"]["n"] == 72 and result["families"]["G"] == 1.
    assert result["reward"] == 0. and not result["eligible_for_rl"]
    assert result["qualification_sha256"] == record["screen_qualification_sha256"]
    record["screen_qualification_sha256"] = "0" * 64
    write_json(session / "session.json", record)
    rejected = assess_attempt(session, entry, tmp_path / "changed")
    assert rejected["status"] == "infra_error" and rejected["reward"] is None
