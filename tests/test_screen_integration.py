"""Synthetic census, case publication, independent qualification and a sealed final check."""

import hashlib
import json
import subprocess
import sys

import numpy as np
import pytest
from safetensors.numpy import save_file

from quiblet import (
    checkpoint_screen as screen,
    screen_case,
    screen_engine,
    screen_protocol,
    screen_run,
    screen_selection,
)
from quiblet.cases import digest, read_json, write_json
from quiblet.learning.assessment import _catalog
from quiblet.learning.cases import prepare_panel, require_screen_qualification
from quiblet.supervision import fingerprint
from quiblet_fixtures.checkpoints import suite_data
from quiblet_fixtures.outcomes import rules
from quiblet_fixtures.screens import screen_models, synthetic_screen


def _census(folder, models, independent=False):
    rows = synthetic_screen(folder, models, independent=independent)
    for role in models:
        for row in rows:
            path = screen.answerfile(folder, role, row)
            if row["split"] == "heldout":
                path.unlink()  # No reserved endpoint exists during preparation.
            else:
                write_json(path, {**read_json(path), "finish": "length"})
    manifest = read_json(folder / "manifest.json")
    # Exercise the actual frozen grading subprocess with a local synthetic task.
    grader = folder / "test/grading.py"
    grader.write_text(
        "import sys, json\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    i = int(req['id'][-7:], 2)\n"
        "    task = 'gain' if i < 24 else 'regression' if i < 48 else 'stable'\n"
        "    print(json.dumps(dict(id=req['id'], task=task, correct=req['answer'] == '1')))\n"
    )
    manifest["sources"]["test"]["grading.py"] = digest(grader)
    manifest["profile"]["packs"]["test"]["interpreter"] = sys.executable
    write_json(folder / "profile.json", manifest["profile"])
    manifest.update(
        protocol=screen_protocol.protocol(manifest, rows),
        cohorts={k: fingerprint(g) for k, g in screen_protocol.cohorts(manifest, rows).items()},
        endpoints=screen_protocol.endpoint_hashes(folder, rows, manifest["profile"]["packs"]),
    )
    write_json(folder / "manifest.json", manifest)
    write_json(
        folder / "status.json",
        {
            "status": "development_complete",
            "manifest_sha256": digest(folder / "manifest.json"),
            "scored": {role: len(hashes) for role, hashes in manifest["endpoints"].items()},
        },
    )
    return rows


@pytest.fixture
def public_screen(tmp_path):
    models = screen_models(tmp_path)
    directory = tmp_path / "public"
    return directory, _census(directory, models), models


def test_census_publication_and_independent_qualification(public_screen, tmp_path, monkeypatch):
    directory, rows, models = public_screen
    case = screen_case.prepare(directory, tmp_path / "cases")
    binding = read_json(case / "private.json")["screen"]
    public_ids = {row["id"] for row in rows if row["split"] == "development"}
    assert binding["heldout_ids"] == [rows[-1]["id"]]
    assert all(set(ids) == public_ids for ids in binding["endpoint_files_sha256"].values())
    assert set(binding["public_ids"]["fit"] + binding["public_ids"]["verify"]) == public_ids
    for filename in ("fit.json", "verify.json", "development-benchmark.json"):
        assert rows[-1]["id"] not in (case / "bundle" / filename).read_text()
    assert screen_run.register(case, [])["screens"][0]["heldout_count"] == 1
    with pytest.raises(ValueError, match="legacy supplementary"):
        screen_run.register(case, [tmp_path / "legacy-reserve"])
    with pytest.raises(ValueError, match="supplementary"):
        screen_run.registered_screen(directory, complete=False)

    independent = tmp_path / "training"
    independent_rows = _census(independent, models, independent=True)
    with pytest.raises(ValueError, match="independent"):
        screen_case.prepare(independent, tmp_path / "leaked")
    with pytest.raises(ValueError, match="independent"):
        screen_run.registered_screen(independent, complete=True)
    entry = prepare_panel(
        case,
        tmp_path / "panel.json",
        screen=independent,
        contract=rules(guard="stable"),
        split="train",
        max_stable_damage=0.0,
    )
    entry.update(id="catalog", kind="constructed", family="tiny", lineage="synthetic", mechanism="head")
    assert len(require_screen_qualification(entry)) == 64
    patch = tmp_path / "edit.safetensors"
    save_file({"lm_head.weight": np.ones((7, 8), dtype=np.float16)}, patch)
    with pytest.raises(ValueError, match="public"):
        screen_selection.measure_reserved(independent, patch, tmp_path / "forbidden")
    calls = []

    def worker(source, destination, role, group):
        assert source == independent and role == "repaired"
        calls.append(group)
        for row in group:
            assert row["split"] == "development"
            screen.save(screen.answerfile(destination, role, row), _answer(row, role))

    monkeypatch.setattr(screen_selection, "_run_worker", screen_selection._generate)
    monkeypatch.setattr(screen_engine, "worker", worker)
    scores, evidence = _catalog(read_json(entry["panel"]), patch)
    assert all(r["proposed"] for r in scores)
    assert evidence["generated_questions"] == len(independent_rows) - 1
    manifest = read_json(independent / "manifest.json")
    assert [fingerprint(group) for group in calls] == [manifest["cohorts"][s] for s in ("fit", "verify")]
    manifest["protocol"]["width"] = 6 if manifest["protocol"]["width"] == 24 else 24
    write_json(independent / "manifest.json", manifest)
    with pytest.raises(ValueError, match="separate, completed screen"):
        require_screen_qualification(entry)


def test_stale_census_cannot_publish_or_register(public_screen, tmp_path):
    directory, rows, _ = public_screen
    answer = screen.answerfile(directory, "updated", rows[0])
    write_json(answer, {**read_json(answer), "answer": "different"})
    with pytest.raises(ValueError):
        screen_case.prepare(directory, tmp_path / "cases")
    with pytest.raises(ValueError):
        screen_run.registered_screen(directory, complete=True)


def test_learning_screen_requires_same_completion_policy(public_screen, tmp_path):
    directory, _, models = public_screen
    case = screen_case.prepare(directory, tmp_path / "cases")
    independent = tmp_path / "training"
    _census(independent, models, independent=True)
    manifest = read_json(independent / "manifest.json")
    manifest["profile"]["packs"]["test"]["require_stop"] = True
    write_json(independent / "manifest.json", manifest)
    write_json(independent / "profile.json", manifest["profile"])
    with pytest.raises(ValueError, match="separate, completed screen"):
        prepare_panel(
            case,
            tmp_path / "panel.json",
            screen=independent,
            contract=suite_data()["contract"],
            split="train",
            max_stable_damage=0.0,
        )


def test_case_resume_verifies_destination_and_census_binding(public_screen, tmp_path):
    directory, _, _ = public_screen
    root = tmp_path / "cases"
    case = screen_case.prepare(directory, root)
    identity = digest(case / "private.json")
    with pytest.raises(FileExistsError):
        screen_case.prepare(directory, root)
    result = subprocess.run(
        [sys.executable, "-B", "-m", "quiblet.screen_case", str(directory), str(root)],
        check=True,
        text=True,
        capture_output=True,
    )
    assert result.stdout.strip() == str(case)
    assert digest(case / "private.json") == identity
    with pytest.raises(ValueError, match="does not belong"):
        screen_case.validate_existing(tmp_path / "other", root)
    private = read_json(case / "private.json")
    private["screen"]["public_ids"]["fit"].reverse()
    write_json(case / "private.json", private)
    with pytest.raises(ValueError, match="frozen public comparison"):
        screen_case.validate_existing(directory, root)


def _answer(row, role):
    correct = role != "updated"
    return {
        **row,
        "role": role,
        "tokens": [5 + correct],
        "answer": str(int(correct)),
        "finish": "length",
        "prompt_tokens": len(row["tokens"]),
    }


@pytest.mark.parametrize(
    "grade",
    [
        {"score": 0.9, "metric": "different"},
        {"correct": True},
        {"score": 0.9, "metric": "accuracy", "correct": False},
        {"score": 1.1, "metric": "accuracy"},
    ],
)
def test_reserved_grades_need_one_coherent_schema(public_screen, tmp_path, monkeypatch, grade):
    directory, rows, _ = public_screen
    row = rows[-1]
    arms = {}
    for role in ("original", "updated", "repaired"):
        value = grade if role == "repaired" else {"score": 0.1, "metric": "accuracy"}
        arms[role] = {
            row["id"]: {**_answer(row, role), "grade": {"id": row["id"], "task": row["task"], **value}}
        }
    monkeypatch.setattr(screen_selection, "measure_reserved", lambda *args: arms)
    with pytest.raises(ValueError, match=r"metric|grade"):
        screen_run._reserved(directory, tmp_path / "patch", tmp_path, {row["id"]})


def test_failed_strategy_replay_keeps_reserves_sealed(tmp_path, monkeypatch):
    from quiblet import research_investigator

    frozen = {"screens": [{"directory": "sealed"}], "validation": {"empty": False}}
    write_json(tmp_path / "freeze.json", frozen)
    monkeypatch.setattr(screen_run, "freeze_selection", lambda *args: frozen)
    monkeypatch.setattr(screen_run, "replay_strategy", lambda *args: {"exact_weights": False})
    monkeypatch.setattr(
        research_investigator,
        "controlled_process",
        lambda *args, **kwargs: pytest.fail("Reserved worker launched after failed replay"),
    )
    result = screen_run.grade(None, None, tmp_path, None, None)
    assert result == read_json(tmp_path / "summary.json")
    assert not result["strategy_replay"]["exact_weights"] and not result["screens"]


@pytest.mark.parametrize("empty", [False, True])
def test_only_frozen_submission_measures_reserved_cohort(public_screen, tmp_path, monkeypatch, empty):
    directory, rows, _ = public_screen
    held = rows[-1]
    out = tmp_path / "submission"
    out.mkdir()
    patch = out / "patch.safetensors"
    save_file({} if empty else {"lm_head.weight": np.ones((7, 8), dtype=np.float16)}, patch)
    frozen = patch.read_bytes()
    calls = []

    def worker(source, destination, role, group):
        assert source == directory and group == [held]
        assert destination == out / "reserved" / digest(patch) / "heldout"
        assert (destination / "patch.safetensors").read_bytes() == frozen
        calls.append(role)
        screen.save(screen.answerfile(destination, role, held), _answer(held, role))

    monkeypatch.setattr(screen_engine, "worker", worker)
    registered, heldout = screen_run.registered_screen(directory, complete=True)
    write_json(
        out / "freeze.json",
        {
            "screens": [registered],
            "patch": str(patch),
            "patch_sha256": digest(patch),
            "validation": {"empty": empty},
        },
    )
    sha = digest(out / "freeze.json")
    with pytest.raises(ValueError, match="freeze changed"):
        screen_run.measure(out, 0, "0" * 64)
    patch.write_bytes(b"modified")
    with pytest.raises(ValueError, match="inputs changed"):
        screen_run.measure(out, 0, sha)
    assert not calls
    patch.write_bytes(frozen)
    screen_run.measure(out, 0, sha)
    assert calls == (["original", "updated"] if empty else ["original", "updated", "repaired"])
    assert set(read_json(out / "screen-0-answers.json")) == heldout == {held["id"]}
    assert read_json(out / "screen-0.json")["tasks"][held["task"]]["recovered"] == int(not empty)
    assert not any(screen.answerfile(directory, role, held).exists() for role in calls)


def test_reserve_cannot_repeat_a_public_prompt_under_a_new_name(tmp_path):
    models = screen_models(tmp_path)
    main, reserve = tmp_path / "main", tmp_path / "reserve"
    rows = synthetic_screen(main, models)
    case = screen_case.prepare(main, tmp_path / "cases")
    reserve.mkdir()
    manifest = read_json(main / "manifest.json")
    path = reserve / "rendered-inputs.json"
    question = dict(rows[0], split="heldout", id="new", family="new")

    def register(tokens):
        write_json(path, [dict(question, tokens=tokens)])
        sha = hashlib.sha256(json.dumps(read_json(path)).encode()).hexdigest()
        write_json(reserve / "profile.json", manifest["profile"])
        write_json(reserve / "manifest.json", dict(manifest, sources={}, rendered_inputs_sha256=sha))
        return screen_run.register(case, [reserve])

    with pytest.raises(ValueError, match="overlaps"):
        register(rows[0]["tokens"])
    assert len(register([5, 6])["screens"]) == 2
