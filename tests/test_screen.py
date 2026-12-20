"""Exercise the actual host workflow, including cached endpoints, without Apple hardware."""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.numpy import save_file

from quiblet import checkpoint_screen as io, screen, screen_engine, screen_protocol, screen_selection
from quiblet.supervision import fingerprint


def model(path, *, layers=2):
    path.mkdir()
    io.save(
        path / "config.json",
        dict(model_type="qwen2", num_attention_heads=4, hidden_size=128, num_hidden_layers=layers),
    )
    io.save(path / "generation_config.json", {})
    (path / "model.safetensors").write_bytes(b"fixture")
    files = {f.name: {"sha256": io.digest(f)} for f in path.iterdir()}
    io.save(path / "quiblet-download.json", {"files": files})
    return str(path)


@pytest.fixture
def catalog(tmp_path, monkeypatch):
    source, store = tmp_path / "source", tmp_path / "store"
    source.mkdir()
    (source / "grading.py").write_text(
        "import sys, json\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    print(json.dumps(dict(id=req['id'], task='test', correct=req['answer'] == 'ok')))\n"
    )
    profile = {
        "discovery": True,
        "models": {k: model(tmp_path / k) for k in screen.ROLES},
        "packs": {"all": {"path": ".", "max_tokens": 64, "interpreter": sys.executable}},
    }
    io.save(source / "profile.json", profile)
    rows = [
        dict(
            id=str(i),
            family=str(i // 2),
            pack="all",
            task="test",
            tokens=[1] * (12 - i),
            split="development" if i < 10 else "heldout",
        )
        for i in range(12)
    ]
    calls, published = [], []

    def freeze(folder, profile):
        models = {
            k: {"path": v, "receipt_sha256": io.digest(Path(v) / "quiblet-download.json")}
            for k, v in profile["models"].items()
        }
        io.save(
            folder / "manifest.json",
            dict(
                models=models,
                profile=profile,
                runner_sha256=io.digest(Path(io.__file__)),
                versions={},
                sources={"all": {"grading.py": io.digest(source / "grading.py")}},
                dtype="float16",
                stop_ids=[3],
                task_counts={"test": len(rows)},
                rendered_inputs_sha256=hashlib.sha256(json.dumps(rows).encode()).hexdigest(),
            ),
        )
        io.save(folder / "rendered-inputs.json", rows)
        return rows

    def worker(folder, destination, role, group):
        assert all(r["split"] == "development" for r in group)
        calls.append((role, [r["id"] for r in group]))
        for row in group:
            io.save(
                io.answerfile(destination, role, row),
                dict(
                    row,
                    role=role,
                    prompt_tokens=len(row["tokens"]),
                    tokens=[1],
                    answer="ok" if role != "updated" else "",
                    finish="stop",
                    peak_gpu_bytes=12,
                ),
            )

    monkeypatch.setattr(io, "freeze", freeze)
    monkeypatch.setattr(screen_engine, "worker", worker)
    monkeypatch.setattr(screen, "stage", published.append)
    monkeypatch.setattr(screen_selection, "_run_worker", screen_selection._generate)
    return SimpleNamespace(
        source=source,
        store=store,
        rows=rows,
        calls=calls,
        worker=worker,
        published=published,
        profile=profile,
        run=lambda **kw: screen.run(source, store, **kw),
    )


def test_census_reuses_only_complete_cohorts_and_restores_report(catalog, tmp_path, monkeypatch):
    def interrupted(*args):
        catalog.worker(*args)
        if len(catalog.calls) == 2:
            raise screen.BudgetExpired

    monkeypatch.setattr(screen_engine, "worker", interrupted)
    with pytest.raises(screen.BudgetExpired):
        catalog.run()
    assert not list(catalog.store.glob("*/screen")) and not catalog.published
    assert len(list((catalog.store / "cache").glob("*.json"))) == 1
    monkeypatch.setattr(screen_engine, "worker", catalog.worker)
    session = catalog.run()
    assert len(catalog.calls) == 5 and catalog.calls[1] == catalog.calls[2]
    assert catalog.published == [session]
    assert io.read(session / "manifest.json")["protocol"]["width"] == 24
    assert io.read(session / "status.json")["costs"]["fit"]["original"]["cached"]
    io.save(session / "report.json", {})
    assert catalog.run() == session and len(catalog.calls) == 5
    assert io.read(session / "report.json")["tasks"]["test"]["losses"] == 10
    other = catalog.run(overrides={"updated": Path(model(tmp_path / "other"))})
    assert other != session and [r for r, _ in catalog.calls[5:]] == ["updated"] * 2
    large = catalog.run(overrides={"updated": Path(model(tmp_path / "large", layers=10000))})
    assert io.read(large / "manifest.json")["protocol"]["width"] == 6 and len(catalog.calls) == 11


@pytest.mark.parametrize("filename", ["profile.json", "rendered-inputs.json", "original", "updated"])
def test_warm_census_requires_unchanged_source_and_endpoint_files(catalog, filename):
    session = catalog.run()
    path = (
        io.answerfile(session, filename, catalog.rows[0]) if filename in screen.ROLES else session / filename
    )
    io.save(path, {"answer": "changed"})
    with pytest.raises((KeyError, ValueError)):
        catalog.run()
    assert catalog.published == [session]


def test_filtered_patch_reuses_full_split_without_exposing_other_rows(catalog, tmp_path):
    session = catalog.run()
    manifest = io.read(session / "manifest.json")
    groups = screen_protocol.cohorts(manifest, catalog.rows)
    patch = tmp_path / "patch.safetensors"
    save_file({"w": np.ones((1,), dtype=np.float16)}, patch)
    cache = tmp_path / "cache"

    def measure(keys):
        results = screen_selection.measure_selection(session, patch, keys, cache)
        assert list(results) == keys
        return sum(r["generated_questions"] for r in results.values())

    fit, verify, reserved = ([r["id"] for r in groups[k]] for k in ("fit", "verify", "heldout"))
    with pytest.raises(ValueError):
        measure(reserved)
    assert measure(fit[:1]) == len(fit)
    assert measure(fit) == 0
    assert measure(verify + fit) == len(verify)
    assert catalog.calls[4:] == [("repaired", fit), ("repaired", verify)]
    path = next(cache.glob("*/*/fit.json"))
    record = io.read(path)
    record["answers"][fit[0]]["grade"]["correct"] = False
    io.save(path, record)
    with pytest.raises(ValueError, match="Cached candidate"):
        measure(fit)


def test_separate_panel_has_no_publication_and_no_shared_endpoint_cache(catalog):
    profile = catalog.profile
    del profile["discovery"]
    io.save(catalog.source / "profile.json", profile)
    with pytest.raises(ValueError, match="discovery"):
        catalog.run()
    profile["learning_split"] = "train"
    io.save(catalog.source / "profile.json", profile)
    session = catalog.run()
    assert not catalog.published and not (session / "report.json").exists()
    assert not (catalog.store / "cache").exists()
    assert len(list((session.parent / "cache").glob("*.json"))) == 4


@pytest.mark.parametrize("required", [False, True])
def test_stop_rule_applies_to_census_candidate_and_reserved_grades(catalog, tmp_path, monkeypatch, required):
    profile = catalog.profile
    profile["packs"]["all"].update(require_stop=required, max_tokens=2)
    io.save(catalog.source / "profile.json", profile)
    (catalog.source / "grading.py").write_text(
        "import sys, json\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    assert set(req) == {'id', 'answer'}\n"
        "    print(json.dumps(dict(id=req['id'], task='test', correct=True, valid=True, single_box=True)))\n"
    )

    def worker(source, out, role, group):
        for row in group:
            capped = int(row["id"]) % 2 == 0
            io.save(
                io.answerfile(out, role, row),
                dict(
                    row,
                    role=role,
                    prompt_tokens=len(row["tokens"]),
                    tokens=[1, 2] if capped else [1],
                    answer="42",
                    finish="length" if capped else "stop",
                    peak_gpu_bytes=12,
                ),
            )

    monkeypatch.setattr(screen_engine, "worker", worker)
    session = catalog.run()
    assert catalog.run() == session
    patch = tmp_path / "patch.safetensors"
    save_file({"w": np.ones((1,), dtype=np.float16)}, patch)
    cache = tmp_path / "cache"
    ids = [r["id"] for r in catalog.rows if r["split"] == "development"]
    for role in screen.ROLES:
        for key, record in io.observed(session, role).items():
            assert record["grade"]["correct"] is (not required or int(key) % 2 == 1)
    measured = screen_selection.measure_selection(session, patch, ids, cache)
    reserved = screen_selection.measure_reserved(session, patch, tmp_path / "reserved")
    for records in [measured, *reserved.values()]:
        for key, record in records.items():
            grade = record["grade"]
            assert grade["correct"] is grade["single_box"] is (not required or int(key) % 2 == 1)
            assert grade["valid"]

    if required:
        # A cache produced before enforcement could be internally consistent.
        path = next(cache.glob("*/*/fit.json"))
        record = io.read(path)
        capped = next(r for r in record["answers"].values() if r["finish"] == "length")
        capped["grade"]["correct"] = True
        manifest = io.read(session / "manifest.json")
        identity = [path.parent.parent.name, io.digest(patch), manifest["cohorts"]["fit"]]
        record["sha256"] = fingerprint([identity, record["answers"]])
        io.save(path, record)
        with pytest.raises(ValueError, match="truncated"):
            screen_selection.measure_selection(session, patch, ids, cache)


def test_stop_rule_rejects_previously_credited_capped_endpoint(catalog):
    catalog.profile["packs"]["all"]["require_stop"] = True
    io.save(catalog.source / "profile.json", catalog.profile)
    session = catalog.run()
    path = io.answerfile(session, "original", catalog.rows[0])
    record = io.read(path)
    assert record["grade"]["correct"]
    io.save(path, {**record, "finish": "length", "tokens": [1] * 64})
    # Keep every stored checksum consistent to exercise the semantic check.
    manifest = io.read(session / "manifest.json")
    manifest["endpoints"]["original"][record["id"]] = io.digest(path)
    io.save(session / "manifest.json", manifest)
    status = io.read(session / "status.json")
    io.save(session / "status.json", {**status, "manifest_sha256": io.digest(session / "manifest.json")})
    with pytest.raises(ValueError, match="truncated"):
        catalog.run()
    with pytest.raises(ValueError, match="truncated"):
        screen_selection._frozen_inputs(session)


def test_stop_rule_rejects_nonboolean_flags_and_continuous_grades(catalog):
    catalog.profile["packs"]["all"]["require_stop"] = 1
    io.save(catalog.source / "profile.json", catalog.profile)
    with pytest.raises(ValueError, match="boolean"):
        catalog.run()
    assert not catalog.calls
    with pytest.raises(ValueError, match="binary"):
        screen.check_completion(
            {"pack": "x", "grade": {"score": 1.0}, "finish": "stop"}, {"x": {"require_stop": True}}
        )


def test_reject_bad_public_catalog_before_generation(catalog):
    catalog.rows[:] = catalog.rows[:-2]
    with pytest.raises(ValueError, match="reserved"):
        catalog.run()
    assert not catalog.calls


def test_endpoint_cache_cannot_replay_edited_record(catalog):
    catalog.run()
    for path in (catalog.store / "cache").glob("*.json"):
        entry = io.read(path)
        entry["answers"][0]["answer"] = "corrupted"
        io.save(path, entry)
    with pytest.raises(ValueError, match="Cached cohort"):
        catalog.run(overrides={"updated": Path(catalog.profile["models"]["original"])})


def test_foreign_endpoint_never_admitted_on_resume_or_patch(catalog):
    session = catalog.run()
    (session / "updated" / "unregistered.json").write_text("do not parse this file")
    with pytest.raises(ValueError, match="endpoint files"):
        catalog.run()
    with pytest.raises(ValueError, match="endpoint files"):
        screen_selection._frozen_inputs(session)


def test_child_checks_schedule_after_queueing(catalog, tmp_path):
    session = catalog.run()
    manifest = io.read(session / "manifest.json")
    fit = screen_protocol.cohorts(manifest, catalog.rows)["fit"]
    manifest["protocol"]["engine_sha256"] = "0" * 64
    io.save(session / "manifest.json", manifest)
    with pytest.raises(ValueError, match="worker launch"):
        screen_selection._generate(session, tmp_path, fit)
    assert len(catalog.calls) == 4


def test_reject_same_prompt_in_two_families_before_generation(catalog):
    catalog.rows[-1]["tokens"] = catalog.rows[0]["tokens"]
    with pytest.raises(ValueError, match="question family"):
        catalog.run()
    assert catalog.calls == []
