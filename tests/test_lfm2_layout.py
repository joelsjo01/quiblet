"""Verify the LFM2 patch conversion on public, training and reserved screen paths."""

import numpy as np
import pytest
from safetensors import numpy as tensors

from quiblet import checkpoint_screen as screen, screen_engine, screen_protocol, screen_selection as selection
from quiblet.cases import digest, write_json
from quiblet.supervision import fingerprint

KERNEL = "model.layers.0.conv.conv.weight"
PROJECTION = "model.layers.0.conv.in_proj.weight"
PATCH = "patch.safetensors"
VALUES = {
    KERNEL: np.arange(12, dtype=np.float16).reshape(4, 1, 3),
    PROJECTION: np.arange(48, dtype=np.float16).reshape(12, 4),
}


def _out(folder, values):
    source = folder / PATCH
    tensors.save_file(values, source)
    out = folder / digest(source) / "attempt"
    (out / "repaired").mkdir(parents=True)
    source.rename(out / PATCH)
    return out


@pytest.fixture
def trial(tmp_path):
    model = tmp_path / "model"
    write_json(model / "config.json", dict(model_type="lfm2", hidden_size=4, conv_L_cache=3))
    profile = dict(models={"original": str(model), "updated": str(model)}, packs={"a": {"max_tokens": 2}})
    rows = [
        dict(
            id=str(i),
            task="probe",
            family=str(i),
            pack="a",
            tokens=[3, 5 + i],
            split="development" if i < 4 else "heldout",
        )
        for i in range(6)
    ]
    manifest = dict(
        profile=profile, task_counts={"probe": 6}, versions={}, runner_sha256=digest(screen.__file__)
    )
    groups = screen_protocol.cohorts(manifest, rows)
    manifest.update(
        protocol=screen_protocol.protocol(manifest, rows),
        cohorts={k: fingerprint(v) for k, v in groups.items()},
    )
    write_json(tmp_path / "rendered-inputs.json", rows)
    write_json(tmp_path / "manifest.json", manifest)
    return manifest, rows, groups


def _worker(session, out, role, rows):
    """CPU stand-in checks values, layout and digest at the MLX boundary."""
    if role == "repaired":
        assert digest(out / PATCH) == out.parent.name
        patch = tensors.load_file(out / PATCH)
        assert patch.keys() == VALUES.keys()
        np.testing.assert_array_equal(patch[KERNEL][:, :, 0], VALUES[KERNEL][:, 0, :], strict=True)
        np.testing.assert_array_equal(patch[PROJECTION], VALUES[PROJECTION], strict=True)
        assert patch[KERNEL].shape == (4, 3, 1)
    for row in rows:
        screen.save(
            screen.answerfile(out, role, row),
            dict(
                row,
                role=role,
                tokens=[10],
                answer="ok",
                finish="stop",
                prompt_tokens=len(row["tokens"]),
                grade={"correct": True, "task": row["task"], "id": row["id"]},
            ),
        )


@pytest.mark.parametrize("independent", [False, True])
def test_converted_cohort_keeps_original_patch_and_publishes_all_rows(
    tmp_path, trial, monkeypatch, independent
):
    manifest, _, groups = trial
    if independent:
        manifest["profile"]["learning_split"] = "train"
        write_json(tmp_path / "manifest.json", manifest)
    out = _out(tmp_path, VALUES)
    monkeypatch.setattr(screen_engine, "worker", _worker)
    selection._generate(tmp_path, out, groups["fit"])
    assert set(screen.observed(out, "repaired")) == {r["id"] for r in groups["fit"]}
    assert digest(out / PATCH) == out.parent.name
    assert {p.name for p in out.iterdir()} == {PATCH, "repaired"}
    with pytest.raises(ValueError, match="frozen public cohort"):
        selection._generate(tmp_path, out, groups["heldout"])


def test_reserved_conversion_excludes_learning_panels_and_shares_rows(tmp_path, trial, monkeypatch):
    manifest, rows, groups = trial
    patch = _out(tmp_path, VALUES) / PATCH
    monkeypatch.setattr(selection, "_frozen_inputs", lambda session: (manifest, rows))
    monkeypatch.setattr(selection.catalog, "grading_pass", lambda *args: None)
    monkeypatch.setattr(screen_engine, "worker", _worker)
    result = selection.measure_reserved(tmp_path, patch, tmp_path / "final")
    assert set(result) == {"original", "updated", "repaired"}
    for role, answers in result.items():
        assert set(answers) == {r["id"] for r in groups["heldout"]}
        assert all(r["role"] == role for r in answers.values())
    manifest["profile"]["learning_split"] = "train"
    with pytest.raises(ValueError, match="public census"):
        selection.measure_reserved(tmp_path, patch, tmp_path / "forbidden")
    assert not (tmp_path / "forbidden").exists()


@pytest.mark.parametrize("other", [False, True])
def test_unaffected_weights_take_direct_path(tmp_path, trial, monkeypatch, other):
    manifest, _, groups = trial
    if other:
        write_json(tmp_path / "model/config.json", {"model_type": "another_model"})
    out = _out(tmp_path, VALUES if other else {PROJECTION: VALUES[PROJECTION]})
    seen = []
    monkeypatch.setattr(screen_engine, "worker", lambda *args: seen.append(args))
    selection._repair_worker(tmp_path, manifest, out, groups["fit"])
    assert seen == [(tmp_path, out, "repaired", groups["fit"])]


@pytest.mark.parametrize("when", ["before", "during", "layout", "worker"])
def test_tampering_wrong_order_and_worker_failure_leave_no_answers(tmp_path, trial, monkeypatch, when):
    manifest, _, groups = trial
    values = {KERNEL: VALUES[KERNEL].reshape(4, 3, 1)} if when == "layout" else VALUES
    out = _out(tmp_path, values)

    def interrupt(session, folder, role, rows):
        assert when == "worker"
        _worker(session, folder, role, rows[:1])
        raise ValueError("worker failed")

    monkeypatch.setattr(screen_engine, "worker", interrupt)
    if when == "before":
        tensors.save_file({KERNEL: VALUES[KERNEL] + 1}, out / PATCH)
    if when == "during":
        save = tensors.save_file

        def mutate(data, path):
            save(data, path)
            save({KERNEL: VALUES[KERNEL] + 1}, out / PATCH)

        monkeypatch.setattr(tensors, "save_file", mutate)
    with pytest.raises(ValueError, match=r"changed|native LFM2|worker failed"):
        selection._repair_worker(tmp_path, manifest, out, groups["fit"])
    assert not list((out / "repaired").iterdir())
    assert {p.name for p in out.iterdir()} == {PATCH, "repaired"}
