"""Verify the frozen SFT release without needing the full local collection."""

import json

import pytest

from quiblet.supervision import fingerprint
from tools import sft_dataset


def test_release_binds_inputs_and_provenance(tmp_path, monkeypatch):
    path = tmp_path / "examples.json"
    item = dict(prompt=[1], tokens=[2], mask=[True], weight=1.0)
    release = dict(items=[item], sources={"example": "original"})
    monkeypatch.setattr(sft_dataset, "RELEASE", fingerprint(release))
    path.write_text(json.dumps(release))
    assert sft_dataset.load(path) == release
    for changed in (
        dict(release, sources={"example": "different"}),
        dict(release, items=[dict(item, mask=[False])]),
        dict(release, items=[dict(item, weight=0.1)]),
    ):
        path.write_text(json.dumps(changed))
        with pytest.raises(ValueError, match="reviewed"):
            sft_dataset.load(path)


def test_rebuild_refuses_drift_and_preserves_existing_file(tmp_path, monkeypatch):
    from tools import lesson_pool

    path = tmp_path / "v1.json"
    monkeypatch.setattr(sft_dataset, "DATASET", path)
    monkeypatch.setattr(lesson_pool, "build", lambda *, early: ([1], {"early": early}))
    monkeypatch.setattr(sft_dataset, "_package", lambda items, audit: dict(items=items, audit=audit))
    with pytest.raises(ValueError, match="reviewed"):
        sft_dataset.rebuild()
    assert not path.exists()
    expected = dict(items=[1], audit={"early": True})
    monkeypatch.setattr(sft_dataset, "RELEASE", fingerprint(expected))
    assert sft_dataset.rebuild() == expected
    path.write_text("{}")
    with pytest.raises(ValueError, match="reviewed"):
        sft_dataset.rebuild()
    assert path.read_text() == "{}"
