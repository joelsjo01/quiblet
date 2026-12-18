import hashlib
from io import BytesIO

import pytest

from quiblet.cases import read_json, write_json
from tools import fetch_specialization as fetcher


def _spec(data):
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


@pytest.fixture
def offline(tmp_path, monkeypatch):
    paths = tmp_path / "models", tmp_path / "corpus" / "train.json"
    pins = {}
    responses = {fetcher.SQUAD_URL: b"dataset"}
    for role in ("original", "updated"):
        files = {"config.json": b"{}", "model.safetensors": role.encode()}
        source = f"author/{role}"
        revision = hashlib.sha1(role.encode()).hexdigest()
        pins[role] = {"source": source, "revision": revision, "files": {k: _spec(v) for k, v in files.items()}}
        for name, data in files.items():
            responses[f"https://huggingface.co/{source}/resolve/{revision}/{name}"] = data
    manifest = tmp_path / "pins.json"
    write_json(manifest, pins)
    monkeypatch.setattr(fetcher, "MANIFEST", manifest)
    monkeypatch.setattr(fetcher, "SQUAD", _spec(b"dataset"))
    monkeypatch.setattr(fetcher, "urlopen", lambda url, *, timeout: BytesIO(responses.pop(url)))
    return paths, responses


def test_pinned_retrieval_and_offline_reuse(offline):
    paths, responses = offline
    models, squad = paths
    fetcher.fetch(*paths)
    assert not responses
    fetcher.fetch(*paths)  # A second network request would fail.
    for role, pin in read_json(fetcher.MANIFEST).items():
        assert read_json(models / role / "quiblet-download.json") == pin
        assert (models / role / "model.safetensors").read_bytes() == role.encode()
    assert squad.read_bytes() == b"dataset"
    squad.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="pinned content"):
        fetcher.fetch(*paths)
    assert squad.read_bytes() == b"corrupt"


@pytest.mark.parametrize("bad_data", [b"", b"corrupt", b"oversized"])
def test_failed_download_preserves_completed_checkpoint(offline, bad_data):
    paths, responses = offline
    models, squad = paths
    url = next(k for k in responses if "/updated/" in k and k.endswith(".safetensors"))
    responses[url] = bad_data
    with pytest.raises(ValueError, match="Download"):
        fetcher.fetch(*paths)
    assert list(models.iterdir()) == [models / "original"]
    assert not squad.exists()


def test_existing_checkpoints_are_never_modified(offline):
    paths, _ = offline
    models, _ = paths
    fetcher.fetch(*paths)
    target = models / "updated"
    weights = target / "model.safetensors"
    weights.write_bytes(b"altered")
    with pytest.raises(ValueError, match="pinned content"):
        fetcher.fetch(*paths)
    assert weights.read_bytes() == b"altered"
    with pytest.raises(ValueError, match="separate"):
        fetcher.fetch(models, target / "extra")
    assert not (target / "extra").exists()
    extra = target / "unrelated"
    extra.write_bytes(b"preserve")
    with pytest.raises(ValueError, match="Refusing"):
        fetcher.fetch(*paths)
    assert extra.read_bytes() == b"preserve"
