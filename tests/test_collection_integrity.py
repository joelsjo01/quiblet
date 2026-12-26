"""Verify local checkpoint staging and discovery boundaries before inference."""

import pytest

from quiblet.cases import digest, write_json
from tools import diversity_pilot, expansion_pilot, fetch_specialization as fetch


@pytest.mark.parametrize("name", ["same", "Same"])
def test_checkpoint_collision_detected_before_retrieval(tmp_path, monkeypatch, name):
    pins = dict(original=dict(source="one/same"), updated=dict(source=f"two/{name}"))
    monkeypatch.setattr(fetch, "_checkpoint", lambda *_: pytest.fail("download attempted"))
    with pytest.raises(ValueError, match="distinct"):
        fetch._fetch_models(tmp_path / "models", tmp_path / "data", pins)


@pytest.mark.parametrize("name", ["../outside", "quiblet-download.json", "MODEL.bin"])
def test_invalid_checkpoint_manifest_checked_before_first_file(tmp_path, monkeypatch, name):
    pin = dict(source="one/model", revision="123", files={"model.bin": {}, name: {}})
    monkeypatch.setattr(fetch, "_download", lambda *_: pytest.fail("download attempted"))
    with pytest.raises(ValueError, match="manifest"):
        fetch._checkpoint(tmp_path / "model", pin)


@pytest.mark.parametrize("count", [0, 25, 217, True])
def test_discovery_cannot_expand_into_qualification(tmp_path, count):
    with pytest.raises(ValueError, match="discovery block"):
        expansion_pilot.pilot("probe", tmp_path / "run", {}, count=count)
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("default, expected", [({}, [2, 1]), ({"eos_token_id": 1}, 1)])
def test_staging_supplies_missing_screen_default_without_rewriting_downloads(tmp_path, default, expected):
    write_json(tmp_path / "config.json", default)
    write_json(tmp_path / "generation_config.json", {"eos_token_id": [2, 1]})
    before = digest(tmp_path / "config.json")
    staged = fetch.staging_config(tmp_path)
    assert staged["eos_token_id"] == expected
    assert fetch.generation_stop(tmp_path, staged) == [2, 1]
    assert digest(tmp_path / "config.json") == before


def test_discovery_matches_generation_stops_without_a_model_default(tmp_path, monkeypatch):
    from transformers import AutoTokenizer

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda p, local_files_only: p)
    models = {k: tmp_path / k for k in diversity_pilot.ROLES}

    def endpoint(path, stops):
        write_json(path / "config.json", {})
        write_json(path / "generation_config.json", {"eos_token_id": stops})
        files = {
            p.name: dict(bytes=p.stat().st_size, sha256=digest(p))
            for p in path.iterdir()
            if p.name != fetch.RECEIPT
        }
        write_json(path / fetch.RECEIPT, dict(files=files))

    endpoint(models["original"], [2, 3])
    endpoint(models["updated"], [3, 2])
    assert diversity_pilot.endpoints(models)[0] == [2, 3]
    with pytest.raises(ValueError, match="distinct"):
        diversity_pilot.endpoints(dict.fromkeys(models, models["original"]))
    for stop in (None, True, [], [-1], [2, 2], [4]):
        endpoint(models["updated"], stop)
        with pytest.raises(ValueError, match="generation stops"):
            diversity_pilot.endpoints(models)
