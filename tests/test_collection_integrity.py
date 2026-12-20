"""Check that partial evidence cannot masquerade as an intact comparison or export."""

import pytest

from quiblet.cases import digest, write_json
from quiblet_fixtures.decisions import build, trial
from quiblet_fixtures.portfolio import data, pool
from tools import (
    decision_battery,
    diversity_pilot,
    diversity_portfolio as portfolio,
    expansion_pilot,
    fetch_specialization as fetch,
)


@pytest.mark.parametrize("change", ["missing", "duplicate", "target"])
def test_scoring_requires_two_real_orders(change):
    _, labels, _ = build(a=trial(7, 0.6, True), b=trial(8, 0.7, True))
    first, second = labels
    if change == "missing":
        del labels[second]
    elif change == "duplicate":
        labels[second] = labels[first]
    else:
        labels[second]["target"] = labels[first]["target"]
    predictions = {key: row["target"] for key, row in labels.items()}
    with pytest.raises(ValueError, match="order"):
        decision_battery.score(labels, predictions)


def test_case_variants_share_a_lineage_limit_and_cannot_vote_for_each_other():
    _, features = data(12)
    for i, row in enumerate(list(features.values())[:5]):
        row["lineage"] = "Same" if i % 2 else "same"
        row.update(shown=["blend", "contrast"], totals=[8, 6], damaged=[0, 0])
    with pytest.raises(ValueError, match="concentration"):
        portfolio.select(features)
    votes = portfolio.shortcuts(list(features.values())[:5])
    assert votes.get("method_vote_attempts", 0) == 0


@pytest.mark.parametrize("field", ["kind", "lineage", "family", "mechanism"])
def test_feature_descriptions_must_match_registered_case(tmp_path, field):
    source = tmp_path / "pool"
    registry, rows = pool(source)
    rows["train-00"][field] = "constructed" if field == "kind" else "new"
    with pytest.raises(ValueError, match="identities"):
        portfolio.export(source, tmp_path / "out", registry, rows)


def test_mismatched_labels_leave_no_partial_selection(tmp_path):
    source, output = tmp_path / "pool", tmp_path / "selected"
    registry, rows = pool(source, tamper=True)
    with pytest.raises(ValueError, match="actions differ"):
        portfolio.export(source, output, registry, rows)
    assert not output.exists()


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
