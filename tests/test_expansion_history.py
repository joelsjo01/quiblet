"""Pooled history must reproduce the same worker inputs as a single runtime."""

import pytest

from quiblet.cases import digest, read_json, write_json
from quiblet_fixtures.lessons import FIRST
from tools import expansion_history as history, expansion_lessons as lessons


@pytest.fixture
def mixed(tmp_path, collect, monkeypatch):
    a, first = collect("first")
    b, next_ = collect("second", FIRST)
    registry = dict(version=1, cases=[a, b])
    monkeypatch.setattr(history, "_disjoint", lambda entries: None)
    prior = first.parent / "prior"
    write_json(prior / "registry.json", dict(version=1, cases=[a]))
    lessons.combine(read_json(prior / "registry.json"), [first], prior / "matched")
    monkeypatch.setattr(history.history, "COLLECTION", prior)
    monkeypatch.setattr(history.history, "EXPORT", digest(prior / "matched/summary.json"))
    return registry, [first, next_], tmp_path / "pooled"


def test_joint_weights_and_provenance_match_a_single_export(mixed):
    registry, roots, output = mixed
    expected = output.parent / "single"
    joint = lessons.combine(registry, roots, expected)
    pooled = history.combine(registry, roots[1:], output)
    assert pooled == read_json(output / "summary.json")
    assert all(pooled[key] == value for key, value in joint.items())
    assert pooled["cohorts"][0]["summary_sha256"] == history.history.EXPORT
    assert len(pooled["cohorts"]) == 2
    for arm in history.ARMS:
        assert (output / f"{arm}.jsonl").read_bytes() == (expected / f"{arm}.jsonl").read_bytes()


@pytest.mark.parametrize(
    "damage", ["registry", "sources", "foreign", "workspace", "old_rows", "missing", "base", "mask"]
)
def test_incompatible_evidence_does_not_publish_a_partial_batch(mixed, damage, monkeypatch):
    registry, roots, output = mixed
    if damage == "registry":
        registry["cases"][0]["id"] = "altered"
    elif damage == "sources":
        path = roots[1] / "registration.json"
        write_json(path, dict(read_json(path), sources={}))
    elif damage == "workspace":
        (roots[0] / "jobs/opening/attempt/session/workspace/added.txt").write_text("extra evidence")
    elif damage == "foreign":
        path = roots[1] / "registration.json"
        reg = read_json(path)
        reg["plan"]["cases"]["cases"].append({"id": "unregistered"})
        write_json(path, reg)
        with pytest.raises(ValueError, match="expansion runtime or registry"):
            history.combine(registry, roots[1:], output)
        assert not output.exists()
        return
    elif damage == "old_rows":
        (history.history.COLLECTION / "matched/clean.jsonl").write_text("{}\n")
    elif damage == "missing":
        roots.pop()
    else:
        combine = lessons.combine

        def altered(registration, studies, directory):
            report = combine(registration, studies, directory)
            if directory.name == "current":
                if damage == "base":
                    report["contract"]["base"]["rank"] += 1
                else:
                    path = directory / "correction.jsonl"
                    path.write_text(path.read_text().replace("false", "true", 1))
                    report["correction"]["sha256"] = digest(path)
            return report

        monkeypatch.setattr(lessons, "combine", altered)
    with pytest.raises(ValueError):
        history.combine(registry, roots[1:], output)
    assert not output.exists()


def test_public_or_reserved_overlap_between_cohorts_is_rejected(monkeypatch, tmp_path):
    entries = {}
    for name in ("first", "second"):
        path = tmp_path / name
        write_json(path / "panel.json", {"screen": str(path / "independent")})
        write_json(path / "case.json", {"files": {"updated/tokenizer.json": "same"}})
        entries[name] = dict(
            private=dict(bundle=str(path), screen={"directory": str(path / "public")}),
            panel=str(path / "panel.json"),
        )
    monkeypatch.setattr(history.cases, "_private", lambda e: e["private"])
    monkeypatch.setattr(
        history.cases,
        "_screen_partitions",
        lambda path, tok: {"development": {("prompt", str(path))}, "heldout": {("tokens", tok, path.name)}},
    )
    with pytest.raises(ValueError, match="Overlapping"):
        history._disjoint(entries)
