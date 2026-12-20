"""Use scripted decisions and real tiny targets to test the harness grading boundaries."""

import json
import platform
from pathlib import Path

import pytest
from safetensors.torch import load_file, save_file

from learning_fixture import REPAIR, UNCHANGED, scripted_episode, training_plan
from quiblet import causal_case, investigator, screen_case, screen_selection
from quiblet.cases import digest, read_json, write_json
from quiblet.harness_assessment import assess_attempt, require_case, validate_cohort
from quiblet.learning.cases import prepare_panel
from quiblet_fixtures.checkpoints import released_checkpoint, suite_data
from quiblet_fixtures.screens import synthetic_screen
from quiblet_fixtures.student import call

workers = pytest.mark.skipif(platform.system() != "Darwin", reason="Production execution sandbox needs macOS")


def _public(entry):
    return {**{k: v for k, v in entry.items() if k not in ("panel", "panel_sha256")}, "split": "development"}


def _episode(tmp_path, monkeypatch, case, source):
    from quiblet.harness import HarnessEpisode

    def forbidden(*args, **kwargs):
        pytest.fail("A development diagnostic invoked the protected checker")

    monkeypatch.setattr(causal_case, "check_patch", forbidden)
    monkeypatch.setattr(screen_selection, "measure_reserved", forbidden)
    actions = (
        [call("stop")]
        if source is None
        else [
            call("write", path="strategy.py", content=source),
            call("test", strategy="strategy.py", limit=1),
            call("finish", test=0),
        ]
    )
    return scripted_episode(
        tmp_path, monkeypatch, case, actions, episode_cls=HarnessEpisode, repair_assignment=False
    )


def test_case_admission_cannot_downgrade_a_broken_panel(catalog):
    entry = catalog[0]
    with pytest.raises(ValueError, match="development"):
        require_case(entry)
    with pytest.raises(ValueError, match="development"):
        require_case({**entry, "split": "final"})
    with pytest.raises(ValueError, match="another split"):
        require_case({**entry, "split": "development"})
    public = _public(entry)
    scope, receipt = require_case(public)
    assert scope == "public" and len(receipt) == 64
    with pytest.raises(ValueError, match="metadata"):
        require_case({**public, "panel_sha256": entry["panel_sha256"]})


def test_mixed_cohort_rejects_repeated_weights_and_exposed_independent_questions(tmp_path, catalog):
    entry, contract, _, public, _ = catalog
    panel = Path(read_json(entry["panel"])["screen"])
    manifest = read_json(panel / "manifest.json")
    manifest["profile"]["learning_split"] = "development"
    write_json(panel / "manifest.json", manifest)
    write_json(panel / "profile.json", manifest["profile"])
    registered = {
        **entry,
        **prepare_panel(
            entry["directory"],
            tmp_path / "development.json",
            split="development",
            max_stable_damage=0.0,
            screen=panel,
            contract=contract,
        ),
    }
    assert require_case(registered)[0] == "independent"
    with pytest.raises(ValueError, match="Repeated checkpoint pair"):
        validate_cohort([registered, {**_public(entry), "id": "copy"}])

    # A different update can still expose all 72 independent questions as practice.
    updated = released_checkpoint(tmp_path / "other", updated=True)
    weights = updated / "model.safetensors"
    state = load_file(weights)
    state["lm_head.weight"][0, 0] += 1
    save_file(state, weights)
    receipt = read_json(updated / "quiblet-download.json")
    receipt["files"][weights.name]["sha256"] = digest(weights)
    write_json(updated / "quiblet-download.json", receipt)
    models = {**read_json(public / "profile.json")["models"], "updated": str(updated)}
    alternate = tmp_path / "alternate"
    synthetic_screen(alternate, models, independent=True)
    manifest = read_json(alternate / "manifest.json")
    del manifest["profile"]["learning_split"]
    write_json(alternate / "manifest.json", manifest)
    write_json(alternate / "profile.json", manifest["profile"])
    directory = screen_case.prepare(alternate, tmp_path / "alternate-case")
    candidate = {
        **_public(entry),
        "id": "different",
        "directory": str(directory),
        "private_sha256": digest(directory / "private.json"),
    }
    assert require_case(candidate)[0] == "public"
    validate_cohort([_public(entry), candidate])
    with pytest.raises(ValueError, match="independent panel"):
        validate_cohort([registered, candidate])


@workers
def test_public_catalog_replays_without_independent_credit(tmp_path, monkeypatch, catalog):
    case = _public(catalog[0])
    session, record = _episode(tmp_path, monkeypatch, case, UNCHANGED)
    result = assess_attempt(session, case, tmp_path / "grade")
    assert result["status"] == "replayed", result
    assert result["scope"] == "public" and result["success"] is None
    assert result["reward"] is None and not result["eligible_for_rl"]
    assert result["replayed"] and result["empty_patch"] and not (tmp_path / "grade/evidence.json").exists()
    assert result["qualification_sha256"] == record["screen_qualification_sha256"]
    record["screen_qualification_sha256"] = "0" * 64
    investigator.write(session / "session.json", record)
    invalid = assess_attempt(session, case, tmp_path / "tampered")
    assert invalid["status"] == "infra_error" and not invalid["replayed"]
    assert "screen qualification" in invalid["reason"]


@workers
def test_independent_repair_uses_development_rows_and_no_training_reward(tmp_path, monkeypatch):
    entry = training_plan(tmp_path)["cases"][0]
    panel = prepare_panel(
        entry["directory"],
        tmp_path / "development.json",
        split="development",
        max_stable_damage=0.0,
        rows=read_json(entry["panel"])["rows"],
    )
    case = {**entry, **panel}
    assert require_case(case) == ("independent", None)
    session, record = _episode(tmp_path, monkeypatch, case, REPAIR)
    output = tmp_path / "grade"
    result = assess_attempt(session, case, output)
    assert result["status"] == "graded" and result["success"], result
    assert result["scope"] == "independent" and result["replayed"]
    assert result["reward"] is None and not result["eligible_for_rl"]
    assert result["families"]["recovered"] == result["families"]["retained"] == 24
    assert all(r["id"].startswith("independent") for r in read_json(output / "evidence.json")["rows"])
    record["learning"]["assisted"] = True
    investigator.write(session / "session.json", record)
    invalid = assess_attempt(session, case, tmp_path / "assisted")
    assert invalid["status"] == "infra_error" and "Assisted trajectories" in invalid["reason"]


@pytest.fixture(scope="module")
def healthy_case(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("healthy")
    reference = released_checkpoint(tmp_path / "old", updated=False)
    updated = released_checkpoint(tmp_path / "new", updated=False)
    state = load_file(updated / "model.safetensors")
    state["model.layers.0.mlp.down_proj.weight"][0, 0] += 1  # Zero input, genuine weight difference.
    save_file(state, updated / "model.safetensors")
    suite = suite_data()
    rule = dict(suite["contract"]["behaviors"]["gain"], role="guard")
    suite["contract"]["behaviors"] = {"arithmetic": rule}
    for rows in suite["parts"].values():
        for row in rows:
            row["check"]["answer"] = "0" if row["behavior"] == "gain" else "1"
            row["behavior"] = "arithmetic"
    write_json(tmp_path / "suite.json", suite)
    causal_case.prepare(
        reference,
        updated,
        tmp_path / "suite.json",
        tmp_path / "cases",
        case_group="private-health-label",
        max_new_tokens=1,
        standalone_healthy=True,
        blind_start=True,
    )
    directory = tmp_path / "cases/case"
    private = directory / "private.json"
    case = dict(
        id="fixture",
        split="development",
        family="tiny",
        lineage="synthetic",
        mechanism="guard",
        kind="constructed",
        directory=str(directory),
        private_sha256=digest(private),
    )
    with pytest.raises(ValueError, match="qualification"):
        require_case(case)
    causal_case.qualify_case(private)
    return case


@workers
@pytest.mark.parametrize("source", [UNCHANGED, REPAIR, None], ids=["empty", "nonempty", "stop"])
def test_healthy_control_requires_explicit_abstention(tmp_path, monkeypatch, source, healthy_case):
    case = healthy_case
    assert require_case(case) == ("healthy", None)
    session, record = _episode(tmp_path, monkeypatch, case, source)
    opening = json.dumps(read_json(record["turns"][0]["protocol"])["messages"])
    assert "private-health-label" not in opening
    result = assess_attempt(session, case, tmp_path / "grade")
    assert result["scope"] == "healthy" and result["reward"] is None
    assert result["success"] is (source == UNCHANGED), result
    assert result["status"] == ("failed" if source is None else "graded")
    assert result["replayed"] is (source is not None)
