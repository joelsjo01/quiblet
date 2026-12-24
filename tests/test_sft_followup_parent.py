"""Use the paired pilot's tiny CPU queue to test the read-only handoff."""

import pytest

import test_paired_pilot
from quiblet.cases import digest, read_json, write_json
from quiblet.supervision import fingerprint
from tools.paired_sft import pilot
from tools.sft_followup import parent

paired_queue = test_paired_pilot.queue


@pytest.fixture
def sealed(paired_queue, monkeypatch):
    root, calls, spec = paired_queue
    report = pilot.run()
    calls.clear()
    release = root.parent / "release.sha256"
    expected = fingerprint(pilot._sources())
    release.write_text(expected + "\n")
    monkeypatch.setattr(pilot, "RELEASE", release)
    monkeypatch.setattr(parent, "RELEASE", expected)
    monkeypatch.setattr(parent, "REGISTRATION", digest(root / "registration.json"))
    updates = {arm: digest(root / "jobs" / arm / "result.json") for arm in parent.UPDATES}
    monkeypatch.setattr(parent, "UPDATES", updates)
    yield root, spec, report
    assert not calls


def test_verified_handoff_preserves_every_parent_file(sealed):
    root, spec, report = sealed

    def files():
        return {p: p.stat().st_mtime_ns for p in root.rglob("*")}

    before = files()
    assert parent.verify() == (spec, read_json(root / "study.json")["results"], report)
    assert files() == before


def test_pins_are_available_before_publication_but_training_is_blocked(sealed, monkeypatch):
    root, spec, _ = sealed
    (root / "report.json").unlink()
    assert parent.check_pins()["plan"] == spec
    monkeypatch.setattr(pilot, "preflight", lambda: pytest.fail("Incomplete pilot reached preflight"))
    with pytest.raises(ValueError, match="Incomplete"):
        parent.verify()
    assert not (root / "report.json").exists()


@pytest.mark.parametrize(
    "name", ["registration.json", "jobs/clean/result.json", "jobs/correction/result.json"]
)
def test_raw_pin_detects_reserialized_input(sealed, name):
    root, _, _ = sealed
    with (root / name).open("a") as out:
        out.write(" ")
    with pytest.raises(ValueError, match="Changed input"):
        parent.check_pins()


@pytest.mark.parametrize("target", ["report", "grade", "feature", "progress", "release"])
def test_recheck_published_evidence(sealed, target):
    root, _, report = sealed
    if target == "report":
        report["training"]["clean"]["fit"]["after"] = 0.01
        write_json(root / "report.json", report)
    elif target == "grade":
        write_json(root / "jobs/compare/correction/grade/assessment.json", {})
    elif target == "feature":
        (root / "jobs/clean/update/supervised-00000.safetensors").write_bytes(b"changed")
    elif target == "progress":
        write_json(root / "progress.json", {"current": "compare"})
    else:
        pilot.RELEASE.write_text("changed\n")
    with pytest.raises(ValueError):
        parent.verify()
