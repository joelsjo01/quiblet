"""Use an audited scripted student for the overnight schedule and context checks."""

import time

import pytest

from quiblet import harness, harness_plan, investigator as gen
from test_harness import pilot
from test_learning_screen import catalog
from tools import bonsai_night as night


def test_night_is_matched_and_identical_after_resume(pilot, monkeypatch):
    plan, root, calls = pilot
    case = plan["cases"][0]["directory"]
    primary, extra, replication = night.studies(case)
    autonomous = primary["autonomous"]
    assert sum(len(p["arms"]) * len(p["seeds"]) * p["wall_seconds"] for p in primary.values()) == 548 * 60
    assert [j["arm"] for j in harness.resolve(autonomous)["schedule"]] == [
        "workspace", "original", "medium", "eight", "original", "medium", "eight", "workspace"]
    assert [p["seeds"] for p in list(primary.values())[:4]] == [[121], [121], [232], [232]]
    assert list(extra) == ["runnable-343", "specified-343"]
    assert replication["replication"]["seeds"] == [343]
    # The fixture tokenizer otherwise ignores the effort setting entirely.
    template = harness_plan.MODEL / "chat_template.jinja"
    template.write_text("{{ reasoning_effort }}" + template.read_text())
    del primary["selection"]  # This tiny mock deliberately has no target inference worker.
    monkeypatch.setattr(night, "studies", lambda _: [primary, extra])
    night.prepare(case, root, time.time() + 10)
    (root / "PAUSE").touch()
    with pytest.raises(InterruptedError):
        night.run(root)
    (root / "PAUSE").unlink()
    night.run(root)
    assert len(calls) == 12 and calls[0] == calls[1] and calls[2] == calls[3]
    assert all(harness.status(root / name)["phase"] == "complete" for name in primary)
    assert all(harness.status(root / name)["phase"] == "ready" for name in extra)
    assert len({gen.read(root / name / "registration.json")["epoch"] for name in primary}) == 1
    night.run(root)
    assert len(calls) == 12
    path = root / "autonomous/registration.json"
    gen.write(path, dict(gen.read(path), epoch=2))
    with pytest.raises(ValueError, match="registered comparison"):
        night.run(root)


def test_wrong_or_missing_assisted_evidence_stops_the_study():
    plan = {"prefix": night.prefix("measured"), "max_turns": 3}
    totals = dict(gains=5, gains_kept=4, losses=6, recovered=3, updated_correct=15, newly_wrong=2)
    scores = {s: {"summary": {"totals": totals}} for s in ("fit", "verify")}
    counts = dict(gains_kept=[4, 5], recovered=[3, 6], stable_broken=[1, 10])
    tests, candidates = [], []
    for i, name in enumerate(("method.py", "alternative.py")):
        tests.append(dict(strategy=name, valid=True, patch_sha256=str(i), validation={"empty": False},
                          development={"scores": scores}))
        candidates.append(dict(test=i, strategy=name, valid=True, fit=counts, verify=counts))
    briefing = dict(turns_left=3, memory={"excerpt": plan["prefix"][-1]["note"]}, tested_candidates=candidates)
    night._validate_start(plan, {"tests": tests}, briefing, "compact")
    for changed in (dict(valid=False), dict(validation={"empty": True}), dict(patch_sha256="1"),
                    dict(public_limit_per_split=16)):
        with pytest.raises(ValueError, match="distinct"):
            night._validate_start(plan, {"tests": [dict(tests[0], **changed), tests[1]]}, briefing, "compact")
    counts["stable_broken"] = [2, 15]
    with pytest.raises(ValueError, match="measurements"):
        night._validate_start(plan, {"tests": tests}, briefing, "compact")
