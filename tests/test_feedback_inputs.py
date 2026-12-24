"""The feedback screen must import the reviewed weights and the original control outcomes."""

from pathlib import Path

import pytest

from quiblet.cases import digest, read_json, write_json
from quiblet.learning import assessment
from quiblet.supervision import fingerprint
from quiblet_fixtures.outcomes import rules
from tools.feedback_screen import inputs


def test_correction_is_bound_to_the_actual_adapter(update, monkeypatch):
    root, job, result = update
    monkeypatch.setattr(inputs.pilot, "OUTPUT", root)
    adapter = root / "jobs/correction/update/adapter.safetensors"
    adapter.parent.mkdir(parents=True)
    Path(result["policy"]["adapter"]).rename(adapter)
    result["policy"]["adapter"] = str(adapter)
    assert inputs._policy(job["policy"], job, result) == result["policy"]
    adapter.write_bytes(b"other weights")
    with pytest.raises(ValueError, match="Changed input"):
        inputs._policy(job["policy"], job, result)


def test_controls_use_public_choice_and_independent_training_scores(case, monkeypatch):
    # Adapt the small development fixture to a training case with a real reward.
    case.update(id=inputs.CASE_IDS[0], split="train")
    root = Path(case["panel"]).parent / "controls"
    monkeypatch.setattr(inputs.cases, "require_screen_qualification", lambda entry: "qualification")
    registration = read_json(root / "registration.json")
    write_json(root / "registration.json", dict(registration, case=case))
    selection = read_json(root / "selection.json")
    report = read_json(root / "controls.json")
    for row in selection["public"]:
        public = root / f"candidate-{row['index']}/public.json"
        write_json(public, {"patch": {"sha256": row["patch_sha256"]}})
        row["public_sha256"] = digest(public)
    for method, i in selection["choices"].items():
        folder = root / f"candidate-{i}"
        spec = folder / "measurement.json"
        write_json(spec, dict(read_json(spec), case=case))
        rows = read_json(folder / "evidence.json")["rows"]
        result = report["results"][method]
        result.update(
            unchanged=i == 0,
            measurement_sha256=digest(spec),
            reward=assessment.score_outcomes(rows, rules(), max_stable_damage=0)["reward"],
        )
        write_json(folder / "score.json", {k: v for k, v in result.items() if k != "reference_fraction"})

    def seal():
        selection["case_sha256"] = report["case_sha256"] = fingerprint(case)
        write_json(root / "selection.json", selection)
        report.update(case_id=case["id"], split="train", selection_sha256=digest(root / "selection.json"))
        write_json(root / "controls.json", report)
        monkeypatch.setitem(inputs.CONTROLS, case["id"], digest(root / "controls.json"))

    seal()
    arms = inputs._controls(case)["arms"]
    assert arms["blend"]["reference_fraction"] == 0.5 and arms["blend"]["success"]
    assert not arms["rollback"]["success"] and not arms["unchanged"]["success"]

    selection["choices"]["blend"] = 4
    seal()
    with pytest.raises(ValueError, match="public ranking"):
        inputs._controls(case)
    selection["choices"]["blend"] = 3
    report["results"]["blend"]["success"] = False
    seal()
    with pytest.raises(ValueError, match="Independent score"):
        inputs._controls(case)
