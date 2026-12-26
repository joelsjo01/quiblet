"""Audit controls and submitted patches with real, independently scored training outcomes."""

import numpy as np
import pytest
from safetensors.numpy import save_file

from quiblet import research_investigator as flow
from quiblet.cases import digest, read_json, write_json
from quiblet.learning import assessment, comparison
from quiblet.research_case import validate_patch
from quiblet.supervision import fingerprint
from quiblet_fixtures.outcomes import grades, rules
from tools.edit_study import inputs


@pytest.fixture
def case(tmp_path):
    panel = tmp_path / "panel.json"
    write_json(panel, dict(contract=rules(), max_stable_damage=0.0))
    return dict(
        id=inputs.CASE_IDS[0],
        split="train",
        directory=str(tmp_path),
        panel=str(panel),
        panel_sha256=digest(panel),
    )


def _measurement(folder, case, patch_sha256, rows, *, unchanged=False):
    write_json(
        folder / "measurement.json",
        dict(case=case, patch=str(folder / "patch.safetensors"), patch_sha256=patch_sha256),
    )
    write_json(folder / "evidence.json", dict(rows=rows))
    score = assessment.score_outcomes(rows, rules(), max_stable_damage=0.0)
    score.update(
        unchanged=unchanged,
        measurement_sha256=digest(folder / "measurement.json"),
        evidence_sha256=digest(folder / "evidence.json"),
    )
    write_json(folder / "score.json", score)
    return score


def test_controls_use_public_choice_and_independent_training_scores(case, tmp_path, monkeypatch):
    root = tmp_path / "controls"
    monkeypatch.setattr(inputs.cases, "require_screen_qualification", lambda entry: "qualification")
    fractions = [0.25, 0.5, 0.75]
    write_json(
        root / "registration.json",
        dict(
            case=case,
            fractions=fractions,
            qualification_sha256="qualification",
            source_sha256=digest(comparison.__file__),
        ),
    )
    choices = dict(unchanged=0, rollback=1, blend=3)
    public = []
    results = {}
    for i, fraction in enumerate((0.0, 1.0, *fractions)):
        folder = root / f"candidate-{i}"
        write_json(folder / "public.json", {"patch": {"sha256": str(i)}})
        rows = grades(recovered=(0, 24, 12, 24, 24)[i], gains_kept=0 if i in (1, 4) else 24)
        outcome = assessment.score_outcomes(rows, rules(), max_stable_damage=0.0)
        public.append(
            dict(
                index=i,
                reference_fraction=fraction,
                patch_sha256=str(i),
                public_sha256=digest(folder / "public.json"),
                outcome=outcome,
                rank=list(comparison._rank(outcome, fraction)),
            )
        )
    for method, i in choices.items():
        rows = grades(recovered=0 if i == 0 else 24, gains_kept=0 if i == 1 else 24)
        score = _measurement(root / f"candidate-{i}", case, str(i), rows, unchanged=i == 0)
        results[method] = dict(score, reference_fraction=public[i]["reference_fraction"])

    def seal():
        pins = dict(case_sha256=fingerprint(case), qualification_sha256="qualification")
        write_json(root / "selection.json", dict(pins, public=public, choices=choices))
        report = dict(
            pins,
            case_id=case["id"],
            split="train",
            results=results,
            wall_seconds=10.0,
            selection_sha256=digest(root / "selection.json"),
        )
        write_json(root / "controls.json", report)
        monkeypatch.setitem(inputs.CONTROLS, case["id"], digest(root / "controls.json"))

    seal()
    arms = inputs._controls(case)["arms"]
    assert arms["blend"]["reference_fraction"] == 0.5 and arms["blend"]["success"]
    assert not arms["rollback"]["success"] and not arms["unchanged"]["success"]
    choices["blend"] = 4
    seal()
    with pytest.raises(ValueError, match="public ranking"):
        inputs._controls(case)
    choices["blend"] = 3
    results["blend"]["success"] = False
    seal()
    with pytest.raises(ValueError, match="Independent score"):
        inputs._controls(case)
    # Every candidate is part of the public grid, including losing ones.
    public[4]["rank"][1] = 0.99
    seal()
    with pytest.raises(ValueError, match="rank changed"):
        inputs._controls(case)


@pytest.fixture
def submission(tmp_path, case):
    output = tmp_path / "grade"
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "test.py").write_text("pass")
    weights = {"w": np.array([1.0], dtype=np.float32)}
    write_json(
        tmp_path / "bundle/case.json",
        dict(version=1, files={}, parameters={"w": dict(shape=[1], bytes=4, dtype="torch.float32")}),
    )
    patch = tmp_path / "patch.safetensors"
    save_file(weights, patch)
    validation = validate_patch(tmp_path / "bundle", patch)
    test = dict(
        valid=True,
        strategy="test.py",
        files=flow.tree_identity(snapshot),
        validation=validation,
        snapshot=str(snapshot),
        patch=str(patch),
        patch_sha256=digest(patch),
    )
    tests = [dict(valid=False), test]
    session = dict(tests=tests, selection=flow.select_test(tests, 1), termination="model_finish")
    (output / "program").mkdir(parents=True)
    (output / "program/test.py").write_text("pass")
    original = output / "patch.safetensors"
    original.write_bytes(patch.read_bytes())
    write_json(
        output / "freeze.json",
        dict(
            test=1,
            strategy="test.py",
            files=test["files"],
            patch=str(original),
            patch_sha256=digest(original),
            validation=validation,
        ),
    )
    execution = dict(status="ok", returncode=0)
    write_json(output / "replay/execution/execution.json", execution)
    retry = output / "replay/work/retry.safetensors"
    write_json(retry.parent / "_submission.json", dict(patch=retry.name))
    # Equal tensors must pass even when file hashes differ.
    save_file(weights, retry, metadata={"order": "different"})
    assert digest(retry) != digest(original)
    write_json(
        output / "replay.json", dict(execution=execution, patch=str(retry), patch_sha256=digest(retry))
    )
    score = _measurement(output, case, digest(original), grades())
    grade = dict(
        score, test=1, patch_sha256=digest(original), submitted=True, replayed=True, empty_patch=False
    )
    return case, output, session, grade


def test_recompute_independent_score_even_with_updated_digests(submission):
    inputs.verify_submission(*submission)
    case, output, session, grade = submission
    evidence = output / "evidence.json"
    write_json(evidence, dict(rows=grades(recovered=0)))
    grade["evidence_sha256"] = digest(evidence)
    write_json(
        output / "score.json", dict(read_json(output / "score.json"), evidence_sha256=digest(evidence))
    )
    with pytest.raises(ValueError, match="Independent score"):
        inputs.verify_submission(case, output, session, grade)


@pytest.mark.parametrize(
    "reason", ["replay_execution_failed", "invalid_replay_patch", "replay_weights_differ"]
)
def test_failed_replay_is_a_real_submission_without_success(submission, reason):
    _, output, _, grade = submission
    replay = read_json(output / "replay.json")
    patch = output / "replay/work/retry.safetensors"
    if reason == "replay_execution_failed":
        replay.update(patch=None, execution=dict(status="execution_error", returncode=1))
        write_json(output / "replay/execution/execution.json", replay["execution"])
    else:
        if reason == "invalid_replay_patch":
            patch.write_bytes(b"invalid")
        else:
            save_file({"w": np.array([3.0], dtype=np.float32)}, patch)
        replay["patch_sha256"] = digest(patch)
    write_json(output / "replay.json", replay)
    with pytest.raises(ValueError, match="replay outcome"):
        inputs.verify_submission(*submission)
    grade.update(replayed=False, reason=reason, status="failed", success=False, reward=0)
    inputs.verify_submission(*submission)


@pytest.mark.parametrize(
    "path",
    [
        "freeze.json",
        "replay.json",
        "program/test.py",
        "replay/execution/execution.json",
        "replay/work/retry.safetensors",
    ],
)
def test_missing_replay_evidence_blocks_saved_success(submission, path):
    (submission[1] / path).unlink()
    with pytest.raises(ValueError, match="replay evidence"):
        inputs.verify_submission(*submission)


def test_non_python_entry_point_is_a_failed_submission(tmp_path, case):
    (tmp_path / "program").mkdir()
    session = dict(selection=dict(strategy="other", test=0, files={}), tests=[{}])
    grade = dict(replayed=False, reason="missing_python_strategy")
    inputs.verify_replay(case, tmp_path, session, grade)
    with pytest.raises(ValueError, match="non-Python"):
        inputs.verify_replay(case, tmp_path, session, dict(grade, replayed=True))
