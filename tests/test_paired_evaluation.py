"""Use real receipt formats and the independent checker without invoking a model."""

import numpy as np
import pytest
from safetensors.numpy import save_file

from quiblet.cases import digest, read_json, write_json
from quiblet.supervision import fingerprint
from quiblet_fixtures.evaluation import _attempt, _score
from quiblet_fixtures.outcomes import grades
from tools.paired_sft import evaluation as ev


def test_archived_controls_include_unselected_public_candidates(case):
    report = ev.verified_controls(case)
    arms = report["arms"]
    public = report["public_candidates"]
    assert [row["reference_fraction"] for row in public] == [0.0, 1.0, 0.25, 0.5, 0.75]
    assert public[2]["success"] and public[3]["success"]
    assert public[2]["objective"]["utility"] < public[3]["objective"]["utility"]
    assert not public[4]["success"]
    assert arms["blend"]["reference_fraction"] == 0.5
    assert {k: v["success"] for k, v in arms.items()} == {
        "unchanged": False,
        "rollback": False,
        "blend": True,
    }
    write_json(ev.CONTROLS / "candidate-4/public.json", {})
    with pytest.raises(ValueError, match="Public"):
        ev.verified_controls(case)


@pytest.mark.parametrize("fractions", [[0.1], [0.25, 0.25, 0.75], [0.5, 0.25, 0.75], [0.25, 0.5, True]])
def test_archived_candidates_must_match_registered_grid(case, fractions):
    registration = ev.CONTROLS / "registration.json"
    write_json(registration, dict(read_json(registration), fractions=fractions))
    with pytest.raises(ValueError, match="fractions"):
        ev.verified_controls(case)


@pytest.mark.parametrize("damage", ["order", "rank", "choice", "endpoint", "missing"])
def test_reconstruct_selection_even_with_rewritten_hashes(case, monkeypatch, damage):
    path = ev.CONTROLS / "selection.json"
    selection = read_json(path)
    if damage == "order":
        selection["public"][2]["index"] = 3
    elif damage == "rank":
        selection["public"][4]["rank"][1] = 0.5
    elif damage == "choice":
        selection["choices"]["blend"] = 2
    elif damage == "endpoint":
        selection["choices"]["unchanged"] = 1
    else:
        del selection["choices"]["rollback"]
    write_json(path, selection)
    controls = ev.CONTROLS / "controls.json"
    write_json(controls, dict(read_json(controls), selection_sha256=digest(path)))
    monkeypatch.setattr(ev, "CONTROLS_SHA256", digest(controls))
    with pytest.raises(ValueError, match=r"order|rank"):
        ev.verified_controls(case)


def test_recompute_independent_score_even_with_updated_digests(tmp_path, case):
    score = _score(tmp_path, case, "patch", grades())
    write_json(tmp_path / "evidence.json", {"rows": grades(recovered=0)})
    score["evidence_sha256"] = digest(tmp_path / "evidence.json")
    write_json(tmp_path / "score.json", score)
    with pytest.raises(ValueError, match="Independent score"):
        ev._measurement(case, tmp_path, score, "patch")


def _study(root, case, **options):
    plan = dict(cases=dict(cases=[case]), max_turns=12, wall_seconds=7200, config=dict(learning_offline=True))
    base = fingerprint("base")
    results = {name: dict(policy=dict(base=base, sha256=fingerprint(name))) for name in ("base", *ev.ARMS)}
    reg = dict(plan=plan, epoch=20, sources={"test": "test"}, base=results["base"]["policy"])
    write_json(root / "registration.json", reg)
    write_json(root / "config.json", plan["config"])
    scores = {
        name: _attempt(root, reg, case, name, result["policy"], **options) for name, result in results.items()
    }
    results["frozen"] = dict(aliases={}, grades={"base": scores["base"]})
    results["compare"] = dict(aliases={}, grades=scores, baseline="frozen")
    if not options.get("assisted"):
        results["compare"]["comparison"] = ev.compare_attempts(
            {k: [v] for k, v in scores.items()}, baseline="base"
        )
    return root, plan, results


def test_recompute_matched_progress_and_reject_changed_evidence(tmp_path, case):
    args = _study(tmp_path, case)
    arms = ev.verify_evaluation(*args)["arms"]
    assert arms["base"]["python_writes"] == 1 and arms["base"]["valid_tests"] == 0
    assert arms["base"]["successful_commands"] == 2 and arms["base"]["successful_script_runs"] == 1
    assert not arms["clean"]["submitted"] and not arms["clean"]["independent_success"]
    assert arms["correction"]["valid_tests"] == 1 and arms["correction"]["independent_success"]
    write_json(tmp_path / "jobs/compare/correction/grade/evidence.json", {})
    with pytest.raises(ValueError, match="Changed evidence"):
        ev.verify_evaluation(*args)


@pytest.mark.parametrize(
    "reason", ["replay_execution_failed", "invalid_replay_patch", "replay_weights_differ"]
)
def test_failed_replay_is_a_real_submission_without_success(tmp_path, case, reason):
    args = _study(tmp_path, case, failure=reason)
    arm = ev.verify_evaluation(*args)["arms"]["correction"]
    assert arm["submitted"] and not arm["replayed"] and not arm["independent_success"]
    assert arm["status"] == "failed" and arm["reason"] == reason


def test_changed_weights_with_updated_replay_hash_cannot_preserve_success(tmp_path, case):
    args = _study(tmp_path, case)
    output = tmp_path / "jobs/compare/correction/grade"
    patch = output / "replay/work/retry.safetensors"
    save_file({"w": np.array([3.0], dtype=np.float32)}, patch)
    report = output / "replay.json"
    write_json(report, dict(read_json(report), patch_sha256=digest(patch)))
    with pytest.raises(ValueError, match="replay outcome"):
        ev.verify_evaluation(*args)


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
def test_missing_replay_evidence_blocks_saved_success(tmp_path, case, path):
    args = _study(tmp_path, case)
    (tmp_path / "jobs/compare/correction/grade" / path).unlink()
    with pytest.raises(ValueError, match="replay evidence"):
        ev.verify_evaluation(*args)


@pytest.mark.parametrize("options", [dict(paid=0.01), dict(assisted=True)])
def test_invalid_frozen_start_blocks_training(tmp_path, case, options):
    with pytest.raises(ValueError, match="assisted"):
        ev.verify_frozen(*_study(tmp_path, case, **options))


def test_mismatched_sampling_seed_blocks_training(tmp_path, case):
    with pytest.raises(ValueError, match="workflow"):
        ev.verify_frozen(*_study(tmp_path, case, seed=502))


def test_non_python_entry_point_is_a_failed_submission(tmp_path, case):
    (tmp_path / "program").mkdir()
    session = dict(selection=dict(strategy="other", test=0, files={}), tests=[{}])
    grade = dict(replayed=False, reason="missing_python_strategy")
    ev._verify_replay(case, tmp_path, session, grade)
    with pytest.raises(ValueError, match="non-Python"):
        ev._verify_replay(case, tmp_path, session, dict(grade, replayed=True))


def test_alias_baseline_swap_and_edited_comparison(tmp_path, case):
    root, plan, results = _study(tmp_path, case)
    paired = results["compare"]
    for change in (dict(aliases={"clean": "correction"}), dict(baseline="other"), dict(comparison={})):
        with pytest.raises(ValueError):
            ev.verify_evaluation(root, plan, {**results, "compare": {**paired, **change}})
    write_json(root / "jobs/frozen/base/session/turn-000/prompt-tokens.json", [5, 4])
    with pytest.raises(ValueError, match="workflow"):
        ev.verify_frozen(root, plan, results)
