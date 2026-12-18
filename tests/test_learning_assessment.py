"""Verify percentages against direct paired counts and an actual generative repair."""
from functools import partial
from pathlib import Path
import platform

import pytest
from transformers import AutoTokenizer

from learning_fixture import REPAIR, scripted_episode, training_plan
from test_causal_evaluation import suite_data
from test_solo import call, generate
from quiblet import investigator, overnight, team_investigator
from quiblet.cases import read_json, write_json
from quiblet.learning.assessment import assess_attempt, score_outcomes
from quiblet.learning.cases import get_case


def grades(recovered=24, gains_kept=24, stable_losses=0):
    return [{"id": f"{kind}-{i}", "family": f"{kind}-{i}", "behavior": kind,
             "reference": kind != "gain", "updated": kind != "regression",
             "proposed": {"gain": i < gains_kept, "regression": i < recovered, "guard": i >= stable_losses}[kind]}
            for kind in ("regression", "gain", "guard") for i in range(24)]


def rules():
    contract = suite_data()["contract"]
    contract["behaviors"]["guard"] = {**contract["behaviors"]["regression"], "role": "guard", "min_recovery": 0.}
    return contract


def test_outcome_controls_and_ambiguous_measurements():
    def score(data):
        return score_outcomes(data, rules(), max_stable_damage=0.)
    assert score(grades())["reward"] == 1.
    assert score(grades())["success"]
    assert score(grades(recovered=0))["reward"] == 0.
    assert score(grades(gains_kept=0))["reward"] == 0.
    assert score(grades(stable_losses=1))["reward"] == 0.
    assert score(grades(recovered=12))["reward"] == .75
    assert score(grades(recovered=1))["reward"] == 1 / 48
    assert not score(grades(recovered=1))["success"]
    assert score(grades()[:48])["reward"] is None
    outcome = score(grades(stable_losses=2, gains_kept=22))
    assert outcome["families"]["damaged"] == 2
    assert outcome["families"]["newly_wrong"] == 4
    rows = grades()
    rows.append({**rows[1], "id": "variant", "proposed": False})
    assert score(rows)["families"]["recovered"] == 23
    assert score(rows)["items"]["recovered"] == 24
    rows.append(rows[1])
    with pytest.raises(ValueError, match="duplicate"):
        score(rows)
    with pytest.raises(ValueError):
        score_outcomes(grades(), rules(), max_stable_damage=float("nan"))


def test_continuous_guards_and_critical_loss_cannot_be_bought_by_recovery():
    contract = rules()
    contract["behaviors"]["guard"]["max_loss"] = 1.
    rows = grades(stable_losses=1)
    assert score_outcomes(rows, contract, max_stable_damage=1.)["reward"] == (1 + 23 / 24) / 2
    rows[-24]["critical"] = True
    assert score_outcomes(rows, contract, max_stable_damage=1.)["reward"] == 0.
    contract["behaviors"]["translation"] = {"role": "guard", "metric": "chrf", "max_drop": .05}
    data = grades() + [{"behavior": "translation", "id": "a", "family": "translation", "metric": "chrf",
                        "reference": .8, "updated": .9, "proposed": .8}]
    result = score_outcomes(data, contract, max_stable_damage=0.)
    assert result["checks"]["translation/guard"] == "fail"
    assert result["reward"] == 0.


def test_guard_recovery_cannot_outweigh_the_declared_repair():
    # A large guard can have more tolerated losses than all declared losses.
    contract = rules()
    contract["behaviors"]["guard"]["max_loss"] = .1

    def score(fix):
        rows = grades(recovered=24 if fix == "regression" else 0)[:48]
        for i in range(530):
            rows.append({"id": str(i), "family": str(i), "behavior": "guard", "reference": True,
                         "updated": i < 500, "proposed": i < 500 or fix == "guard"})
        return score_outcomes(rows, contract, max_stable_damage=0.)

    guard, repair = score("guard"), score("regression")
    assert guard["families"]["R"] == 30 / 54 > 24 / 54 == repair["families"]["R"]
    assert guard["reward"] == 0. and not guard["success"]
    assert repair["reward"] == 1. and repair["success"]
    assert repair["objective"] == {
        "formula": "R_regression * G_gain * (1 - D_all)", "utility": 1.,
        "lost": 24, "recovered": 24, "R": 1., "gains": 24, "retained": 24, "G": 1.,
        "stable": 500, "damaged": 0, "D": 0.,
    }


def test_objective_pools_declared_families_once_and_counts_damage_everywhere():
    contract = rules()
    behaviors = contract["behaviors"]
    rows = grades()
    for role in ("gain", "regression"):
        behaviors[role + "_b"] = behaviors[role].copy()
        behaviors[role]["max_loss"] = 1.
        if role == "gain":
            behaviors[role + "_b"]["max_loss"] = 1.
        # A family spans two related tasks. Both variants must pass.
        rows.append({**next(r for r in rows if r["behavior"] == role),
                     "id": role + "-variant", "behavior": role + "_b", "proposed": False})
        rows.extend({"id": role + str(i), "family": role + str(i), "behavior": role + "_b",
                     "reference": role == "regression", "updated": role == "gain", "proposed": True}
                    for i in range(24))
        rows.append({"id": role + "-stable", "family": role + "-stable", "behavior": role,
                     "reference": True, "updated": True, "proposed": False})
    # An incidental gain in a guard cannot dilute loss of a declared gain.
    rows.append({"id": "extra", "family": "extra", "behavior": "guard",
                 "reference": False, "updated": True, "proposed": True})
    score = score_outcomes(rows, contract, max_stable_damage=.1)
    assert score["objective"]["R"] == score["objective"]["G"] == 47 / 48
    assert score["objective"]["D"] == 2 / 26
    assert score["families"]["G"] == 48 / 49
    assert score["objective"]["utility"] == pytest.approx((47 / 48) ** 2 * (1 - 2 / 26))
    assert score["reward"] == pytest.approx((1 + score["objective"]["utility"]) / 2)


@pytest.mark.parametrize(("missing", "component"), [("regression", "R"), ("gain", "G"), ("guard", "D")])
def test_missing_declared_evidence_is_inconclusive(missing, component):
    rows = [r for r in grades() if r["behavior"] != missing]
    if missing != "guard":
        rows.append({"id": "extra", "family": "extra", "behavior": "guard",
                     "reference": missing == "regression", "updated": missing == "gain", "proposed": True})
    score = score_outcomes(rows, rules(), max_stable_damage=0.)
    assert score["objective"][component] is None
    assert score["status"] == "inconclusive" and score["reward"] is None


def run_fixture(tmp_path, monkeypatch, actions):
    case = get_case(training_plan(tmp_path), "fixture")
    model = tmp_path / "investigator"
    write_json(model / "quiblet-manifest.json", {})
    tok = AutoTokenizer.from_pretrained(Path(case["directory"]) / "bundle/reference", local_files_only=True)
    tok.chat_template = "{{ tools | tojson }} {{ messages | tojson }}"
    tok.save_pretrained(model)
    session = tmp_path / "session"
    monkeypatch.setattr(investigator, "generate", partial(generate, responses=iter(actions)))
    record = team_investigator.run_team(overnight.COLD_CONFIG, model, Path(case["directory"]), session)
    return session, case, record


def test_benchmark_rejection_is_correctable_but_worker_outage_invalidates_attempt(tmp_path, monkeypatch):
    from quiblet.learning import branches
    from quiblet.learning.rollout import Episode

    session, case, record = run_fixture(tmp_path, monkeypatch, [
        call("write", path="bad.safetensors", content="Malformed"),
        call("benchmark", patch="workspace:bad.safetensors"),
        call("benchmark", patch="missing.safetensors"), call("stop", reason="No repair")])
    folder = session / "benchmarks/1"
    assert read_json(folder / "error.json")["invalid_input"]
    assert record["turns"][1]["observations"][0]["type"] == "action_error"
    assert not (session / "benchmarks/2").exists()
    result = assess_attempt(session, case, tmp_path / "grade")
    assert result["status"] == "failed" and result["reward"] == 0.

    # An error observation alone is insufficient to identify a student mistake.
    path = folder / "result.process.json"
    write_json(path, {**read_json(path), "status": "monitor_failed"})
    episode = Episode.__new__(Episode)
    episode.record = record
    with pytest.raises(RuntimeError, match="Public benchmark worker"):
        episode.after_turn()
    with pytest.raises(RuntimeError, match="Public benchmark worker"):
        branches.seal(session)
    invalid = assess_attempt(session, case, tmp_path / "invalid")
    assert invalid["status"] == "infra_error" and invalid["reward"] is None
    assert "Public benchmark worker" in invalid["reason"] and not invalid["eligible_for_rl"]


@pytest.mark.skipif(platform.system() != "Darwin", reason="Production execution sandbox needs macOS")
def test_real_private_grade_and_session_integrity(tmp_path, monkeypatch):
    session, case, record = run_fixture(tmp_path, monkeypatch, [
        call("write", path="repair.py", content=REPAIR),
        call("test", strategy="repair.py", limit=2), call("finish", test=0)])
    out = tmp_path / "grade"
    result = assess_attempt(session / "session.json", case, out)
    assert result["status"] == "graded", result
    assert result["success"] and result["replayed"] and result["reward"] == 1.
    assert result["families"]["recovered"] == result["families"]["retained"] == 24
    assert all(r["id"].startswith("independent") for r in read_json(out / "evidence.json")["rows"])
    assert read_json(out / "assessment.json") == result
    (Path(record["selection"]["snapshot"]) / "repair.py").write_text("raise ValueError()")
    changed = assess_attempt(session, case, tmp_path / "tampered")
    assert changed["status"] == "infra_error" and changed["reward"] is None
    assert not changed["eligible_for_rl"]


def test_teacher_or_operator_prefix_is_never_an_unaided_start():
    from quiblet.learning.assessment import _attribution
    policy = {"sha256": "1" * 64}
    meta = {"actor": "student", "policy": policy, "capture": True, "arm_seed": 1, "start_turn": 1, "state": "2" * 64}
    call = {"learning": {"policy": policy, "capture": True}}
    record = {"learning": meta, "generations": [call, call], "interruptions": []}
    assert _attribution(record)["student_only"]
    for field in ({"generations": [{"teacher": {}}, call]}, {"interruptions": [{"reason": "host_interrupt"}]},
                  {"learning": {**meta, "actor": "teacher"}}):
        provenance = _attribution({**record, **field})
        assert provenance["assisted"] and not provenance["student_only"]
    for field in ({"generations": [call]}, {"generations": [call, {}]},
                  {"learning": {**meta, "policy": {"sha256": "3" * 64}}}):
        assert not _attribution({**record, **field})["student_only"]


def test_family_count_not_variant_count_decides_qualification():
    rows = grades()
    for r in rows:
        if r["behavior"] == "gain":
            r["family"] = "one-source"
    score = score_outcomes(rows, rules(), max_stable_damage=0.)
    assert score["status"] == "inconclusive" and score["reward"] is None
    assert score["families"]["gains"] == 1 and score["items"]["gains"] == 24
    rows[0]["family"] = "one-source"
    with pytest.raises(ValueError, match="family"):
        score_outcomes(rows, rules(), max_stable_damage=0.)


@pytest.mark.parametrize("changed", ["registration", "evidence", "neither"])
def test_independent_worker_report_is_bound_to_registration_and_evidence(tmp_path, monkeypatch, changed):
    from quiblet import research_investigator
    from quiblet.cases import digest
    from quiblet.learning.assessment import _check_weights

    def worker(command, report, *, control):
        registration, checksum = command[-2:]
        evidence = tmp_path / "evidence.json"
        write_json(evidence, {"rows": [1]})
        write_json(report, {"measurement_sha256": checksum, "evidence_sha256": digest(evidence), "reward": 1.})
        if changed != "neither":
            write_json(registration if changed == "registration" else evidence, {})
        return {"status": "ok"}

    monkeypatch.setattr(research_investigator, "controlled_process", worker)
    patch = tmp_path / "patch.safetensors"
    patch.write_bytes(b"fixture")
    if changed == "neither":
        assert _check_weights({}, patch, tmp_path, None)["reward"] == 1.
    else:
        with pytest.raises(ValueError, match="measurement or evidence changed"):
            _check_weights({}, patch, tmp_path, None)


@pytest.mark.skipif(platform.system() != "Darwin", reason="Production execution sandbox needs macOS")
def test_stopping_does_not_count_as_submitting_unchanged_weights(tmp_path, monkeypatch):
    case = get_case(training_plan(tmp_path), "fixture")
    session, _ = scripted_episode(tmp_path, monkeypatch, case, [call("stop", reason="No repair")])
    result = assess_attempt(session, case, tmp_path / "grade")
    assert result["status"] == "failed" and result["reason"] == "model_stop"
    assert result["actor"] == "student" and result["student_only"]
    assert result["reward"] == 0. and not result["submitted"] and not result["eligible_for_rl"]
