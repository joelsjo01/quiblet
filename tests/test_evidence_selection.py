"""Numerical and search-contract fixtures; no target models or held-out data."""

from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from quiblet import evidence_selection as evidence


def test_scaled_orthogonal_constraints_have_original_metric_optimum():
    a = np.array([[2., 0.], [0., .5]])
    solver = evidence.MinimumNormSolver(a)
    result = solver.solve([1, 0], [1., 2.])
    np.testing.assert_allclose(result["delta"], [1., 2.], atol=1e-7)
    np.testing.assert_allclose(result["dual"], [.5, 4.], atol=1e-7)
    assert result["solver"]["optimal"] and not result["solver"]["uncertain"]
    assert result["solver"]["objective"] == pytest.approx(2.5)


def test_reused_factorization_resets_each_candidate_and_ignores_inactive_rows():
    solver = evidence.MinimumNormSolver(np.array([[1., 0.], [-1., 0.], [0., 1.]]))
    first = solver.solve([0], [1.])
    opposite = solver.solve([1], [1.])
    repeated = solver.solve([0], [1.])
    np.testing.assert_allclose(first["delta"], [1., 0.], atol=1e-7)
    np.testing.assert_allclose(opposite["delta"], [-1., 0.], atol=1e-7)
    np.testing.assert_array_equal(first["delta"], repeated["delta"])
    assert first["solver"]["iterations"] == repeated["solver"]["iterations"]
    assert solver.solve_count == 3


@pytest.mark.parametrize("a,b", [([[1.], [-1.]], [1., 1.]), ([[0., 0.]], [1.])])
def test_infeasibility_requires_independent_original_coordinate_certificate(a, b):
    a, b = np.array(a), np.array(b)
    result = evidence.MinimumNormSolver(a).solve(list(range(len(a))), b)
    assert result["delta"] is None
    assert result["solver"]["status"] == "numerical_infeasibility_evidence"
    assert result["solver"]["numerical_certificate_valid"]
    assert not result["solver"]["infeasible_certified"] and result["solver"]["uncertain"]
    certificate = result["certificate"]
    assert np.all(certificate >= 0) and b @ certificate > 0
    np.testing.assert_allclose(a.T @ certificate, 0., atol=1e-8)


def test_approximate_or_negative_certificate_cannot_create_infeasibility_claim():
    report, _ = evidence.audit_certificate(np.array([[1.], [-1. + 1e-5]]), np.ones(2), np.ones(2), 1e-8)
    assert not report["valid"]
    report, _ = evidence.audit_certificate(np.array([[1.], [-1.]]), np.ones(2), np.array([-1., 2.]), 1e-8)
    assert not report["valid"]


def test_near_null_certificate_cannot_prove_unbounded_primal_infeasible(monkeypatch):
    a, b = np.array([[1., 0.], [-1., 1e-10]]), np.ones(2)
    witness = np.array([1., 2e10])
    assert np.all(a @ witness >= b)
    numerical, _ = evidence.audit_certificate(a, b, np.array([.5, .5]), 1e-8)
    assert numerical["valid"]  # A tolerance test alone cannot rule out the witness.
    engine = evidence.MinimumNormSolver(a)
    backend = SimpleNamespace(x=None, dual_inf_cert=np.array([.5, .5]),
        info=SimpleNamespace(iter=1, status="dual infeasible", rho_updates=0, run_time=0.))
    monkeypatch.setattr(engine.solver, "solve", lambda **kwargs: backend)
    fitted = engine.solve([0, 1], b)
    assert fitted["solver"]["status"] == "numerical_infeasibility_evidence"
    assert fitted["solver"]["numerical_certificate_valid"] and fitted["solver"]["uncertain"]
    assert not fitted["solver"]["infeasible_certified"]


def test_feasible_does_not_mean_minimum_norm():
    report = evidence.audit_solution(np.array([[1., 0.]]), np.array([1.]), np.array([2., 0.]), np.array([2.]), evidence.default_config())
    assert report["feasible"] and not report["optimal"]
    assert report["duality_gap"] > 0 and report["complementarity_residual"] > 0


def test_finite_exhaustion_preserves_uncertainty_instead_of_infeasibility():
    config = evidence.default_config()
    config["solver"].update(iteration_stages=[1], polishing=False)
    result = evidence.MinimumNormSolver(np.array([[1.]]), config).solve([0], [1.])
    assert result["solver"]["uncertain"] and not result["solver"]["infeasible_certified"]
    assert not result["solver"]["optimal"] and result["solver"]["iterations"] == 1


def test_feasible_at_limit_patch_is_retained_without_an_optimality_claim(monkeypatch):
    engine = evidence.MinimumNormSolver(np.array([[1.]]))
    result = SimpleNamespace(x=np.array([2.]), dual_inf_cert=None,
        info=SimpleNamespace(iter=1, status="maximum iterations reached", rho_updates=0, run_time=0.))
    monkeypatch.setattr(engine.solver, "solve", lambda **kwargs: result)
    fitted = engine.solve([0], [1.])
    assert fitted["solver"]["status"] == "feasible_not_optimal"
    assert fitted["solver"]["feasible"] and fitted["solver"]["uncertain"]
    np.testing.assert_array_equal(fitted["delta"], [2.])
    assert len(fitted["solver"]["stages"]) == 2


def test_invalid_backend_certificate_is_unresolved_not_certified(monkeypatch):
    engine = evidence.MinimumNormSolver(np.array([[1.]]))
    result = SimpleNamespace(x=None, dual_inf_cert=np.array([1.]),
        info=SimpleNamespace(iter=1, status="dual infeasible", rho_updates=0, run_time=0.))
    monkeypatch.setattr(engine.solver, "solve", lambda **kwargs: result)
    fitted = engine.solve([0], [1.])
    assert fitted["solver"]["status"] == "unresolved"
    assert fitted["solver"]["uncertain"] and not fitted["solver"]["infeasible_certified"]


def test_backend_error_is_a_costed_unresolved_attempt(monkeypatch):
    engine = evidence.MinimumNormSolver(np.array([[1.]]))
    def broken(**kwargs):
        raise RuntimeError("fixture solver fault")
    monkeypatch.setattr(engine.solver, "solve", broken)
    fitted = engine.solve([0], [1.])
    assert fitted["solver"]["status"] == "unresolved"
    assert "fixture solver fault" in fitted["solver"]["error"]
    assert fitted["solver"]["seconds"] >= 0 and engine.solve_count == 1


def test_zero_edit_is_optimal_for_already_satisfied_constraints():
    engine = evidence.MinimumNormSolver(np.array([[1.], [-1.]]))
    fitted = engine.solve([0, 1], [-1., -1.])
    np.testing.assert_allclose(fitted["delta"], 0., atol=1e-8)
    assert fitted["solver"]["optimal"]
    empty = engine.solve([], [])
    assert empty["solver"]["optimal"] and empty["solver"]["iterations"] == 0


@pytest.fixture
def search():
    a = np.array([[1., 0.], [1., .1], [1., -.1], [0., 1.], [-1., 1.5]])
    original = np.array([-1., 1.])
    groups = {"semantic": [0, 1, 3], "single-alias": [2], "no-regressions": [3, 4]}
    callbacks = []
    result = evidence.search_evidence(a, original, [0, 1, 2], [3, 4], correction_groups=groups,
                                      on_candidate=lambda candidate: callbacks.append(candidate["id"]))
    return a, original, result, callbacks


def test_same_deduplicated_correction_portfolio_is_available_to_four_arms(search):
    _, _, result, _ = search
    portfolio = result["correction_sets"]
    assert [p["repair_ids"] for p in portfolio] == [[0, 1, 2], [0], [1], [2], [0, 1]]
    assert "group:single-alias" in portfolio[3]["origins"]
    for method in evidence.METHODS[:-1]:
        assert {c["correction_id"] for c in result["candidates"] if c["method"] == method} == set(range(5))
    assert len([c for c in result["candidates"] if c["method"] == "greedy_guard"]) == 3


def test_guard_and_capped_constraints_are_explicit_original_coordinate_requirements(search):
    a, original, result, _ = search
    config = evidence.default_config()
    for candidate in result["candidates"]:
        expected = [config["repair_margin"] if i in candidate["repair_ids"] else (
            max(config["tie_guard"], min(a[i] @ original, config["preservation_margin_cap"]))
            if candidate["margin_policy"] == "capped" else config["tie_guard"]) for i in candidate["constraint_ids"]]
        assert candidate["required_margins"] == expected
        if candidate["solver"]["optimal"]:
            ids = candidate["constraint_ids"]
            dual = np.array(candidate["dual"])
            np.testing.assert_allclose(a[ids].T @ dual, candidate["delta"], atol=1e-9)
            assert np.max(np.array(expected) - a[ids] @ (original + candidate["delta"])) <= 1e-7


def test_guard_constraint_generation_recovers_full_data_optimum(search):
    _, _, result, _ = search
    for correction in result["correction_sets"]:
        full = next(c for c in result["candidates"] if c["method"] == "full_guard" and c["correction_id"] == correction["id"])
        adaptive = [c for c in result["candidates"] if c["method"] == "adaptive_guard" and c["correction_id"] == correction["id"]][-1]
        assert full["solver"]["optimal"] and adaptive["solver"]["optimal"]
        np.testing.assert_allclose(full["delta"], adaptive["delta"], atol=1e-6)
        assert adaptive["affine"]["full_guard_feasible"]


def test_capped_subset_difference_is_margin_relaxation_not_new_information(search):
    a, original, result, _ = search
    full = next(c for c in result["candidates"] if c["method"] == "full_capped" and c["repair_ids"] == [0])
    adaptive = next(c for c in result["candidates"] if c["method"] == "adaptive_capped" and c["repair_ids"] == [0])
    assert not np.allclose(full["delta"], adaptive["delta"])
    assert adaptive["affine"]["full_guard_feasible"]
    assert (a @ (original + adaptive["delta"]))[4] < 1.
    assert (a @ (original + full["delta"]))[4] >= 1. - 1e-7


def test_adaptive_adds_all_new_guard_counterexamples_and_terminates():
    a = np.array([[1., 0.], [0., 1.], [-1., 1.], [-2., 2.]])
    config = evidence.default_config(); config["methods"] = ["adaptive_guard"]
    result = evidence.search_evidence(a, np.array([-1., 1.]), [0], [1, 2, 3], config=config)
    assert len(result["candidates"]) == 2
    first, final = result["candidates"]
    assert first["protect_ids"] == [1] and first["affine"]["protected_below_guard_ids"] == [2, 3]
    assert final["protect_ids"] == [1, 2, 3] and final["affine"]["full_guard_feasible"]
    assert final["adaptive_step"] == 1


def test_complete_cost_and_callback_receipts_include_every_attempt(search):
    _, _, result, callbacks = search
    assert callbacks == list(range(len(result["candidates"])))
    costs = result["costs"]
    assert costs["attempts"] == len(result["candidates"]) == sum(c["attempts"] for c in costs["by_method"].values())
    assert costs["iterations"] == sum(c["solver"]["iterations"] for c in result["candidates"])
    assert costs["solver_seconds"] == pytest.approx(sum(c["solver"]["seconds"] for c in result["candidates"]))
    for candidate in result["candidates"]:
        copy = {**candidate, "delta": candidate["delta"].tolist() if candidate["delta"] is not None else None}
        json.dumps(copy, allow_nan=False)
    json.dumps(costs, allow_nan=False)


def test_healthy_control_keeps_all_methods_and_performs_no_solver_work(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Healthy case should not fit")
    monkeypatch.setattr(evidence, "MinimumNormSolver", forbidden)
    result = evidence.search_evidence(np.eye(2), np.ones(2), [], [0, 1])
    assert result["methods"] == list(evidence.METHODS) and result["candidates"] == []
    assert result["costs"]["attempts"] == result["costs"]["setup_seconds"] == 0
    assert not result["solver_uncertain"]


@pytest.mark.parametrize("key,value", [("iteration_stages", []), ("iteration_stages", [0]),
                                      ("adaptive_rho_interval", 0), ("check_termination", 0)])
def test_fixed_finite_solver_schedule_rejects_timed_or_invalid_settings(key, value):
    config = evidence.default_config(); config["solver"][key] = value
    with pytest.raises(ValueError):
        evidence.MinimumNormSolver(np.eye(2), config)


def test_inputs_are_not_mutated_and_cohort_overlap_rejected(search):
    a, original, _, _ = search
    old_a, old_original = a.copy(), original.copy()
    config = evidence.default_config(); before = deepcopy(config)
    evidence.search_evidence(a, original, [], [], config=config)
    np.testing.assert_array_equal(a, old_a); np.testing.assert_array_equal(original, old_original)
    assert config == before
    with pytest.raises(ValueError, match="overlap"):
        evidence.search_evidence(a, original, [0], [0])
    with pytest.raises(ValueError, match="indices"):
        evidence.search_evidence(a, original, [True], [])
