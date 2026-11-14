"""Finite conventional searches over FIT correction/protection constraints.

The solver changes a binary affine decision vector. This module never sees
VERIFY/CHECK data or selects a deployed patch. The caller must apply each delta
to the original real head, check FP32 behavior, and perform separate selection.
"""

from copy import deepcopy
import math
import time

import numpy as np
import osqp
from scipy import sparse


METHODS = ("full_capped", "full_guard", "adaptive_capped", "adaptive_guard", "greedy_guard")


def default_config():
    return {
        "methods": list(METHODS), "repair_margin": 1., "preservation_margin_cap": 1.,
        "tie_guard": 1e-4, "deployed_margin_tolerance": 1e-5, "seed_fraction": .1,
        "primal_tolerance": 1e-7, "kkt_tolerance": 1e-6, "certificate_tolerance": 1e-8,
        "solver": {"iteration_stages": [4000, 16000], "eps_abs": 1e-9, "eps_rel": 1e-9,
                   "eps_prim_inf": 1e-10, "eps_dual_inf": 1e-10, "rho": .1,
                   "adaptive_rho_interval": 100, "check_termination": 25, "polishing": True},
    }


def _config(config):
    config = deepcopy(default_config() if config is None else config)
    template = default_config()
    if set(config) != set(template) or set(config["solver"]) != set(template["solver"]):
        raise ValueError("Unknown or missing evidence-search settings")
    if (not isinstance(config["methods"], list) or len(set(config["methods"])) != len(config["methods"])
            or not set(config["methods"]) <= set(METHODS)):
        raise ValueError("Invalid search methods")
    for key in ("repair_margin", "preservation_margin_cap", "tie_guard", "deployed_margin_tolerance", "seed_fraction",
                "primal_tolerance", "kkt_tolerance", "certificate_tolerance"):
        value = config[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("Invalid positive setting: " + key)
    if (config["seed_fraction"] > 1 or config["tie_guard"] > config["preservation_margin_cap"]
            or config["deployed_margin_tolerance"] >= config["tie_guard"]):
        raise ValueError("Invalid seed fraction or preservation margins")
    settings = config["solver"]
    if (not isinstance(settings["iteration_stages"], list) or not settings["iteration_stages"]
            or any(type(n) is not int or n <= 0 for n in settings["iteration_stages"])):
        raise ValueError("Iteration stages must be finite positive integers")
    for key in ("adaptive_rho_interval", "check_termination"):
        if type(settings[key]) is not int or settings[key] <= 0:
            raise ValueError("Solver intervals must be explicit positive integers")
    if type(settings["polishing"]) is not bool:
        raise ValueError("Invalid polishing setting")
    for key in ("eps_abs", "eps_rel", "eps_prim_inf", "eps_dual_inf", "rho"):
        if type(settings[key]) not in (int, float) or not math.isfinite(settings[key]) or settings[key] <= 0:
            raise ValueError("Invalid solver tolerance or rho")
    return config


def _finite(value, dimensions):
    value = np.asarray(value, dtype=np.float64)
    if value.ndim != dimensions or not np.isfinite(value).all():
        raise ValueError("Expected finite numeric arrays")
    return value


def _ids(values, count, *, allowed=None):
    if (not isinstance(values, list) or any(type(i) is not int or not 0 <= i < count for i in values)
            or len(set(values)) != len(values) or (allowed is not None and not set(values) <= allowed)):
        raise ValueError("Invalid distinct FIT indices")
    return sorted(values)


def audit_solution(a, b, delta, multipliers, config):
    """Independent original-coordinate primal/dual checks, not OSQP status flags."""
    slack = a @ delta - b
    direction = a.T @ multipliers
    objective = float(delta @ delta / 2)
    dual_objective = float(b @ multipliers - direction @ direction / 2)
    primal = float(np.maximum(-slack, 0).max(initial=0))
    stationarity = float(np.abs(delta - direction).max(initial=0))
    complementarity = float(np.abs(multipliers * slack).max(initial=0))
    dual_nonnegative = float(np.maximum(-multipliers, 0).max(initial=0))
    gap = objective - dual_objective
    feasible = primal <= config["primal_tolerance"]
    scale = 1 + objective
    optimal = (feasible and stationarity <= config["kkt_tolerance"]
               and dual_nonnegative <= config["kkt_tolerance"]
               and complementarity <= config["kkt_tolerance"] * scale
               and abs(gap) <= config["kkt_tolerance"] * scale)
    return {"primal_residual": primal, "stationarity_residual": stationarity,
            "complementarity_residual": complementarity, "dual_nonnegative_residual": dual_nonnegative,
            "objective": objective, "dual_objective": dual_objective, "duality_gap": gap,
            "feasible": bool(feasible), "optimal": bool(optimal)}


def audit_certificate(a, b, certificate, tolerance):
    """Numerical Farkas check: nonnegative lambda, A.T lambda≈0, b.T lambda>0.

    This is a finite-tolerance certificate for these constraints, not an exact
    rational proof or a statement about other weight sites or unseen examples.
    """
    certificate = np.asarray(certificate, dtype=np.float64)
    if certificate.shape != b.shape or not np.isfinite(certificate).all() or certificate.sum() <= 0:
        return {"valid": False}, None
    certificate = certificate / np.abs(certificate).sum()
    negative = float(np.maximum(-certificate, 0).max(initial=0))
    null = float(np.abs(a.T @ certificate).max(initial=0))
    contradiction = float(b @ certificate)
    a_scale, b_scale = max(1., float(np.abs(a).max(initial=0))), max(1., float(np.abs(b).max(initial=0)))
    valid = negative <= tolerance and null <= tolerance * a_scale and contradiction > tolerance * b_scale
    return {"valid": bool(valid), "negative_residual": negative, "null_residual": null,
            "contradiction": contradiction, "null_tolerance": tolerance * a_scale,
            "contradiction_threshold": tolerance * b_scale,
            "interpretation": "Numerical Farkas evidence only; a near-null residual does not prove infeasibility without an edit-norm bound or exact verification."}, certificate


class MinimumNormSolver:
    """Reuse one normalized Gram/factorization; reset iterates/rho for each fit.

    Original min .5||delta||², A delta>=b has dual min .5lambda.T G lambda-c.T lambda,
    with G=U U.T, U=row-normalized A, c=normalized b and lambda>=0.
    Inactive rows have lambda=0. Reconstructed deltas and certificates are audited
    using the original, unscaled constraints. No previous candidate weights enter.
    """

    def __init__(self, signed_features, config=None):
        self.config = _config(config)
        self.a = _finite(signed_features, 2)
        if not all(self.a.shape):
            raise ValueError("Constraint features must be nonempty")
        started = time.monotonic()
        self.norms = np.linalg.norm(self.a, axis=1)
        if not np.isfinite(self.norms).all():
            raise ValueError("Feature norms exceed finite numeric range")
        self.norms[self.norms == 0] = 1.
        self.u = self.a / self.norms[:, None]
        gram = self.u @ self.u.T
        self.gram_seconds = time.monotonic() - started
        self.gram_bytes = gram.nbytes
        self.solver = osqp.OSQP()
        settings = self.config["solver"]
        started = time.monotonic()
        self.solver.setup(P=sparse.csc_matrix(np.triu(gram)), q=np.zeros(len(self.a)),
                          A=sparse.eye(len(self.a), format="csc"), l=np.zeros(len(self.a)), u=np.zeros(len(self.a)),
                          verbose=False, scaling=0, warm_starting=True, rho_is_vec=False,
                          adaptive_rho=True, adaptive_rho_interval=settings["adaptive_rho_interval"],
                          check_termination=settings["check_termination"], rho=settings["rho"],
                          polishing=settings["polishing"], max_iter=settings["iteration_stages"][0],
                          eps_abs=settings["eps_abs"], eps_rel=settings["eps_rel"],
                          eps_prim_inf=settings["eps_prim_inf"], eps_dual_inf=settings["eps_dual_inf"])
        self.setup_seconds = time.monotonic() - started
        self.solve_count = self.iterations = 0
        self.solve_seconds = 0.

    def solve(self, indices, bounds):
        submitted = list(indices)
        indices = _ids(submitted, len(self.a))
        bounds = _finite(bounds, 1)
        if len(bounds) != len(indices):
            raise ValueError("One bound is required per constraint index")
        bounds = bounds[np.argsort(submitted)]
        started = time.monotonic()
        self.solve_count += 1
        stages, delta, dual, certificate = [], None, None, None
        audit = {"feasible": False, "optimal": False}
        certificate_audit = {"valid": False}
        status, error = "unresolved", None
        a = self.a[indices]
        try:
            if not indices:
                delta, dual = np.zeros(self.a.shape[1]), np.zeros(0)
                audit = audit_solution(a, bounds, delta, dual, self.config)
                status = "optimal"
            else:
                q, upper = np.zeros(len(self.a)), np.zeros(len(self.a))
                q[indices] = -bounds / self.norms[indices]
                upper[indices] = np.inf
                self.solver.update(q=q, u=upper)
                self.solver.update_settings(rho=self.config["solver"]["rho"])
                self.solver.warm_start(x=np.zeros(len(self.a)), y=np.zeros(len(self.a)))
                for limit in self.config["solver"]["iteration_stages"]:
                    self.solver.update_settings(max_iter=limit)
                    result = self.solver.solve(raise_error=False)
                    info = result.info
                    self.iterations += int(info.iter)
                    stages.append({"max_iter": limit, "iterations": int(info.iter), "backend_status": info.status,
                                   "rho_updates": int(info.rho_updates), "reported_run_seconds": float(info.run_time)})
                    if info.status.lower().startswith("dual infeasible"):
                        raw_certificate = np.asarray(result.dual_inf_cert, dtype=np.float64)
                        if raw_certificate.shape == (len(self.a),):
                            certificate_audit, certificate = audit_certificate(
                                a, bounds, raw_certificate[indices] / self.norms[indices], self.config["certificate_tolerance"])
                        if certificate_audit["valid"]:
                            status, delta, dual = "numerical_infeasibility_evidence", None, None
                            break
                    elif result.x is not None and np.isfinite(result.x).all():
                        # Projection only repairs tiny box residuals. All mathematical
                        # checks use this actual reconstructed primal/dual pair.
                        dual = np.maximum(np.asarray(result.x)[indices], 0.) / self.norms[indices]
                        delta = a.T @ dual
                        if np.isfinite(delta).all():
                            audit = audit_solution(a, bounds, delta, dual, self.config)
                            if audit["optimal"]:
                                status = "optimal"
                                break
                            status = "feasible_not_optimal" if audit["feasible"] else "unresolved"
                        else:
                            delta, dual = None, None
                if status == "numerical_infeasibility_evidence":
                    audit = {"feasible": False, "optimal": False}
        except Exception as exc:
            status, error = "unresolved", f"{type(exc).__name__}: {exc}"
        elapsed = time.monotonic() - started
        self.solve_seconds += elapsed
        return {"delta": delta, "dual": dual, "certificate": certificate,
                "solver": {"status": status, **audit, "infeasible_certified": False,
                           "numerical_certificate_valid": certificate_audit["valid"],
                           "certificate_audit": certificate_audit, "stages": stages,
                           "iterations": sum(stage["iterations"] for stage in stages), "seconds": elapsed,
                           "error": error, "uncertain": status != "optimal"}}


def correction_portfolio(regression_ids, correction_groups, count):
    regression_ids = _ids(regression_ids, count)
    proposed = [("joint", regression_ids)] + [("single:" + str(i), [i]) for i in regression_ids]
    for name, indices in sorted((correction_groups or {}).items()):
        if not isinstance(name, str):
            raise ValueError("Correction group names must be strings")
        selected = sorted(set(_ids(indices, count)) & set(regression_ids))
        proposed.append(("group:" + name, selected))
    result, known = [], {}
    for origin, indices in proposed:
        key = tuple(indices)
        if not key:
            continue
        if key not in known:
            known[key] = len(result)
            result.append({"id": len(result), "repair_ids": indices, "origins": []})
        result[known[key]]["origins"].append(origin)
    return result


def search_evidence(signed_features, base_difference, regression_ids, protected_ids, *,
                    correction_groups=None, config=None, on_candidate=None):
    config = _config(config)
    a, original = _finite(signed_features, 2), _finite(base_difference, 1)
    if a.shape[1:] != original.shape:
        raise ValueError("Feature/decision-vector dimensions differ")
    regression_ids, protected_ids = _ids(regression_ids, len(a)), _ids(protected_ids, len(a))
    if set(regression_ids) & set(protected_ids):
        raise ValueError("Correction and protection cohorts overlap")
    portfolio = correction_portfolio(regression_ids, correction_groups, len(a))
    started = time.monotonic()
    margins = a @ original
    engine = MinimumNormSolver(a, config) if regression_ids and config["methods"] else None
    candidates, by_method = [], {method: {"attempts": 0, "iterations": 0, "solver_seconds": 0.} for method in config["methods"]}

    def attempt(method, repair, protect, correction_id, step):
        policy = "capped" if method.endswith("capped") else "guard"
        indices = sorted(set(repair) | set(protect))
        repair_set = set(repair)
        required = np.array([config["repair_margin"] if i in repair_set else (
            max(config["tie_guard"], min(margins[i], config["preservation_margin_cap"]))
            if policy == "capped" else config["tie_guard"]) for i in indices])
        result = engine.solve(indices, required - margins[indices])
        result["dual"] = result["dual"].tolist() if result["dual"] is not None else None
        result["certificate"] = result["certificate"].tolist() if result["certificate"] is not None else None
        candidate = {"id": len(candidates), "method": method, "correction_id": correction_id,
                     "repair_ids": list(repair), "protect_ids": list(protect), "constraint_ids": indices,
                     "required_margins": required.tolist(), "adaptive_step": step, "margin_policy": policy,
                     **result, "status": result["solver"]["status"]}
        delta = result["delta"]
        if delta is not None:
            proposed = margins + a @ delta
            violated = [i for i in protected_ids if proposed[i] < config["tie_guard"] - config["primal_tolerance"]]
            candidate["affine"] = {"regressions_positive_margin": int((proposed[regression_ids] > 0).sum()),
                "protected_nonpositive_margin": int((proposed[protected_ids] <= 0).sum()),
                "protected_below_guard_ids": violated, "full_guard_feasible": not violated,
                "patch_norm": float(np.linalg.norm(delta)),
                "required_primal_residual": float(np.maximum(required - proposed[indices], 0).max(initial=0))}
        else:
            candidate["affine"] = None
        candidates.append(candidate)
        costs = by_method[method]
        costs["attempts"] += 1
        costs["iterations"] += result["solver"]["iterations"]
        costs["solver_seconds"] += result["solver"]["seconds"]
        if on_candidate is not None:
            on_candidate(candidate)
        return candidate

    for method in config["methods"]:
        if not regression_ids:
            continue
        if method == "greedy_guard":
            accepted = []
            order = sorted(regression_ids, key=lambda i: ((config["repair_margin"] - margins[i]) / engine.norms[i], i))
            for step, index in enumerate(order):
                proposed = sorted(accepted + [index])
                candidate = attempt(method, proposed, protected_ids, "greedy:" + str(step), step)
                if candidate["solver"]["feasible"] and candidate["affine"]["full_guard_feasible"]:
                    accepted = proposed
            continue
        for correction in portfolio:
            repair = correction["repair_ids"]
            if method.startswith("full_"):
                attempt(method, repair, protected_ids, correction["id"], 0)
                continue
            count = min(len(protected_ids), max(1, math.ceil(config["seed_fraction"] * len(protected_ids))))
            risk = sorted(protected_ids, key=lambda i: (margins[i] / engine.norms[i], i))
            count_risk = (count + 1) // 2
            protect = set(risk[:count_risk])
            ray = np.mean([max(0., config["repair_margin"] - margins[i]) * a[i] / engine.norms[i] ** 2 for i in repair], axis=0)
            deficits = config["tie_guard"] - margins - a @ ray
            conflict = sorted(protected_ids, key=lambda i: (-deficits[i] / engine.norms[i], i))
            for index in conflict:
                if len(protect) >= count:
                    break
                protect.add(index)
            step = 0
            while True:
                candidate = attempt(method, repair, sorted(protect), correction["id"], step)
                if not candidate["solver"]["feasible"]:
                    break
                additions = set(candidate["affine"]["protected_below_guard_ids"]) - protect
                if not additions:
                    break
                protect.update(additions)
                step += 1
    return {"methods": list(config["methods"]), "candidates": candidates, "correction_sets": portfolio,
            "solver_uncertain": any(c["solver"]["uncertain"] for c in candidates),
            "costs": {"wall_seconds": time.monotonic() - started, "by_method": by_method,
                      "gram_seconds": engine.gram_seconds if engine else 0.,
                      "setup_seconds": engine.setup_seconds if engine else 0.,
                      "gram_bytes": engine.gram_bytes if engine else 0,
                      "solver_seconds": engine.solve_seconds if engine else 0.,
                      "attempts": engine.solve_count if engine else 0,
                      "iterations": engine.iterations if engine else 0,
                      "interpretation": "One shared Gram/setup; independent zero-iterate/rho reset per fit. Wall includes callback overhead. Solver stage timers are nested; do not add them again."}}
