"""FIT-only group-balanced logistic refitting of a binary affine head.

DFR's official implementation uses standardized fixed features, liblinear L1
logistic regression and repeated balanced subsamples. This baseline instead uses
all supplied FIT rows with equal total sample weight per observed group. It is
DFR-style, not an exact paper replication. No data loading, selection or checking
occurs here; even a converged patch may damage previously correct examples.

Primary implementation reference:
https://github.com/PolinaKirichenko/deep_feature_reweighting/blob/main/dfr_evaluate_spurious.py
"""

from collections import Counter
import time
import warnings

import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


DEFAULT_C_VALUES = (1e-4, 1e-3, 1e-2, 1e-1, 1., 10., 100., 1000., 10000.)
REFERENCE = "https://github.com/PolinaKirichenko/deep_feature_reweighting/blob/main/dfr_evaluate_spurious.py"


def _finite(value, shape=None):
    value = np.asarray(value)
    if (value.dtype.kind != "f" or not np.isfinite(value).all()
            or (shape is not None and value.shape != shape)):
        raise ValueError("Expected a finite floating-point array with matching shape")
    return value.astype(np.float64, copy=True)


def _groups(groups, n):
    if isinstance(groups, (str, bytes)):
        raise ValueError("Expected one scalar group per FIT row")
    groups = list(groups)
    if len(groups) != n:
        raise ValueError("Group count differs from FIT row count")
    normalized = []
    for group in groups:
        if isinstance(group, np.generic):
            group = group.item()
        if type(group) not in (str, int) or group == "":
            raise ValueError("Groups must be nonempty strings or integer identifiers")
        normalized.append(group)
    # Include type so integer 1 and string '1' remain distinct group identities.
    keys = [(type(group).__name__, group) for group in normalized]
    counts = Counter(keys)
    weights = np.asarray([n / (len(counts) * counts[key]) for key in keys], dtype=np.float64)
    metadata = [{"group": key[1], "rows": count, "total_weight": n / len(counts)}
                for key, count in counts.items()]
    return weights, metadata


def fit_balanced_heads(features, labels, weight, bias, groups, *,
                       C_values=DEFAULT_C_VALUES, penalties=("l1",),
                       max_iter=1000, tol=1e-6, seed=1729):
    """Return finite FP32 patches and complete linear-fit attempts, using FIT only.

    Return fields: candidates (weight, bias, standardized_coefficient,
    standardized_intercept, attempt_id, metadata); attempts (all attempted
    penalty/C settings, warnings, convergence state, errors and elapsed work);
    scaler_mean/scaler_scale/sample_weights; metadata; and costs. Array fields are
    NumPy arrays. Candidate metadata, attempt records, metadata and costs are JSON
    serializable. Failed attempts remain in attempts; finite nonconverged iterates
    remain candidates, explicitly marked without an optimality claim.

    C follows sklearn's sum-weight objective. We normalize sample weights to N,
    giving each observed group N/G total weight. StandardScaler is fitted once on
    all FIT rows, unweighted; no VERIFY or CHECK input is accepted. The original
    two-row mean is preserved in float64 before the final FP32 cast. Shared
    preprocessing is charged once; total_seconds includes all nested timers.
    """
    started = time.monotonic()
    x = _finite(features)
    if x.ndim != 2 or not len(x) or not x.shape[1]:
        raise ValueError("Expected a nonempty FIT feature matrix")
    n, d = x.shape
    y = np.asarray(labels)
    if y.shape != (n,) or y.dtype.kind not in "iu" or set(y.tolist()) != {0, 1}:
        raise ValueError("FIT labels must contain both binary integer classes 0 and 1")
    y = y.astype(np.int64, copy=True)
    original_weight, original_bias = _finite(weight, (2, d)), _finite(bias, (2,))
    sample_weights, group_counts = _groups(groups, n)
    C_values, penalties = tuple(C_values), tuple(penalties)
    if (not C_values or any(type(c) not in (float, int) or not np.isfinite(c) or c <= 0 for c in C_values)
            or len(set(C_values)) != len(C_values)):
        raise ValueError("C_values must be distinct positive finite numbers")
    if not penalties or any(p not in ("l1", "l2") for p in penalties) or len(set(penalties)) != len(penalties):
        raise ValueError("Penalties must be distinct l1/l2 choices")
    if (type(max_iter) is not int or max_iter <= 0 or type(seed) is not int or not 0 <= seed < 2**32
            or type(tol) not in (float, int) or not np.isfinite(tol) or tol <= 0):
        raise ValueError("Invalid deterministic solver settings")
    preprocess_start = time.monotonic()
    scaler = StandardScaler()
    standardized = scaler.fit_transform(x)
    if not np.isfinite(standardized).all() or not np.isfinite(scaler.mean_).all() or not np.isfinite(scaler.scale_).all():
        raise ValueError("Nonfinite feature standardization")
    preprocessing_seconds = time.monotonic() - preprocess_start
    mean_weight, mean_bias = original_weight.mean(0), float(original_bias.mean())
    candidates, attempts = [], []
    fit_seconds = conversion_seconds = 0.
    for penalty in penalties:
        for c in C_values:
            attempt = {"attempt_id": len(attempts), "penalty": penalty, "C": float(c),
                       "solver": "liblinear", "seed": seed, "max_iter": max_iter, "tol": float(tol),
                       "fit_rows": n, "status": "started", "converged": False, "n_iter": [],
                       "warnings": [], "fit_seconds": 0., "conversion_seconds": 0.}
            attempts.append(attempt)
            recorded_warnings = []
            fit_start = time.monotonic()
            try:
                with warnings.catch_warnings(record=True) as recorded_warnings:
                    warnings.simplefilter("always")
                    # sklearn 1.9 uses l1_ratio for pure L1/L2; the legacy penalty
                    # argument is deprecated. liblinear also regularizes intercept.
                    model = LogisticRegression(C=float(c), l1_ratio=1. if penalty == "l1" else 0.,
                        solver="liblinear", random_state=seed, max_iter=max_iter, tol=float(tol),
                        fit_intercept=True, intercept_scaling=1.)
                    model.fit(standardized, y, sample_weight=sample_weights)
                attempt["fit_seconds"] = time.monotonic() - fit_start
                attempt["n_iter"] = [int(value) for value in model.n_iter_]
                if model.classes_.tolist() != [0, 1]:
                    raise ValueError("Logistic class order differs from binary head order")
                warned = any(issubclass(w.category, ConvergenceWarning) for w in recorded_warnings)
                converged = not warned and max(attempt["n_iter"]) < max_iter
                attempt.update(converged=converged, status="converged" if converged else "iteration_limit")
                conversion_start = time.monotonic()
                try:
                    coefficient = _finite(model.coef_, (1, d))[0]
                    intercept = float(_finite(model.intercept_, (1,))[0])
                    raw_coefficient = coefficient / scaler.scale_
                    raw_intercept = intercept - float(raw_coefficient @ scaler.mean_)
                    with np.errstate(over="raise", invalid="raise"):
                        new_weight = np.stack((mean_weight - .5 * raw_coefficient,
                                               mean_weight + .5 * raw_coefficient)).astype(np.float32)
                        new_bias = np.asarray([mean_bias - .5 * raw_intercept,
                                               mean_bias + .5 * raw_intercept], dtype=np.float32)
                    if not np.isfinite(new_weight).all() or not np.isfinite(new_bias).all():
                        raise ValueError("Nonfinite deployed FP32 head")
                    patch_norm = float(np.sqrt(np.sum((new_weight.astype(np.float64) - original_weight)**2)
                                               + np.sum((new_bias.astype(np.float64) - original_bias)**2)))
                    candidate = {"attempt_id": attempt["attempt_id"], "weight": new_weight, "bias": new_bias,
                                 "standardized_coefficient": coefficient.copy(), "standardized_intercept": intercept,
                                 "metadata": {"penalty": penalty, "C": float(c), "converged": converged,
                                              "status": attempt["status"], "patch_norm": patch_norm,
                                              "interpretation": "Finite logistic iterate; no preservation or optimality certificate."}}
                    candidates.append(candidate)
                finally:
                    attempt["conversion_seconds"] = time.monotonic() - conversion_start
            except Exception as error:
                if not attempt["fit_seconds"]:
                    attempt["fit_seconds"] = time.monotonic() - fit_start
                attempt.update(status="failed", converged=False, error=type(error).__name__ + ": " + str(error))
            finally:
                attempt["warnings"] = [{"category": w.category.__name__, "message": str(w.message)}
                                       for w in recorded_warnings]
                fit_seconds += attempt["fit_seconds"]
                conversion_seconds += attempt["conversion_seconds"]
    return {"candidates": candidates, "attempts": attempts,
            "scaler_mean": scaler.mean_.copy(), "scaler_scale": scaler.scale_.copy(),
            "sample_weights": sample_weights,
            "metadata": {"method": "group_weighted_logistic_head_refit", "reference": REFERENCE,
                         "sklearn_version": sklearn.__version__, "n_fit": n, "feature_dimension": d,
                         "groups": group_counts, "C_values": [float(c) for c in C_values], "penalties": list(penalties),
                         "scaler": "unweighted StandardScaler fitted on all supplied FIT rows only",
                         "weighting": "sample_weight=N/(G*n_group); equal group totals, sum=N",
                         "interpretation": "DFR-style all-row weighted refit, not balanced-subsample/ensemble paper replication. No selection or CHECK used."},
            "costs": {"fit_attempts": len(attempts), "finite_candidates": len(candidates),
                      "failed_attempts": sum(a["status"] == "failed" for a in attempts),
                      "scaler_fit_rows": n, "fit_rows_seen": n * len(attempts),
                      "solver_iterations": sum(sum(a["n_iter"]) for a in attempts),
                      "preprocessing_seconds": preprocessing_seconds, "fit_seconds": fit_seconds,
                      "conversion_seconds": conversion_seconds, "total_seconds": time.monotonic() - started,
                      "accounting": "Cached linear fitting only; acquisition, deployment and checking are external. total_seconds includes all other timers; fit_rows_seen counts submitted rows, not optimization passes."}}
