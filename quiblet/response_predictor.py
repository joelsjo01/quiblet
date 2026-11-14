"""Small CPU baselines for conditional intervention-response prediction.

Features never receive labels or group IDs. Fit groups are retained only for
equal-group weighting and to reject prediction on training relatives. Each head
models a conditional event: harm given updated correctness, or recovery given a
reference-correct/updated-wrong regression. These are not unconditional event
probabilities. Endpoint-computable interventions require an analytical baseline;
predicting their responses is not evidence of forecasting unknown weight edits.
"""

import json
import math
import time

import numpy as np


EVENTS = ("harm", "recovery")
FEATURE_NAMES = (
    "reference_confidence", "updated_confidence", "reference_margin", "updated_margin",
    "reference_normalized_entropy", "updated_normalized_entropy", "disagreement",
    "reference_support_for_updated", "updated_support_for_reference", "confidence_difference",
    "margin_difference", "log_class_count",
    "kind_weights", "kind_ensemble", "kind_gate", "kind_threshold", "alpha",
    "coefficient_mean", "coefficient_std", "coefficient_min", "coefficient_max",
    "fraction_modified", "rollback_strength", "rollback_depth",
    "gate_reference_minimum", "gate_updated_maximum", "gate_has_class",
    "gate_class_matches", "gate_eligible", "threshold", "threshold_distance",
    "rollback_confidence_difference", "rollback_updated_margin", "rollback_disagreement",
    "ensemble_confidence_difference",
)


def _matrix(values, *, columns=None):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or (columns is not None and values.shape[1] != columns) or not np.isfinite(values).all():
        raise ValueError("Expected a finite matrix with matching feature count")
    return values


def _number(value, low, high):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError("Expected a numeric intervention coefficient")
    value = float(value)
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError("Intervention coefficient outside declared bounds")
    return value


def response_features(reference_probs, updated_probs, candidate, blocks=()):
    """Fixed-dimensional summaries; class identities are never numerical features.

Probabilities retain their observed confidence/margin values. Entropy is computed
on renormalized distributions and divided by log(class count). Block order is
the declared backend order. A gate's class is represented only by whether the
reference prediction matches it. Binary thresholds necessarily retain their
declared positive-class semantics; they are invalid for multiclass targets.
"""
    reference, updated = _matrix(reference_probs), _matrix(updated_probs)
    if reference.shape != updated.shape or reference.shape[1] < 2:
        raise ValueError("Endpoint distributions must have the same class dimensions")
    for values in (reference, updated):
        if np.any(values < 0) or np.any(values > 1) or not np.allclose(values.sum(1), 1, rtol=0, atol=1e-5):
            raise ValueError("Expected endpoint probability distributions")
    count, classes = reference.shape
    ref_pred, new_pred = reference.argmax(1), updated.argmax(1)
    summaries = []
    for values in (reference, updated):
        largest = np.sort(values, axis=1)[:, -2:]
        normalized = values / values.sum(1, keepdims=True)
        entropy = -(normalized * np.log(np.maximum(normalized, np.finfo(float).tiny))).sum(1) / np.log(classes)
        summaries.append((largest[:, 1], largest[:, 1] - largest[:, 0], entropy))
    rc, rm, re = summaries[0]
    uc, um, ue = summaries[1]
    disagreement = (ref_pred != new_pred).astype(float)
    rows = np.arange(count)
    base = np.column_stack((rc, uc, rm, um, re, ue, disagreement, reference[rows, new_pred],
                            updated[rows, ref_pred], rc - uc, rm - um, np.full(count, np.log(classes))))
    kind = candidate.get("kind")
    if kind not in {"weights", "ensemble", "gate", "threshold"}:
        raise ValueError("Unsupported intervention kind")
    values = np.zeros(19, dtype=float)
    values[["weights", "ensemble", "gate", "threshold"].index(kind)] = 1
    class_matches = np.zeros(count)
    gate_eligible = np.zeros(count)
    if kind in {"weights", "ensemble"}:
        alpha = _number(candidate.get("alpha"), -2 if kind == "weights" else 0, 2 if kind == "weights" else 1)
        values[4] = alpha
        overrides = candidate.get("blocks", {})
        if not isinstance(overrides, dict) or set(overrides) - set(blocks) or (kind == "ensemble" and overrides):
            raise ValueError("Invalid block overrides")
        if len(set(blocks)) != len(blocks):
            raise ValueError("Block names must be unique")
        if kind == "weights":
            coefficients = np.array([_number(overrides.get(block, alpha), -2, 2) for block in blocks] or [alpha])
            displacement = np.abs(1 - coefficients)
            depth = np.linspace(0, 1, len(coefficients))
            depth_mean = float(displacement @ depth / displacement.sum()) if displacement.sum() else 0.0
            values[5:12] = (coefficients.mean(), coefficients.std(), coefficients.min(), coefficients.max(),
                            np.mean(coefficients != 1), displacement.mean(), depth_mean)
    elif kind == "gate":
        minimum = _number(candidate.get("min_reference_confidence"), 0, 1)
        maximum = _number(candidate.get("max_updated_confidence"), 0, 1)
        label = candidate.get("reference_label")
        if label is not None and (type(label) is not int or not 0 <= label < classes):
            raise ValueError("Invalid gate class")
        class_matches = np.ones(count) if label is None else (ref_pred == label).astype(float)
        gate_eligible = ((rc >= minimum) & (uc <= maximum) & (disagreement == 1) & (class_matches == 1)).astype(float)
        values[12:15] = (minimum, maximum, label is not None)
    else:
        threshold = _number(candidate.get("threshold"), 0, 1)
        if classes != 2 or not 0 < threshold < 1:
            raise ValueError("Binary threshold requires two classes and an interior threshold")
        values[17:19] = (threshold, abs(threshold - 0.5))
    action = np.tile(values, (count, 1))
    action[:, 15], action[:, 16] = class_matches, gate_eligible
    strength = action[:, 10]
    interactions = np.column_stack((strength * (rc - uc), strength * um, strength * disagreement,
                                    (1 - action[:, 4]) * (rc - uc) * action[:, 1]))
    result = np.column_stack((base, action, interactions))
    if result.shape[1] != len(FEATURE_NAMES):
        raise AssertionError("Feature schema mismatch")
    return result


def event_targets(labels, reference_predictions, updated_predictions, candidate_predictions):
    """NaN excludes inapplicable cohorts and unobserved candidate predictions (-1)."""
    arrays = [np.asarray(values) for values in (labels, reference_predictions, updated_predictions, candidate_predictions)]
    if any(values.ndim != 1 or values.dtype.kind not in "iu" for values in arrays) or len({len(v) for v in arrays}) != 1:
        raise ValueError("Labels and predictions must be matching integer vectors")
    if any(np.any(values < 0) for values in arrays[:3]) or np.any(arrays[3] < -1):
        raise ValueError("Only unobserved candidate predictions may use -1")
    labels, reference, updated, proposed = arrays
    observed = proposed >= 0
    harm = np.full(len(labels), np.nan)
    recovery = np.full(len(labels), np.nan)
    protected = (updated == labels) & observed
    regressed = (reference == labels) & (updated != labels) & observed
    harm[protected] = proposed[protected] != labels[protected]
    recovery[regressed] = proposed[regressed] == labels[regressed]
    return {"harm": harm, "recovery": recovery}


def _groups(values, size):
    values = list(values)
    if len(values) != size or any(not isinstance(value, str) or not value for value in values):
        raise ValueError("Group identifiers must be nonempty strings matching the rows")
    return np.asarray(values, dtype=object)


def _targets(values, size):
    values = np.asarray(values, dtype=float)
    if values.shape != (size,) or np.isinf(values).any() or not np.isin(values[np.isfinite(values)], [0.0, 1.0]).all():
        raise ValueError("Event targets must be binary or NaN for unobserved/inapplicable rows")
    return values


def _group_weights(groups):
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    return 1.0 / (len(counts) * counts[inverse])


def _sigmoid(values):
    exponential = np.exp(-np.abs(values))
    return np.where(values >= 0, 1 / (1 + exponential), exponential / (1 + exponential))


def brier_score(targets, probabilities, groups):
    """Conditional event Brier scores; no-support scores are null, not zero."""
    probabilities = np.asarray(probabilities, dtype=float)
    targets = _targets(targets, len(probabilities))
    groups = _groups(groups, len(targets))
    if probabilities.shape != targets.shape or not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Predicted probabilities must be finite and in [0, 1]")
    valid = np.isfinite(targets)
    support = int(valid.sum())
    if not support:
        return {"example_mean": None, "group_balanced": None, "support": 0, "groups": 0, "positives": 0}
    losses = (probabilities[valid] - targets[valid]) ** 2
    return {"example_mean": float(losses.mean()), "group_balanced": float(_group_weights(groups[valid]) @ losses),
            "support": support, "groups": len(set(groups[valid])), "positives": int(targets[valid].sum())}


class ResponsePredictor:
    """Two independent L2-logistic heads and group-weighted prevalence baselines."""

    def __init__(self, *, l2=0.01, max_iter=80, tolerance=1e-7):
        if not math.isfinite(l2) or l2 <= 0 or type(max_iter) is not int or max_iter <= 0 or not math.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("Invalid fixed optimizer configuration")
        self.l2, self.max_iter, self.tolerance = float(l2), max_iter, float(tolerance)
        self.heads = None

    def _fit_head(self, features, targets, groups):
        valid = np.isfinite(targets)
        x, y, groups = features[valid], targets[valid], groups[valid]
        width = features.shape[1]
        head = {"mean": np.zeros(width), "scale": np.ones(width), "coefficients": np.zeros(width + 1),
                "constant": 0.5, "support": len(y), "groups": len(set(groups)), "positives": int(y.sum()),
                "iterations": 0, "converged": True, "status": "no_support"}
        if not len(y):
            return head
        weights = _group_weights(groups)
        prevalence = float(weights @ y)
        head["constant"] = prevalence
        if np.all(y == y[0]):
            head["status"] = "constant_outcome"
            return head
        mean = weights @ x
        scale = np.sqrt(weights @ ((x - mean) ** 2))
        scale[scale < 1e-12] = 1
        z = np.column_stack((np.ones(len(x)), (x - mean) / scale))
        coefficients = np.zeros(width + 1)
        coefficients[0] = np.log(prevalence / (1 - prevalence))
        penalty = np.full(width + 1, self.l2)
        penalty[0] = 0  # Intercept is unpenalized.

        def objective(beta):
            logits = z @ beta
            return float(weights @ (np.logaddexp(0, logits) - y * logits) + 0.5 * (penalty * beta) @ beta)

        converged = False
        for iteration in range(1, self.max_iter + 1):
            probabilities = _sigmoid(z @ coefficients)
            gradient = z.T @ (weights * (probabilities - y)) + penalty * coefficients
            if np.max(np.abs(gradient)) <= self.tolerance:
                converged = True
                break
            curvature = weights * probabilities * (1 - probabilities)
            hessian = (z.T * curvature) @ z + np.diag(penalty)
            direction = np.linalg.solve(hessian, gradient)
            before, step = objective(coefficients), 1.0
            for _ in range(30):
                proposed = coefficients - step * direction
                if objective(proposed) <= before - 1e-4 * step * float(gradient @ direction):
                    break
                step *= 0.5
            else:
                break
            coefficients = proposed
        if not np.isfinite(coefficients).all():
            raise FloatingPointError("Non-finite response predictor coefficients")
        head.update(mean=mean, scale=scale, coefficients=coefficients, iterations=iteration,
                    converged=converged, status="fitted" if converged else "optimizer_incomplete")
        return head

    def fit(self, features, events, groups):
        if self.heads is not None:
            raise RuntimeError("Predictor already fitted; use a fresh instance for a different fit partition")
        started = time.perf_counter()
        features = _matrix(features)
        if not len(features) or not features.shape[1] or set(events) != set(EVENTS):
            raise ValueError("Fit requires nonempty features and both named event targets")
        groups = _groups(groups, len(features))
        targets = {event: _targets(events[event], len(features)) for event in EVENTS}
        heads = {event: self._fit_head(features, targets[event], groups) for event in EVENTS}
        self.width = features.shape[1]
        self.fit_groups = set(groups)
        self.heads = heads
        self.fit_report = {"seconds": time.perf_counter() - started, "rows": len(features), "groups": len(self.fit_groups),
                           "heads": {event: {key: value for key, value in head.items()
                                             if key not in {"mean", "scale", "coefficients"}} for event, head in heads.items()}}
        return self

    def predict(self, features, groups):
        if self.heads is None:
            raise RuntimeError("Predictor has not been fitted")
        features = _matrix(features, columns=self.width)
        groups = _groups(groups, len(features))
        if self.fit_groups.intersection(groups):
            raise ValueError("Prediction groups overlap fit groups")
        result = {"logistic": {}, "constant": {}}
        for event, head in self.heads.items():
            constant = np.full(len(features), head["constant"])
            if head["status"] in {"no_support", "constant_outcome"}:
                probabilities = constant.copy()
            else:
                z = np.column_stack((np.ones(len(features)), (features - head["mean"]) / head["scale"]))
                probabilities = _sigmoid(z @ head["coefficients"])
            result["logistic"][event] = probabilities
            result["constant"][event] = constant
        return result

    def to_json(self):
        if self.heads is None:
            raise RuntimeError("Predictor has not been fitted")
        state = {"version": 1, "l2": self.l2, "max_iter": self.max_iter, "tolerance": self.tolerance,
                 "width": self.width, "feature_names": list(FEATURE_NAMES) if self.width == len(FEATURE_NAMES) else None,
                 "fit_groups": sorted(self.fit_groups), "fit_report": self.fit_report,
                 "heads": {event: {key: value.tolist() if isinstance(value, np.ndarray) else value
                                   for key, value in head.items()} for event, head in self.heads.items()}}
        return json.dumps(state, sort_keys=True, allow_nan=False)

    @classmethod
    def from_json(cls, encoded):
        state = json.loads(encoded)
        if state["version"] != 1 or type(state["width"]) is not int or state["width"] <= 0 or set(state["heads"]) != set(EVENTS):
            raise ValueError("Unsupported predictor state")
        if state["width"] == len(FEATURE_NAMES) and state.get("feature_names") != list(FEATURE_NAMES):
            raise ValueError("Stored response feature schema differs from the current ordered schema")
        model = cls(l2=state["l2"], max_iter=state["max_iter"], tolerance=state["tolerance"])
        model.width = state["width"]
        model.fit_groups = set(_groups(state["fit_groups"], len(state["fit_groups"])))
        model.heads = state["heads"]
        for head in model.heads.values():
            for key, size in (("mean", model.width), ("scale", model.width), ("coefficients", model.width + 1)):
                head[key] = np.asarray(head[key], dtype=float)
                if head[key].shape != (size,) or not np.isfinite(head[key]).all():
                    raise ValueError("Invalid fitted predictor parameters")
            if np.any(head["scale"] <= 0) or not 0 <= head["constant"] <= 1 or head["status"] not in {
                    "no_support", "constant_outcome", "fitted", "optimizer_incomplete"}:
                raise ValueError("Invalid fitted predictor head")
        model.fit_report = state["fit_report"]
        return model
