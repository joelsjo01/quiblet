"""Small numerical fixtures only: no checkpoints, datasets or neural training."""

from copy import deepcopy
import inspect
import json
import warnings

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from quiblet import balanced_head as bh


@pytest.fixture
def data():
    rng = np.random.default_rng(1729)
    x = rng.normal(size=(40, 4)) * [3., .2, 5., 1.] + [12., -7., 2., 5.]
    x[:, 3] = 5.  # Constant features have scaler scale1, not a zero divisor.
    y = (x[:, 0] + 5 * x[:, 1] - .1 * x[:, 2] > -23).astype(np.int64)
    assert set(y) == {0, 1}
    groups = ["common"] * 30 + ["rare"] * 10
    weight = np.asarray([[.4, -.8, .2, .3], [.8, .4, -.2, .1]], dtype=np.float32)
    bias = np.asarray([.4, -.2], dtype=np.float32)
    return x, y, weight, bias, groups


@pytest.mark.parametrize("penalty", ["l1", "l2"])
def test_real_solver_matches_standardized_logistic_and_deployed_binary_head(data, penalty):
    x, y, weight, bias, groups = data
    result = bh.fit_balanced_heads(*data, C_values=(1.,), penalties=(penalty,))
    candidate, = result["candidates"]
    assert candidate["weight"].shape == weight.shape and candidate["weight"].dtype == np.float32
    assert candidate["bias"].shape == bias.shape and candidate["bias"].dtype == np.float32
    expected_weights = np.asarray([40 / (2 * (30 if g == "common" else 10)) for g in groups])
    np.testing.assert_array_equal(result["sample_weights"], expected_weights)
    for group in set(groups):
        assert result["sample_weights"][np.asarray(groups) == group].sum() == pytest.approx(20.)
    scaler = StandardScaler().fit(x)
    expected = LogisticRegression(C=1., l1_ratio=float(penalty == "l1"), solver="liblinear",
                                  random_state=1729, max_iter=1000, tol=1e-6).fit(
                                      scaler.transform(x), y, sample_weight=expected_weights)
    np.testing.assert_array_equal(result["scaler_mean"], scaler.mean_)
    np.testing.assert_array_equal(result["scaler_scale"], scaler.scale_)
    np.testing.assert_array_equal(candidate["standardized_coefficient"], expected.coef_[0])
    assert candidate["standardized_intercept"] == expected.intercept_[0]
    # Include unseen numerical rows to test affine inversion, not memorized FIT predictions.
    held = np.random.default_rng(99).normal(size=(10, 4)) + [8., -6., 4., 5.]
    for values in (x, held):
        score = expected.decision_function(scaler.transform(values))
        raw_coef = candidate["standardized_coefficient"] / result["scaler_scale"]
        raw_bias = candidate["standardized_intercept"] - raw_coef @ result["scaler_mean"]
        np.testing.assert_allclose(values @ raw_coef + raw_bias, score, rtol=1e-12, atol=1e-12)
        logits = values @ candidate["weight"].astype(np.float64).T + candidate["bias"]
        np.testing.assert_allclose(logits[:, 1] - logits[:, 0], score, rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(logits.argmax(1), expected.predict(scaler.transform(values)))
    np.testing.assert_allclose(candidate["weight"].astype(np.float64).mean(0), weight.astype(np.float64).mean(0), atol=2e-7)
    assert candidate["bias"].astype(np.float64).mean() == pytest.approx(bias.astype(np.float64).mean(), abs=2e-7)
    expected_norm = np.sqrt(np.sum((candidate["weight"].astype(np.float64) - weight)**2)
                            + np.sum((candidate["bias"].astype(np.float64) - bias)**2))
    assert candidate["metadata"]["patch_norm"] == expected_norm


def test_settings_grid_is_finite_deterministic_and_input_arrays_are_untouched(data):
    before = deepcopy(data)
    first = bh.fit_balanced_heads(*data, C_values=(.01, .1, 1.), penalties=("l1", "l2"))
    second = bh.fit_balanced_heads(*data, C_values=(.01, .1, 1.), penalties=("l1", "l2"))
    assert len(first["candidates"]) == len(first["attempts"]) == 6
    assert [(a["penalty"], a["C"]) for a in first["attempts"]] == [
        (p, c) for p in ("l1", "l2") for c in (.01, .1, 1.)]
    for a, b in zip(first["candidates"], second["candidates"]):
        for key in ("weight", "bias", "standardized_coefficient"):
            np.testing.assert_array_equal(a[key], b[key])
        assert a["metadata"] == b["metadata"]
    for actual, original in zip(data[:-1], before[:-1]):
        np.testing.assert_array_equal(actual, original)
    assert data[-1] == before[-1]
    costs = first["costs"]
    assert costs["fit_attempts"] == 6 and costs["failed_attempts"] == 0
    assert costs["fit_rows_seen"] == 6 * len(data[0]) and costs["scaler_fit_rows"] == len(data[0])
    assert costs["fit_seconds"] == sum(a["fit_seconds"] for a in first["attempts"])
    assert costs["conversion_seconds"] == sum(a["conversion_seconds"] for a in first["attempts"])
    assert costs["total_seconds"] >= costs["preprocessing_seconds"] + costs["fit_seconds"] + costs["conversion_seconds"]
    json.dumps({k: first[k] for k in ("metadata", "attempts", "costs")}, allow_nan=False)
    assert not {"verify", "verification", "check", "test"} & set(inspect.signature(bh.fit_balanced_heads).parameters)
    assert "not balanced-subsample/ensemble paper replication" in first["metadata"]["interpretation"]


def test_nonconvergence_keeps_finite_patch_and_warning_instead_of_silently_discarding(data):
    result = bh.fit_balanced_heads(*data, C_values=(10000.,), max_iter=1, tol=1e-12)
    candidate, = result["candidates"]
    attempt, = result["attempts"]
    assert not attempt["converged"] and attempt["status"] == "iteration_limit"
    assert any(w["category"] == "ConvergenceWarning" for w in attempt["warnings"])
    assert not candidate["metadata"]["converged"]
    assert np.isfinite(candidate["weight"]).all() and np.isfinite(candidate["bias"]).all()
    assert attempt["n_iter"] == [1] and attempt["fit_seconds"] > 0


def test_failed_fit_preserves_attempt_warning_and_cost_then_continues(data, monkeypatch):
    original = bh.LogisticRegression
    def factory(**kwargs):
        if kwargs["C"] == .1:
            class Fails:
                def fit(self, *args, **kwargs):
                    warnings.warn("fixture nonconvergence before error", ConvergenceWarning)
                    raise RuntimeError("fixture numerical failure")
            return Fails()
        return original(**kwargs)
    monkeypatch.setattr(bh, "LogisticRegression", factory)
    result = bh.fit_balanced_heads(*data, C_values=(.1, 1.))
    assert len(result["attempts"]) == 2 and len(result["candidates"]) == 1
    failed = result["attempts"][0]
    assert failed["status"] == "failed" and "fixture numerical failure" in failed["error"]
    assert failed["fit_seconds"] > 0 and failed["warnings"][0]["category"] == "ConvergenceWarning"
    assert result["candidates"][0]["attempt_id"] == 1
    assert result["costs"]["failed_attempts"] == 1
    assert result["costs"]["fit_seconds"] == sum(a["fit_seconds"] for a in result["attempts"])


def test_group_identity_does_not_merge_string_and_integer_ids(data):
    x, y, weight, bias, _ = data
    groups = [1] * 30 + ["1"] * 10
    result = bh.fit_balanced_heads(x, y, weight, bias, groups, C_values=(1.,))
    assert [g["group"] for g in result["metadata"]["groups"]] == [1, "1"]
    assert result["sample_weights"][:30].sum() == pytest.approx(20.)
    assert result["sample_weights"][30:].sum() == pytest.approx(20.)


@pytest.mark.parametrize("change", [
    {"features": np.zeros((0, 4))}, {"features": np.full((40, 4), np.nan)},
    {"labels": np.zeros(40, dtype=int)}, {"labels": np.ones(40)},
    {"weight": np.zeros((1, 4))}, {"bias": np.array([0., np.inf])},
    {"groups": ["x"] * 39}, {"groups": [None] * 40}, {"groups": [True] * 40},
    {"C_values": ()}, {"C_values": (1., 1.)}, {"C_values": (-1.,)}, {"C_values": (np.nan,)},
    {"penalties": ("elasticnet",)}, {"max_iter": 0}, {"tol": 0.}, {"seed": True},
])
def test_invalid_inputs_reject_before_fitting(data, change, monkeypatch):
    def forbidden(**kwargs):
        raise AssertionError("Invalid inputs reached the fitter")
    monkeypatch.setattr(bh, "LogisticRegression", forbidden)
    args = dict(zip(("features", "labels", "weight", "bias", "groups"), data))
    args.update(change)
    with pytest.raises(ValueError):
        bh.fit_balanced_heads(**args)
