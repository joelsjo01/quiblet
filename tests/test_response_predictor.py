import json

import numpy as np
import pytest

from quiblet.response_predictor import (FEATURE_NAMES, ResponsePredictor, brier_score,
                                       event_targets, response_features)


def fit_fixture():
    features = np.linspace(-2, 2, 60).reshape(-1, 1)
    events = {"harm": (features[:, 0] > 0).astype(float),
              "recovery": (features[:, 0] < 0).astype(float)}
    groups = [f"fit:{index}" for index in range(len(features))]
    return features, events, groups


def test_event_conditions_and_unobserved_predictions_are_distinct():
    # Stable correct, gained, regressed, jointly wrong, unobserved regression.
    events = event_targets([0, 1, 0, 1, 0], [0, 0, 0, 0, 0], [0, 1, 1, 0, 1], [1, 1, 0, 1, -1])
    np.testing.assert_equal(events["harm"], [1, 0, np.nan, np.nan, np.nan])
    np.testing.assert_equal(events["recovery"], [np.nan, np.nan, 1, np.nan, np.nan])
    with pytest.raises(ValueError, match="integer vectors"):
        event_targets([0.0], [0], [1], [0])


def test_features_are_class_permutation_invariant_including_gate_class():
    reference = np.array([[0.1, 0.7, 0.15, 0.05], [0.1, 0.05, 0.8, 0.05]])
    updated = np.array([[0.6, 0.2, 0.1, 0.1], [0.15, 0.05, 0.1, 0.7]])
    order = np.array([2, 0, 3, 1])
    candidates = [
        {"kind": "weights", "alpha": 0.6, "blocks": {"layer.0": 0}},
        {"kind": "ensemble", "alpha": 0.5},
        {"kind": "gate", "min_reference_confidence": 0.6, "max_updated_confidence": 0.8, "reference_label": 1},
    ]
    for candidate in candidates:
        permuted = dict(candidate)
        if candidate["kind"] == "gate":
            permuted["reference_label"] = int(np.flatnonzero(order == candidate["reference_label"])[0])
        original = response_features(reference, updated, candidate, ["layer.0", "layer.1"])
        renamed = response_features(reference[:, order], updated[:, order], permuted, ["layer.0", "layer.1"])
        np.testing.assert_allclose(original, renamed, atol=1e-15, rtol=0)


def test_raw_confidences_gate_eligibility_and_normalized_entropy():
    reference = np.array([[0.2, 0.8], [0.5, 0.5]])
    updated = np.array([[0.6, 0.4], [0.2, 0.8]])
    candidate = {"kind": "gate", "min_reference_confidence": 0.75,
                 "max_updated_confidence": 0.65, "reference_label": 1}
    features = response_features(reference, updated, candidate)
    column = {name: features[:, index] for index, name in enumerate(FEATURE_NAMES)}
    np.testing.assert_equal(column["reference_confidence"], [0.8, 0.5])
    np.testing.assert_equal(column["gate_class_matches"], [1, 0])
    np.testing.assert_equal(column["gate_eligible"], [1, 0])
    assert column["reference_normalized_entropy"][1] == pytest.approx(1)
    uniform = np.full((2, 100), 0.01)
    large = response_features(uniform, uniform, {"kind": "weights", "alpha": 1})
    assert large.shape == features.shape == (2, len(FEATURE_NAMES))
    assert np.all(np.isfinite(large))


def test_weight_features_use_effective_blocks_not_unlisted_overrides():
    p = np.array([[0.2, 0.8]])
    features = response_features(p, p, {"kind": "weights", "alpha": 1, "blocks": {"last": 0}}, ["first", "last"])
    column = dict(zip(FEATURE_NAMES, features[0]))
    assert column["coefficient_mean"] == 0.5
    assert column["fraction_modified"] == 0.5
    assert column["rollback_strength"] == 0.5
    assert column["rollback_depth"] == 1
    with pytest.raises(ValueError, match="block overrides"):
        response_features(p, p, {"kind": "weights", "alpha": 1, "blocks": {"unknown": 0}}, ["first"])


def test_fit_predict_group_separation_and_frozen_instance():
    features, events, groups = fit_fixture()
    model = ResponsePredictor().fit(features, events, groups)
    with pytest.raises(ValueError, match="overlap"):
        model.predict(features[:2], ["verification:new", groups[-1]])
    with pytest.raises(RuntimeError, match="already fitted"):
        model.fit(features, events, ["check:" + value for value in groups])
    assert model.fit_report["rows"] == 60
    assert model.fit_report["seconds"] >= 0


def test_simple_response_relationship_is_ranked_and_beats_constant_off_fit_groups():
    features, events, groups = fit_fixture()
    model = ResponsePredictor().fit(features, events, groups)
    predicted = model.predict(np.array([[-1.5], [-0.8], [0.8], [1.5]]), ["v:a", "v:b", "v:c", "v:d"])
    harm = predicted["logistic"]["harm"]
    assert np.all(np.diff(harm) > 0)
    assert harm[0] < 0.2 and harm[-1] > 0.8
    labels = [0, 0, 1, 1]
    baseline = brier_score(labels, predicted["constant"]["harm"], ["a", "b", "c", "d"])
    learned = brier_score(labels, harm, ["a", "b", "c", "d"])
    assert learned["example_mean"] < baseline["example_mean"]
    assert model.fit_report["heads"]["harm"]["converged"]


@pytest.mark.parametrize("outcome", [0.0, 1.0])
def test_constant_outcomes_and_missing_event_support_stay_finite(outcome):
    features = np.ones((4, 3))
    model = ResponsePredictor().fit(features, {"harm": np.full(4, outcome), "recovery": np.full(4, np.nan)},
                                    ["fit:a", "fit:b", "fit:c", "fit:d"])
    predictions = model.predict(np.zeros((2, 3)), ["verify:a", "verify:b"])
    np.testing.assert_equal(predictions["logistic"]["harm"], [outcome, outcome])
    np.testing.assert_equal(predictions["logistic"]["recovery"], [0.5, 0.5])
    assert model.fit_report["heads"]["recovery"]["status"] == "no_support"
    assert model.fit_report["heads"]["harm"]["status"] == "constant_outcome"
    json.loads(model.to_json())


def test_group_weighting_avoids_duplicated_example_domination():
    features = np.array([[-1], [1], [1], [1]], dtype=float)
    events = {"harm": np.array([0, 1, 1, 1], dtype=float), "recovery": np.full(4, np.nan)}
    model = ResponsePredictor().fit(features, events, ["a", "b", "b", "b"])
    assert model.fit_report["heads"]["harm"]["constant"] == pytest.approx(0.5)
    simple = ResponsePredictor().fit(features[:2], {"harm": np.array([0., 1.]), "recovery": np.full(2, np.nan)}, ["a", "b"])
    query, groups = np.array([[-2.], [2.]]), ["v:a", "v:b"]
    np.testing.assert_allclose(model.predict(query, groups)["logistic"]["harm"],
                               simple.predict(query, groups)["logistic"]["harm"], atol=1e-12)


def test_brier_reports_conditional_support_and_both_weightings():
    score = brier_score([0, 1, 1, 1, np.nan], [1, 1, 1, 1, 0], ["a", "b", "b", "b", "unused"])
    assert score == {"example_mean": 0.25, "group_balanced": 0.5, "support": 4, "groups": 2, "positives": 3}
    assert brier_score([np.nan], [0.5], ["a"]) == {
        "example_mean": None, "group_balanced": None, "support": 0, "groups": 0, "positives": 0,
    }
    with pytest.raises(ValueError, match="probabilities"):
        brier_score([1], [np.nan], ["a"])


def test_json_roundtrip_preserves_predictions_coefficients_and_leakage_guard():
    features, events, groups = fit_fixture()
    model = ResponsePredictor().fit(features, events, groups)
    frozen = model.to_json()
    reloaded = ResponsePredictor.from_json(frozen)
    assert reloaded.to_json() == frozen
    query, test_groups = np.array([[-5.], [0.], [5.]]), ["v:a", "v:b", "v:c"]
    original, replay = model.predict(query, test_groups), reloaded.predict(query, test_groups)
    for method in original:
        for event in original[method]:
            np.testing.assert_array_equal(original[method][event], replay[method][event])
    with pytest.raises(ValueError, match="overlap"):
        reloaded.predict(features[:1], groups[:1])
    corrupted = json.loads(frozen)
    corrupted["heads"]["harm"]["scale"][0] = 0
    with pytest.raises(ValueError, match="head"):
        ResponsePredictor.from_json(json.dumps(corrupted))


def test_frozen_response_schema_rejects_same_width_reordering_or_missing_names():
    reference = np.array([[0.2, 0.8], [0.7, 0.3]])
    updated = np.array([[0.6, 0.4], [0.1, 0.9]])
    features = response_features(reference, updated, {"kind": "weights", "alpha": 0.5})
    model = ResponsePredictor().fit(features, {"harm": np.array([0., 1.]), "recovery": np.array([1., 0.])},
                                    ["fit:a", "fit:b"])
    state = json.loads(model.to_json())
    assert ResponsePredictor.from_json(json.dumps(state)).width == len(FEATURE_NAMES)
    state["feature_names"][0], state["feature_names"][1] = state["feature_names"][1], state["feature_names"][0]
    with pytest.raises(ValueError, match="feature schema"):
        ResponsePredictor.from_json(json.dumps(state))
    del state["feature_names"]
    with pytest.raises(ValueError, match="feature schema"):
        ResponsePredictor.from_json(json.dumps(state))


def test_iteration_limit_is_reported_as_incomplete_and_survives_serialization():
    features, events, groups = fit_fixture()
    model = ResponsePredictor(max_iter=1).fit(features, events, groups)
    for head in model.fit_report["heads"].values():
        assert head["iterations"] == 1
        assert head["status"] == "optimizer_incomplete"
        assert not head["converged"]
    reloaded = ResponsePredictor.from_json(model.to_json())
    assert reloaded.fit_report == model.fit_report
    predictions = reloaded.predict(np.array([[-1.], [1.]]), ["verify:a", "verify:b"])
    assert all(np.isfinite(values).all() for values in predictions["logistic"].values())


def test_candidate_example_brier_rows_do_not_multiply_group_count():
    # Candidate-major observations: two interventions, each applied to the same
    # three examples belonging to two held-out groups.
    score = brier_score([0, 1, np.nan, 1, 0, np.nan], [0, 0, 0, 0, 0, 0],
                        ["verify:a", "verify:b", "verify:b"] * 2)
    assert score["support"] == 4
    assert score["groups"] == 2
    assert score["positives"] == 2
    assert score["example_mean"] == score["group_balanced"] == 0.5


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_features_are_rejected_before_fitting(bad):
    features, events, groups = fit_fixture()
    features[0, 0] = bad
    with pytest.raises(ValueError, match="finite matrix"):
        ResponsePredictor().fit(features, events, groups)
