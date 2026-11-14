"""Integrated contrast experiments with deterministic tensors, no target models."""

import copy
import io
import json
import tempfile
import unittest
from contextlib import ExitStack, contextmanager, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from quiblet import contrast, runner
from quiblet.cases import digest, read_json, write_json
from quiblet.response_predictor import ResponsePredictor
from quiblet.targets import validate_candidate


SOURCE_ID = {"synthetic-runtime": "fixed"}
ENVIRONMENT = {"synthetic-backend": "deterministic"}


def trusted_strategy(source, handler, **limits):
    """Exercise real trusted baseline functions through the controller handler."""
    calls = []
    namespace = {}
    exec(compile(source, "<trusted-test-strategy>", "exec"), namespace)

    class API:
        def call(self, method, args):
            calls.append({"method": method, "args": copy.deepcopy(args)})
            if len(calls) > limits["max_calls"]:
                raise AssertionError("Strategy exceeded its call budget")
            return handler(method, args)

        def describe(self):
            return self.call("describe", {})

        def examples(self, indices):
            return self.call("examples", {"indices": indices})

        def evaluate(self, candidate, indices=None):
            args = {"candidate": candidate}
            if indices is not None:
                args["indices"] = indices
            return self.call("evaluate", args)

    candidate = namespace["investigate"](API())
    return {"status": "ok", "candidate": candidate, "calls": calls, "elapsed_seconds": 0.0}


class FakeTarget:
    def __init__(self, manifest, records, study, *, healthy=False):
        self.manifest, self.config = manifest, manifest["config"]
        self.execution = self.config["execution"]
        self.blocks = ["layer.0", "classifier"]
        self.label_names = ["nothate", "hate"]
        self.observation_page_size = 16
        self.healthy = healthy
        self.records = {r["input_index"]: r for r in records}
        self.study = study
        self.forward_examples = 0
        self.calls = []
        self.first_verify_registration = None
        self.tokenization = {"synthetic": True}

    def inputs(self, rows):
        return [r["input_index"] for r in rows]

    def verify_reset(self, inputs):
        return {"verified": True, "synthetic": True}

    def costs(self):
        return {"forward_examples": self.forward_examples, "forward_seconds": self.forward_examples / 1000,
                "intervention_seconds": 0.0, "padded_tokens": self.forward_examples * 4,
                "load_seconds": 0.0, "external_compute_usd": 0}

    def predict(self, candidate, inputs, *, endpoints=None, deadline=None):
        candidate = validate_candidate(candidate, self.blocks, 2)
        kind = candidate["kind"]
        rows = [self.records[i] for i in inputs]
        if kind == "weights":
            alpha = np.mean([candidate["blocks"].get(b, candidate["alpha"]) for b in self.blocks])
            positive = []
            for row in rows:
                # FIT admits a threshold repair; VERIFY includes a protected
                # near-threshold example, exposing that false positive.
                ref, new = {"regression": (.9, .4), "gain": (.2, .8),
                            "stable0": (.1, .45 if contrast.bucket(row["group"]) else .2),
                            "stable1": (.9, .8)}[row["kind"]]
                if self.healthy:
                    ref = new
                value = ref * (1 - alpha) + new * alpha
                # Some costly edits also fail late on VERIFY; weaker edits survive.
                if (not self.healthy and not contrast.analytical(candidate)
                        and contrast.bucket(row["group"]) and row["kind"] == "stable0" and alpha < .65):
                    value += .3
                positive.append(float(np.clip(value, .01, .99)))
            unknown = not contrast.analytical(candidate)
            phase = {contrast.bucket(r["group"]) for r in rows}
            if unknown and 1 in phase:
                if phase != {1}:
                    raise AssertionError("Mixed FIT/VERIFY intervention query")
                registration_path = self.study / "forecast-registration.json"
                if not registration_path.exists() or not (self.study / "forecasts.npz").exists():
                    raise AssertionError("Unknown VERIFY execution preceded forecast registration")
                registration = read_json(registration_path)
                if registration["forecasts_sha256"] != digest(self.study / "forecasts.npz"):
                    raise AssertionError("Forecasts changed after registration")
                if self.first_verify_registration is None:
                    self.first_verify_registration = registration
            self.forward_examples += len(inputs)
            self.calls.append({"candidate": candidate, "inputs": list(inputs), "unknown": unknown,
                               "registered": (self.study / "forecast-registration.json").exists()})
            return torch.tensor([[1 - p, p] for p in positive], dtype=torch.float32)
        if endpoints is None:
            endpoints = tuple(self.predict({"kind": "weights", "alpha": a}, inputs) for a in (0, 1))
        reference, updated = endpoints
        if kind == "threshold":
            return updated
        if kind == "ensemble":
            return torch.lerp(reference, updated, candidate["alpha"])
        mask = ((reference.max(-1).values.double() >= candidate["min_reference_confidence"])
                & (updated.max(-1).values.double() <= candidate["max_updated_confidence"])
                & (reference.argmax(-1) != updated.argmax(-1)))
        if candidate["reference_label"] is not None:
            mask &= reference.argmax(-1) == candidate["reference_label"]
        result = updated.clone()
        result[mask] = reference[mask]
        return result


class MinimalLivePair(FakeTarget):
    """State/reset plumbing and logits; never execute a neural network forward."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model = torch.nn.Linear(1, 1, bias=False)
        self.model.weight.data.fill_(1)
        self.updated = {key: value.clone() for key, value in self.model.state_dict().items()}
        self.current = None
        self.ordinary_batches = []

    @contextmanager
    def intervention(self, candidate):
        self.current = candidate
        self.model.weight.data.fill_(candidate["alpha"])
        try:
            yield
        finally:
            self.current = None
            self.model.load_state_dict(self.updated)

    def ordinary(self, inputs):
        self.ordinary_batches.append(list(inputs))
        return self.predict(self.current, inputs).log()


class ContrastIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.case = self.root / "case"
        self.case.mkdir()
        kinds = ("regression", "gain", "stable0", "stable1")
        self.rows = [{"id": f"{group}-{kind}", "group": f"group-{group}",
                      "input_index": group * 4 + j, "kind": kind, "label": int(kind != "stable0"),
                      "round": "synthetic", "text": "synthetic input"}
                     for group in range(12) for j, kind in enumerate(kinds)]
        self.check_rows = [{**r, "id": "check-" + r["id"], "group": "check-" + r["group"],
                            "input_index": 1000 + r["input_index"]} for r in self.rows[:8]]
        self.pairs, self.predictor_fits, self.predictor_predictions = [], [], []
        self.write_case()

    def write_case(self):
        for name, rows in (("discovery", self.rows), ("check", self.check_rows)):
            write_json(self.case / f"{name}.json", rows)
        self.manifest = {"config": {"case_id": "synthetic-update", "case_group": "synthetic-family",
                                     "execution": {"batch_size": 3}},
                         "partition_sha256": {name: digest(self.case / f"{name}.json")
                                              for name in ("discovery", "check")}}
        write_json(self.case / "manifest.json", self.manifest)

    def build(self, name="study", *, healthy=False, transfer_model=None):
        study = self.root / name
        owner = self

        class SpyPredictor(ResponsePredictor):
            def fit(self, features, events, groups):
                owner.predictor_fits.append((features.copy(), copy.deepcopy(events), list(groups)))
                return super().fit(features, events, groups)

            def predict(self, features, groups):
                owner.predictor_predictions.append(list(groups))
                return super().predict(features, groups)

        def target(directory, **options):
            self.assertEqual(Path(directory), self.case)
            pair = FakeTarget(self.manifest, self.rows + self.check_rows, study, healthy=options["healthy"])
            self.pairs.append(pair)
            return pair

        original_open = Path.open

        def protected_open(path, *args, **kwargs):
            if path.resolve() == (self.case / "check.json").resolve():
                raise AssertionError("Build/compare opened the checker partition")
            return original_open(path, *args, **kwargs)

        with ExitStack() as stack:
            for name, value in (("open_target", target), ("run_strategy", trusted_strategy),
                                ("source_hashes", lambda: SOURCE_ID), ("environment", lambda: ENVIRONMENT),
                                ("ResponsePredictor", SpyPredictor)):
                stack.enter_context(patch.object(contrast, name, value))
            stack.enter_context(patch.object(Path, "open", protected_open))
            stack.enter_context(redirect_stdout(io.StringIO()))
            report = contrast.build(self.case, study, healthy=healthy, transfer_model=transfer_model)
        return study, report

    def compare(self, study, name="comparison.json", strategy=trusted_strategy):
        original_open = Path.open

        def protected_open(path, *args, **kwargs):
            if path.resolve() == (self.case / "check.json").resolve():
                raise AssertionError("Comparison opened the checker partition")
            return original_open(path, *args, **kwargs)

        with patch.object(contrast, "source_hashes", return_value=SOURCE_ID), \
             patch.object(contrast, "environment", return_value=ENVIRONMENT), \
             patch.object(contrast, "run_strategy", side_effect=strategy), \
             patch.object(Path, "open", protected_open), redirect_stdout(io.StringIO()):
            return contrast.compare(study, self.root / name)

    def test_build_freezes_forecasts_and_fits_only_disjoint_components(self):
        study, report = self.build()
        fit_groups = {report["groups"][i] for i in report["fit_indices"]}
        verify_groups = {report["groups"][i] for i in report["verify_indices"]}
        self.assertFalse(fit_groups & verify_groups)
        self.assertEqual(set(report["fit_indices"]) | set(report["verify_indices"]), set(range(len(self.rows))))
        self.assertEqual(len(self.predictor_fits), 1)
        self.assertEqual(set(self.predictor_fits[0][2]), fit_groups)
        self.assertTrue(self.predictor_predictions)
        self.assertTrue(all(set(groups) == verify_groups for groups in self.predictor_predictions))
        pair = self.pairs[0]
        self.assertEqual(pair.first_verify_registration["phase"], "forecasts_frozen_before_verification")
        self.assertEqual(pair.first_verify_registration["forecasts_sha256"], report["forecasts_sha256"])
        for call in pair.calls:
            if call["unknown"] and not call["registered"]:
                self.assertTrue(set(call["inputs"]) <= set(report["fit_indices"]))
        self.assertEqual(report["phase"], "complete")
        self.assertTrue((study / "responses.npy").exists())

    def test_verification_labels_cannot_change_candidates_or_predictor_fit(self):
        first, a = self.build("first")
        fit_features, fit_events, fit_groups = copy.deepcopy(self.predictor_fits[0])
        for row in self.rows:
            if contrast.bucket(row["group"]):
                row["label"] = 1 - row["label"]
        self.write_case()
        second, b = self.build("second")
        self.assertEqual(a["candidates"], b["candidates"])
        np.testing.assert_array_equal(fit_features, self.predictor_fits[1][0])
        self.assertEqual(fit_groups, self.predictor_fits[1][2])
        for key in fit_events:
            np.testing.assert_array_equal(fit_events[key], self.predictor_fits[1][1][key])
        with np.load(first / "forecasts.npz") as old, np.load(second / "forecasts.npz") as new:
            for name in old.files:
                np.testing.assert_array_equal(old[name], new[name])

    def test_all_verified_policies_agree_and_submission_passes_checker(self):
        study, report = self.build()
        result = self.compare(study)
        selected = [result["strategies"][mode]["execution"]["candidate"]
                    for mode in contrast.MODES if mode != "fit_only"]
        self.assertTrue(all(c == selected[0] for c in selected))
        self.assertTrue(result["eligible_costly_candidates"])
        full = result["strategies"]["full"]["simulated_additional_forward_examples"]
        self.assertEqual(full, len(result["eligible_costly_candidates"]) * len(report["verify_indices"]))
        for mode in contrast.MODES:
            self.assertLessEqual(result["strategies"][mode]["simulated_additional_forward_examples"], full)
        with patch.object(runner, "source_hashes", return_value=SOURCE_ID), \
             patch.object(runner, "environment", return_value=ENVIRONMENT), \
             patch.object(runner, "open_target", side_effect=lambda *a, **k: FakeTarget(
                 self.manifest, self.rows + self.check_rows, study, healthy=k["healthy"])), \
             redirect_stdout(io.StringIO()):
            checked = runner.check(self.case, self.root / "comparison.json", self.root / "checked.json")
        self.assertTrue(all(row["status"] == "checked" for row in checked["strategies"].values()))

    def test_analytical_queries_are_free_and_threshold_counts_use_decision_rule(self):
        study, report = self.build()
        records = {}

        def observing_strategy(source, handler, **limits):
            description = handler("describe", {})
            entries = handler("examples", {"indices": list(range(min(16, len(report["candidates"]))))})["examples"]
            for start in range(16, len(report["candidates"]), 16):
                entries += handler("examples", {"indices": list(range(start, min(start + 16, len(report["candidates"]))))})["examples"]
            for entry in entries:
                if entry["analytic"]:
                    observed = handler("evaluate", {"candidate": {"id": entry["index"]}})
                    self.assertEqual({k: observed[k] for k in ("recovered", "losses")}, entry["verification"])
                if entry["candidate"]["kind"] == "threshold":
                    records[entry["index"]] = entry
            return trusted_strategy(source, handler, **limits)

        result = self.compare(study, strategy=observing_strategy)
        self.assertTrue(records, "Fixture must generate a nondefault threshold")
        for method in contrast.MODES:
            for event in result["strategies"][method]["trace"]:
                if contrast.analytical(report["candidates"][event["candidate_id"]]):
                    self.assertEqual(event["additional_forward_examples"], 0)
        matrix = np.load(study / "responses.npy")
        fit, verify = report["fit_indices"], report["verify_indices"]
        for cid, entry in records.items():
            threshold = entry["candidate"]["threshold"]
            normalized = matrix[cid].astype(np.float64)
            pred = (normalized[:, 1] / normalized.sum(1) > threshold).astype(int)
            self.assertTrue(np.any(pred != matrix[cid].argmax(1)))
            labels = np.array([r["label"] for r in self.rows])
            with np.load(study / "endpoints.npz") as endpoints:
                ref, new = (endpoints[k].argmax(1) for k in ("reference", "updated"))
            self.assertEqual(entry["fit"], contrast.counts(labels[fit], ref[fit], new[fit], pred[fit]))
            self.assertEqual(entry["verification"], contrast.counts(labels[verify], ref[verify], new[verify], pred[verify]))

    def test_changed_matrix_and_artifacts_are_rejected(self):
        study, _ = self.build()
        for filename in ("responses.npy", "forecasts.npz", "predictor.json", "endpoints.npz", "protocol.json"):
            with self.subTest(filename=filename):
                path = study / filename
                original = path.read_bytes()
                path.write_bytes(original + b"tamper")
                with patch.object(contrast, "source_hashes", return_value=SOURCE_ID), \
                     patch.object(contrast, "environment", return_value=ENVIRONMENT):
                    with self.assertRaisesRegex(ValueError, "Changed study artifact"):
                        contrast.load_study(study)
                path.write_bytes(original)

    def test_frozen_transferred_predictor_is_used_without_refitting(self):
        first, _ = self.build("source-study")
        frozen = first / "predictor.json"
        frozen_hash = digest(frozen)
        second, report = self.build("transfer-study", transfer_model=frozen)
        self.assertEqual(len(self.predictor_fits), 2, "Only each local predictor should be fitted")
        self.assertEqual(digest(frozen), frozen_hash)
        self.assertEqual(report["protocol"]["transfer_model_sha256"], frozen_hash)
        with np.load(second / "forecasts.npz") as forecasts:
            self.assertIn("transfer_logistic_harm", forecasts.files)
            self.assertIn("transfer_logistic_recovery", forecasts.files)
        result = self.compare(second)
        self.assertEqual(result["strategies"]["transfer"]["execution"]["candidate"],
                         result["strategies"]["full"]["execution"]["candidate"])

    def test_healthy_no_regression_study_completes_and_abstains(self):
        study, report = self.build(healthy=True)
        self.assertTrue(report["unknown_candidates"])
        self.assertEqual(report["predictor_fit"]["heads"]["harm"]["status"], "constant_outcome")
        self.assertEqual(report["predictor_fit"]["heads"]["recovery"]["status"], "no_support")
        compared = self.compare(study)
        unchanged = report["candidates"][report["unchanged_id"]]
        for mode in contrast.MODES:
            self.assertEqual(compared["strategies"][mode]["execution"]["candidate"], unchanged)

    def test_live_reversed_query_order_uses_canonical_batches_counts_and_resets(self):
        study, report = self.build()
        compared = self.compare(study)
        # Ordering changes, while each actual minibatch must retain its rows.
        for query in compared["strategies"]["full"]["trace"]:
            query["batches"].reverse()
        reordered = self.root / "reordered.json"
        write_json(reordered, compared)
        pair = MinimalLivePair(self.manifest, self.rows + self.check_rows, study)
        with patch.object(contrast, "source_hashes", return_value=SOURCE_ID), \
             patch.object(contrast, "environment", return_value=ENVIRONMENT), \
             patch.object(contrast, "open_target", return_value=pair):
            result = contrast.live(self.case, study, reordered, "full", self.root / "live.json")
        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["restored_updated_state"])
        self.assertEqual(pair.forward_examples,
                         compared["strategies"]["full"]["simulated_additional_forward_examples"])
        verify = report["verify_indices"]
        size = report["batch_size"]
        canonical_batches = [verify[i:i + size] for i in range(0, len(verify), size)]
        self.assertEqual(pair.ordinary_batches[:len(canonical_batches)], list(reversed(canonical_batches)))
        self.assertTrue(all(batch in canonical_batches for batch in pair.ordinary_batches))
        self.assertIsNone(pair.current)
        self.assertTrue(torch.equal(pair.model.weight, pair.updated["weight"]))
        self.assertLessEqual(result["max_abs_probability_error"], 1e-6)

    def test_live_source_guard_rejects_changed_comparison_before_target_load(self):
        study, _ = self.build()
        compared = self.compare(study)
        compared["source_sha256"] = {"different": "source"}
        changed = self.root / "changed-comparison.json"
        write_json(changed, compared)
        with patch.object(contrast, "source_hashes", return_value=SOURCE_ID), \
             patch.object(contrast, "environment", return_value=ENVIRONMENT), \
             patch.object(contrast, "open_target", side_effect=AssertionError("Target loaded before source validation")):
            with self.assertRaisesRegex(ValueError, "Comparison differs from the frozen study"):
                contrast.live(self.case, study, changed, "full", self.root / "live.json")


if __name__ == "__main__":
    unittest.main()
