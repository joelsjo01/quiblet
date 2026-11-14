"""Racing must preserve exhaustive selection, not just save target calls."""

import copy
import json
from pathlib import Path
import random
import unittest

from quiblet.checking import score_case
from quiblet.sandbox import MAX_MESSAGE, MAX_OUTPUT


STRATEGIES = Path(__file__).resolve().parents[1] / "strategies"
UNCHANGED = {"kind": "weights", "alpha": 1.0, "blocks": {}}


def strategy(name):
    namespace = {}
    source = (STRATEGIES / f"{name}.py").read_text()
    exec(compile(source, f"{name}.py", "exec"), namespace)
    return namespace["investigate"]


class PredictionTableAPI:
    def __init__(self, labels, reference, updated, interiors=None):
        self.labels = list(labels)
        self.reference = list(reference)
        self.updated = list(updated)
        self.table = {step: list(updated) for step in range(11)}
        self.table.update({step: list(values) for step, values in (interiors or {}).items()})
        self.table[0], self.table[10] = list(reference), list(updated)
        self.calls = []
        self.descriptions = 0
        self.physical_examples = 0

    def describe(self):
        self.descriptions += 1
        return {
            "n_examples": len(self.labels),
            "updated": score_case(self.labels, self.reference, self.updated, self.updated),
        }

    def evaluate(self, candidate, indices=None):
        assert candidate["kind"] == "weights" and candidate["blocks"] == {}
        step = round(candidate["alpha"] * 10)
        assert candidate["alpha"] == step / 10 and 0 <= step <= 10
        paged = indices is not None
        indices = list(range(len(self.labels))) if indices is None else list(indices)
        assert indices and len(indices) == len(set(indices))
        assert not paged or len(indices) <= 128
        self.calls.append((step, indices))
        if step not in (0, 10):
            self.physical_examples += len(indices)
        arrays = [[values[index] for index in indices]
                  for values in (self.labels, self.reference, self.updated, self.table[step])]
        score = score_case(*arrays)
        if paged:
            score.update(dict(zip(
                ("labels", "reference_predictions", "updated_predictions", "predictions"), arrays)))
            score["indices"] = indices
        return score


class RacingTests(unittest.TestCase):
    def compare(self, api):
        exhaustive = copy.deepcopy(api)
        expected = strategy("interpolation")(exhaustive)
        actual = strategy("racing_interpolation")(api)
        self.assertEqual(actual, expected)
        return actual, exhaustive

    def test_same_grid_selection_rejects_both_loss_types_and_breaks_ties(self):
        labels = [0] * 6
        reference = [0, 0, 0, 1, 1, 0]
        updated = [1, 1, 1, 0, 0, 0]
        api = PredictionTableAPI(labels, reference, updated, {
            5: [0, 0, 0, 1, 0, 0],
            7: [0, 0, 0, 0, 0, 1],
            8: [0, 1, 1, 0, 0, 0],
            9: [0, 1, 1, 0, 0, 0],
        })
        result, _ = self.compare(api)
        self.assertEqual(result["alpha"], 0.9)
        self.assertFalse(any(step == 0 for step, _ in api.calls))

    def test_late_failure_rejects_and_becomes_an_early_counterexample(self):
        labels = [0] * 400
        reference = [0] * 400
        updated = [0] * 400
        reference[2] = 1  # Gain, and an initially known rollback counterexample.
        updated[1] = updated[6] = 1  # Regressions.
        invalid = labels.copy()
        invalid[398] = 1  # Violation late in the protected cohort.
        valid = updated.copy()
        valid[1] = 0
        api = PredictionTableAPI(labels, reference, updated, {5: invalid, 6: invalid, 7: valid})
        result, _ = self.compare(api)
        self.assertEqual(result["alpha"], 0.7)
        fifth = [indices for step, indices in api.calls if step == 5]
        sixth = [indices for step, indices in api.calls if step == 6]
        self.assertGreater(len(fifth), 2)
        self.assertIn(398, fifth[-1])
        self.assertEqual(sixth, [[2, 398]])
        # No regression-only page is queried after the preservation failure.
        self.assertFalse({1, 6} & {index for page in fifth for index in page})

    def test_survivors_cover_all_examples_once_and_rejected_pages_never_overlap(self):
        labels = [0] * 389
        reference = [0 if index % 3 else 1 for index in range(389)]
        updated = [1 if index % 3 == 1 else 0 for index in range(389)]
        repaired = updated.copy()
        repaired[1] = 0
        api = PredictionTableAPI(labels, reference, updated, {8: repaired, 9: repaired})
        self.compare(api)
        for step in range(1, 11):
            with self.subTest(step=step):
                seen = [index for evaluated, page in api.calls if evaluated == step for index in page]
                self.assertEqual(len(seen), len(set(seen)))
                # All interior candidates here preserve the protected cohort.
                self.assertEqual(set(seen), set(range(389)))

    def test_no_regression_abstains_from_description_without_queries(self):
        for reference, updated in (([0, 1], [0, 1]), ([1, 1], [0, 1])):
            with self.subTest(reference=reference):
                api = PredictionTableAPI([0, 0], reference, updated, {4: [0, 0]})
                result, _ = self.compare(api)
                self.assertEqual(result, UNCHANGED)
                self.assertEqual(api.calls, [])
                self.assertEqual(api.descriptions, 1)

    def test_endpoint_page_limit_of_sixteen_does_not_limit_candidate_predictions(self):
        class SmallPagesAPI(PredictionTableAPI):
            def describe(self):
                return {**super().describe(), "observation_page_size": 16}

            def evaluate(self, candidate, indices=None):
                if indices is not None and candidate["alpha"] == 1:
                    assert len(indices) <= 16
                result = super().evaluate(candidate, indices)
                if indices is not None and len(indices) > 16:
                    for key in ("labels", "reference_predictions", "updated_predictions"):
                        result.pop(key)
                return result

        labels = [0] * 75
        reference = [0 if index % 3 else 1 for index in range(75)]
        updated = [1 if index % 3 == 1 else 0 for index in range(75)]
        repaired = updated.copy()
        repaired[1] = 0
        api = SmallPagesAPI(labels, reference, updated, {8: repaired, 9: repaired})
        result, _ = self.compare(api)
        self.assertEqual(result["alpha"], 0.9)
        self.assertTrue(all(len(indices) <= 16 for step, indices in api.calls if step == 10))
        self.assertTrue(any(len(indices) > 16 for step, indices in api.calls if step != 10))
        for step in range(1, 11):
            seen = [index for evaluated, page in api.calls if evaluated == step for index in page]
            self.assertEqual(len(seen), 75)
            self.assertEqual(set(seen), set(range(75)))

    def test_five_thousand_surviving_examples_fit_wire_and_call_limits(self):
        class SmallPagesAPI(PredictionTableAPI):
            def describe(self):
                return {**super().describe(), "observation_page_size": 16}

        labels = [0] * 5000
        updated = labels.copy()
        updated[0] = 1
        api = SmallPagesAPI(labels, labels, updated)
        selected, _ = self.compare(api)
        self.assertEqual(selected["alpha"], 0.0)
        requests = [{"type": "ready"}, {"type": "call", "id": 1, "method": "describe", "args": {}}]
        for identifier, (step, indices) in enumerate(api.calls, start=2):
            requests.append({"type": "call", "id": identifier, "method": "evaluate", "args": {
                "candidate": {"kind": "weights", "alpha": step / 10, "blocks": {}}, "indices": indices}})
        requests.append({"type": "result", "candidate": selected})
        encoded = [(json.dumps(message, allow_nan=False, separators=(",", ":")) + "\n").encode()
                   for message in requests]
        self.assertLessEqual(api.descriptions + len(api.calls), 1024)
        self.assertTrue(all(len(message) <= MAX_MESSAGE + 1 for message in encoded))
        self.assertLess(sum(map(len, encoded)), MAX_OUTPUT)

    def test_no_gain_can_select_rollback_but_still_checks_closer_ties(self):
        for interiors, expected in (({}, 0.0), ({9: [0, 0, 1]}, 0.9)):
            with self.subTest(expected=expected):
                api = PredictionTableAPI([0, 0, 0], [0, 0, 1], [1, 0, 1], interiors)
                result, _ = self.compare(api)
                self.assertEqual(result["alpha"], expected)

    def test_early_rejection_reduces_physical_work_without_changing_selection(self):
        labels = [0] * 600
        reference = labels.copy()
        reference[250] = 1
        updated = labels.copy()
        updated[500] = 1
        invalid = labels.copy()
        invalid[250] = 1
        api = PredictionTableAPI(labels, reference, updated, {step: invalid for step in range(1, 10)})
        result, exhaustive = self.compare(api)
        self.assertEqual(result, UNCHANGED)
        self.assertEqual(api.physical_examples, 9)
        self.assertEqual(exhaustive.physical_examples, 9 * 600)
        self.assertEqual(sum(len(page) for step, page in api.calls if step == 10), 600)

    def test_equivalence_with_mixed_labels_cohort_orders_and_partial_last_pages(self):
        for seed in range(8):
            for count in (17, 129, 301):
                with self.subTest(seed=seed, count=count):
                    rng = random.Random(seed * 1000 + count)
                    labels = [rng.randrange(3) for _ in range(count)]
                    reference = [rng.randrange(3) for _ in range(count)]
                    updated = [rng.randrange(3) for _ in range(count)]
                    table = {step: [rng.randrange(3) for _ in range(count)] for step in range(1, 10)}
                    for step in (3, 8):
                        table[step] = [label if new == label or rng.random() < 0.5 else new
                                       for label, new in zip(labels, updated)]
                    api = PredictionTableAPI(labels, reference, updated, table)
                    expected, _ = self.compare(api)
                    order = list(range(count))
                    rng.shuffle(order)
                    permuted = PredictionTableAPI(
                        *[[values[index] for index in order] for values in (labels, reference, updated)],
                        {step: [values[index] for index in order] for step, values in table.items()},
                    )
                    selected, _ = self.compare(permuted)
                    self.assertEqual(selected, expected)

    def test_failures_and_incomplete_pages_cannot_produce_a_certified_candidate(self):
        class FailedAPI(PredictionTableAPI):
            def evaluate(self, candidate, indices=None):
                raise RuntimeError("target failed")

        class TruncatedAPI(PredictionTableAPI):
            def evaluate(self, candidate, indices=None):
                result = super().evaluate(candidate, indices)
                result["predictions"] = result["predictions"][:-1]
                return result

        for api_class, error in ((FailedAPI, RuntimeError), (TruncatedAPI, ValueError)):
            with self.subTest(api=api_class.__name__), self.assertRaises(error):
                strategy("racing_interpolation")(api_class([0, 0], [0, 1], [1, 0]))


if __name__ == "__main__":
    unittest.main()
