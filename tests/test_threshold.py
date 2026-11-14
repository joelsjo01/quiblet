"""Decision-threshold baseline tests against independent cohort scoring."""

import copy
import math
from pathlib import Path
import unittest

from quiblet.checking import score_case


SOURCE = Path(__file__).resolve().parents[1] / "strategies" / "threshold.py"
UNCHANGED = {"kind": "weights", "alpha": 1.0, "blocks": {}}


def investigate(api):
    namespace = {}
    exec(compile(SOURCE.read_text(), str(SOURCE), "exec"), namespace)
    return namespace["investigate"](api)


class ThresholdAPI:
    def __init__(self, positives, labels, reference, probabilities=None):
        probabilities = probabilities or [[1 - probability, probability] for probability in positives]
        self.positives = [row[1] / (row[0] + row[1]) for row in probabilities]
        self.labels = labels
        self.reference = reference
        self.updated = [int(row[1] > row[0]) for row in probabilities]
        self.calls = []
        self.observation = self.score(self.updated)
        self.observation.update({
            "probabilities": probabilities,
            "labels": labels,
            "reference_predictions": reference,
            "updated_predictions": self.updated,
        })

    def score(self, predictions):
        return score_case(self.labels, self.reference, self.updated, predictions)

    def evaluate(self, candidate):
        if candidate != UNCHANGED or self.calls:
            raise AssertionError("Threshold fitting requires exactly one updated-model evaluation")
        self.calls.append(copy.deepcopy(candidate))
        return self.observation

    def selected_score(self, candidate):
        if candidate == UNCHANGED:
            return self.score(self.updated)
        return self.score([int(probability > candidate["threshold"]) for probability in self.positives])


class ThresholdTests(unittest.TestCase):
    def test_recovers_regression_preserving_gains_and_stable_examples(self):
        api = ThresholdAPI([0.4, 0.9, 0.1], [1, 1, 0], [1, 0, 0])
        before = copy.deepcopy(api.observation)
        result = investigate(api)
        self.assertEqual(result, {"kind": "threshold", "threshold": 0.25})
        score = api.selected_score(result)
        self.assertEqual(score["cohorts"]["regression"]["candidate_correct"], 1)
        self.assertEqual(score["gain_losses"], 0)
        self.assertEqual(score["both_correct_losses"], 0)
        self.assertTrue(score["observed_pareto_improvement"])
        self.assertEqual(api.calls, [UNCHANGED])
        self.assertEqual(api.observation, before)

    def test_maximizes_recovery_before_distance_to_default(self):
        api = ThresholdAPI([0.35, 0.45, 0.1, 0.9], [1, 1, 0, 1], [1, 1, 0, 0])
        result = investigate(api)
        self.assertAlmostEqual(result["threshold"], 0.225)
        self.assertEqual(api.selected_score(result)["cohorts"]["regression"]["candidate_correct"], 2)

    def test_recovery_that_discards_a_gain_is_rejected(self):
        api = ThresholdAPI([0.4, 0.4], [1, 0], [1, 1])
        self.assertEqual(investigate(api), UNCHANGED)

    def test_recovery_that_damages_a_both_correct_control_is_rejected(self):
        api = ThresholdAPI([0.4, 0.4], [1, 0], [1, 0])
        self.assertEqual(investigate(api), UNCHANGED)

    def test_equal_recovery_prefers_threshold_closest_to_default(self):
        api = ThresholdAPI([0.1, 0.4, 0.6, 0.9], [0, 1, 0, 1], [0, 1, 0, 0])
        # 0.25 and 0.75 each recover one example at equal distance; smaller wins.
        self.assertEqual(investigate(api), {"kind": "threshold", "threshold": 0.25})

    def test_probability_tie_at_half_predicts_negative(self):
        api = ThresholdAPI([0.5, 0.8, 0.2], [1, 1, 0], [1, 0, 0])
        self.assertEqual(api.updated, [0, 1, 0])
        result = investigate(api)
        self.assertAlmostEqual(result["threshold"], 0.35)
        self.assertTrue(api.selected_score(result)["observed_pareto_improvement"])

    def test_noncomplementary_float32_pair_does_not_make_half_a_fake_repair(self):
        api = ThresholdAPI([0.5, 0.9], [0, 1], [0, 0], probabilities=[
            [0.4999999701976776, 0.5], [0.1, 0.9],
        ])
        self.assertEqual(api.updated, [1, 1])
        result = investigate(api)
        self.assertGreater(result["threshold"], 0.5)
        self.assertLess(result["threshold"], 0.9)
        self.assertTrue(api.selected_score(result)["observed_pareto_improvement"])

    def test_adjacent_float_midpoint_does_not_skip_a_preserving_partition(self):
        lower = math.nextafter(0.5, 1.0)
        upper = math.nextafter(lower, 1.0)
        api = ThresholdAPI([lower, upper], [0, 1], [0, 0])
        result = investigate(api)
        self.assertEqual(result, {"kind": "threshold", "threshold": lower})
        self.assertTrue(api.selected_score(result)["observed_pareto_improvement"])

    def test_boundary_intervals_allow_all_positive_or_all_negative(self):
        for probability, label, expected in ((0.4, 1, 0.2), (0.6, 0, 0.8)):
            with self.subTest(probability=probability):
                result = investigate(ThresholdAPI([probability], [label], [label]))
                self.assertAlmostEqual(result["threshold"], expected)
                self.assertTrue(0 < result["threshold"] < 1)

    def test_exact_zero_or_one_cannot_be_flipped_by_an_allowed_threshold(self):
        for probability, label in ((0.0, 1), (1.0, 0)):
            with self.subTest(probability=probability):
                self.assertEqual(investigate(ThresholdAPI([probability], [label], [label])), UNCHANGED)

    def test_only_improving_both_wrong_examples_still_abstains(self):
        api = ThresholdAPI([0.4, 0.9], [1, 1], [0, 0])
        self.assertEqual(investigate(api), UNCHANGED)

    def test_reordering_examples_does_not_change_selection(self):
        values = ([0.4, 0.9, 0.1], [1, 1, 0], [1, 0, 0])
        original = investigate(ThresholdAPI(*values))
        reordered = investigate(ThresholdAPI(*(list(reversed(items)) for items in values)))
        self.assertEqual(original, reordered)

    def test_tool_failure_is_not_silently_relabelled_as_abstention(self):
        class BrokenAPI:
            def evaluate(self, candidate):
                raise RuntimeError("target failed")

        with self.assertRaisesRegex(RuntimeError, "target failed"):
            investigate(BrokenAPI())


if __name__ == "__main__":
    unittest.main()
