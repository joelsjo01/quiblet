import json
import unittest

from quiblet.checking import score_case


class ScoreCaseTests(unittest.TestCase):
    def setUp(self):
        self.labels = [0] * 9
        self.reference = [0, 0, 1, 1, 1, 0, 0, 1, 1]
        self.updated = [1, 1, 0, 0, 0, 0, 0, 1, 1]
        self.repair = [0, 1, 0, 0, 0, 0, 0, 0, 1]

    def score(self, candidate=None, **kwargs):
        return score_case(
            self.labels,
            self.reference,
            self.updated,
            self.repair if candidate is None else candidate,
            **kwargs,
        )

    def test_repair_recovers_regression_without_sacrificing_gains(self):
        result = self.score()
        self.assertTrue(result["observed_pareto_improvement"])
        self.assertEqual(result["correct_counts"], {"reference": 4, "updated": 5, "candidate": 7})
        self.assertEqual(
            {name: cohort["size"] for name, cohort in result["cohorts"].items()},
            {"regression": 2, "gain": 3, "both_correct": 2, "both_wrong": 2},
        )
        self.assertEqual(result["recovery_fraction"], 0.5)
        self.assertEqual(result["retained_gain_fraction"], 1.0)
        paired = result["paired_accuracy_changes"]["candidate_vs_updated"]
        self.assertEqual((paired["gained_correct"], paired["lost_correct"]), (2, 0))
        self.assertAlmostEqual(paired["accuracy_delta"], 2 / 9)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)

    def test_higher_accuracy_cannot_compensate_for_lost_adaptation(self):
        candidate = self.repair.copy()
        candidate[2] = 1
        result = self.score(candidate)
        self.assertGreater(result["accuracies"]["candidate"], result["accuracies"]["updated"])
        self.assertEqual(result["gain_losses"], 1)
        self.assertFalse(result["observed_pareto_improvement"])

    def test_new_damage_to_stable_correct_examples_fails(self):
        candidate = self.repair.copy()
        candidate[5] = 1
        result = self.score(candidate)
        self.assertEqual(result["both_correct_losses"], 1)
        self.assertFalse(result["observed_pareto_improvement"])

    def test_full_rollback_is_not_selective_repair(self):
        result = self.score(self.reference)
        self.assertEqual(result["recovery_fraction"], 1.0)
        self.assertEqual(result["retained_gain_fraction"], 0.0)
        self.assertFalse(result["observed_pareto_improvement"])

    def test_cohorts_do_not_depend_on_candidate(self):
        first = self.score()
        second = self.score([0] * 9)
        self.assertEqual(
            [cohort["size"] for cohort in first["cohorts"].values()],
            [cohort["size"] for cohort in second["cohorts"].values()],
        )

    def test_healthy_control_cannot_be_reported_as_repaired_regression(self):
        result = score_case([0, 1, 2], [0, 0, 2], [0, 0, 2], [0, 1, 2])
        self.assertTrue(result["healthy_control"])
        self.assertTrue(result["no_observed_regressions"])
        self.assertIsNone(result["recovery_fraction"])
        self.assertIsNone(result["retained_gain_fraction"])
        self.assertIsNone(result["cohorts"]["gain"]["candidate_accuracy_wilson95"])
        self.assertFalse(result["observed_pareto_improvement"])

    def test_no_regression_is_distinct_from_identical_endpoint_predictions(self):
        result = score_case([0, 1], [0, 0], [0, 1], [0, 1])
        self.assertTrue(result["no_observed_regressions"])
        self.assertFalse(result["healthy_control"])
        self.assertFalse(result["observed_pareto_improvement"])

    def test_empty_gain_cohort_is_undefined_not_zero(self):
        result = score_case([0, 0], [0, 0], [1, 0], [0, 0])
        self.assertIsNone(result["retained_gain_fraction"])
        self.assertEqual(result["recovery_fraction"], 1.0)
        self.assertTrue(result["observed_pareto_improvement"])

    def test_abstention_and_attempted_edit_are_distinct_even_with_same_predictions(self):
        abstention = self.score(self.updated, intervened=False)
        attempted = self.score(self.updated, intervened=True)
        self.assertTrue(abstention["abstained"])
        self.assertFalse(attempted["abstained"])
        self.assertEqual(attempted["prediction_changes"], 0)
        self.assertFalse(attempted["observed_pareto_improvement"])
        with self.assertRaises(ValueError):
            self.score(intervened=False)

    def test_wilson_interval_has_sampling_uncertainty_at_boundaries(self):
        result = self.score()
        low, high = result["cohorts"]["regression"]["candidate_accuracy_wilson95"]
        self.assertAlmostEqual(low, 0.09453120573423074)
        self.assertAlmostEqual(high, 0.9054687942657693)
        low, high = result["cohorts"]["gain"]["candidate_accuracy_wilson95"]
        self.assertLess(low, 1.0)
        self.assertAlmostEqual(high, 1.0)
        lost = self.score(self.reference)
        low, high = lost["cohorts"]["gain"]["candidate_accuracy_wilson95"]
        self.assertAlmostEqual(low, 0.0)
        self.assertGreater(high, 0.0)

    def test_rejects_empty_mismatched_and_noninteger_inputs(self):
        with self.assertRaises(ValueError):
            score_case([], [], [], [])
        for index in range(4):
            arrays = [[0], [0], [0], [0]]
            arrays[index] = [0, 1]
            with self.subTest(index=index), self.assertRaises(ValueError):
                score_case(*arrays)
            for invalid in (True, 0.0, "0", None):
                arrays = [[0], [0], [0], [0]]
                arrays[index] = [invalid]
                with self.subTest(index=index, invalid=invalid), self.assertRaises(TypeError):
                    score_case(*arrays)
        with self.assertRaises(TypeError):
            self.score(intervened=1)


if __name__ == "__main__":
    unittest.main()
