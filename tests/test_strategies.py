"""Baseline selection tests use the independent checker and synthetic predictions."""

import copy
from pathlib import Path
import unittest

from quiblet.checking import score_case


STRATEGIES = Path(__file__).resolve().parents[1] / "strategies"
UNCHANGED = {"kind": "weights", "alpha": 1.0, "blocks": {}}


def load_strategy(name):
    namespace = {}
    source = (STRATEGIES / (name + ".py")).read_text()
    exec(compile(source, name + ".py", "exec"), namespace)
    return namespace["investigate"]


class FakeAPI:
    labels = [0, 0, 0, 0, 0, 0]
    reference = [0, 0, 0, 1, 1, 0]
    updated = [1, 1, 1, 0, 0, 0]

    def __init__(self, predict, blocks=()):
        self.predict = predict
        self.blocks = list(blocks)
        self.evaluated = []
        self.descriptions = 0

    def score(self, predictions):
        return score_case(self.labels, self.reference, self.updated, predictions)

    def describe(self):
        self.descriptions += 1
        return {
            "blocks": self.blocks,
            "reference": self.score(self.reference),
            "updated": self.score(self.updated),
        }

    def evaluate(self, candidate):
        self.evaluated.append(copy.deepcopy(candidate))
        return self.score(self.predict(candidate))


class StrategyTests(unittest.TestCase):
    def test_endpoint_controls_make_no_calls(self):
        self.assertEqual(load_strategy("unchanged")(None), UNCHANGED)
        self.assertEqual(load_strategy("rollback")(None), {
            "kind": "weights", "alpha": 0.0, "blocks": {},
        })

    def test_grid_rejects_losses_and_prefers_nearer_updated_tie(self):
        def predict(candidate):
            alpha = candidate["alpha"]
            if alpha == 0.0:
                return FakeAPI.reference
            if alpha == 0.5:
                return [0, 0, 0, 1, 0, 0]  # More recovery, but loses adaptation.
            if alpha == 0.7:
                return [0, 0, 0, 0, 0, 1]  # More recovery, but damages a control.
            if alpha in (0.8, 0.9):
                return [0, 1, 1, 0, 0, 0]
            return FakeAPI.updated

        for name in ("interpolation", "ensemble", "block_search"):
            with self.subTest(name=name):
                api = FakeAPI(predict)
                result = load_strategy(name)(api)
                self.assertEqual(result["alpha"], 0.9)
                self.assertEqual(result["kind"], "ensemble" if name == "ensemble" else "weights")
                self.assertEqual(len(api.evaluated), 11)
                self.assertEqual([c["alpha"] for c in api.evaluated], [n / 10 for n in range(11)])

    def test_no_recovery_abstains_without_an_unnecessary_ensemble(self):
        for name in ("interpolation", "ensemble", "block_search"):
            with self.subTest(name=name):
                api = FakeAPI(lambda candidate: FakeAPI.updated, ("a", "b"))
                self.assertEqual(load_strategy(name)(api), UNCHANGED)

    def test_no_preserving_repair_abstains(self):
        def predict(candidate):
            if candidate["alpha"] == 1:
                return FakeAPI.updated
            return [0, 0, 0, 1, 0, 0]

        for name in ("interpolation", "ensemble", "block_search"):
            with self.subTest(name=name):
                self.assertEqual(load_strategy(name)(FakeAPI(predict)), UNCHANGED)

    def test_block_search_crosses_an_infeasible_intermediate(self):
        class ManyGainsAPI(FakeAPI):
            labels = [0] * 11
            reference = [0, 0, 0] + [1] * 7 + [0]
            updated = [1, 1, 1] + [0] * 8

        def predict(candidate):
            a = candidate["blocks"].get("a", candidate["alpha"])
            b = candidate["blocks"].get("b", candidate["alpha"])
            if a == 0 and b == 0.5:
                return [0] * 11
            if a == 0 and b == 1:
                return [0, 0, 1, 1] + [0] * 7  # Useful but temporarily infeasible.
            if candidate["alpha"] == 0 and not candidate["blocks"]:
                return ManyGainsAPI.reference
            return ManyGainsAPI.updated

        api = ManyGainsAPI(predict, ("a", "b"))
        result = load_strategy("block_search")(api)
        self.assertEqual([result["blocks"].get(name, result["alpha"]) for name in api.blocks], [0, 0.5])
        self.assertTrue(api.score(predict(result))["observed_pareto_improvement"])
        self.assertTrue(any(c["blocks"] and api.score(predict(c))["gain_losses"] for c in api.evaluated))

    def test_block_search_abstains_early_without_observed_regressions(self):
        class HealthyAPI(FakeAPI):
            reference = FakeAPI.updated

        api = HealthyAPI(lambda candidate: FakeAPI.updated, ("a", "b"))
        self.assertEqual(load_strategy("block_search")(api), UNCHANGED)
        self.assertEqual(api.descriptions, 1)
        self.assertEqual(api.evaluated, [])

    def test_block_search_does_not_invent_an_absent_gain_requirement(self):
        class NoGainsAPI(FakeAPI):
            reference = FakeAPI.labels

        api = NoGainsAPI(lambda candidate: FakeAPI.labels if candidate["alpha"] == 0 else FakeAPI.updated)
        self.assertEqual(load_strategy("block_search")(api)["alpha"], 0)

    def test_block_search_budget_bounds_and_semantic_deduplication(self):
        blocks = ["layer." + str(index) for index in range(14)]
        api = FakeAPI(lambda candidate: FakeAPI.updated, blocks)
        result = load_strategy("block_search")(api)
        self.assertEqual(result, UNCHANGED)
        self.assertEqual(len(api.evaluated), 39)
        self.assertEqual(len(api.evaluated) + api.descriptions, 40)
        effective = [tuple(c["blocks"].get(name, c["alpha"]) for name in blocks) for c in api.evaluated]
        self.assertEqual(len(effective), len(set(effective)))
        self.assertTrue(all(0 <= value <= 1 for values in effective for value in values))
        changed_blocks = {name for c in api.evaluated for name in c["blocks"]}
        self.assertEqual(changed_blocks, set(blocks))

    def test_evaluation_failures_propagate(self):
        class BrokenAPI(FakeAPI):
            def evaluate(self, candidate):
                raise RuntimeError("target failed")

        for name in ("interpolation", "ensemble", "block_search"):
            with self.subTest(name=name), self.assertRaisesRegex(RuntimeError, "target failed"):
                load_strategy(name)(BrokenAPI(lambda candidate: FakeAPI.updated))


if __name__ == "__main__":
    unittest.main()
