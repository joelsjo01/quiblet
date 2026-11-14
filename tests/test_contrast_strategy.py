"""Batch ordering changes cost, never completed finite-set selection."""

import copy
import json
from pathlib import Path
import random
import unittest

from quiblet.sandbox import MAX_MESSAGE, MAX_OUTPUT


SOURCE = Path(__file__).resolve().parents[1] / "strategies" / "contrast_verify.py"
VERIFIED_MODES = ("full", "uniform", "contrast", "density", "counterexample", "predictor", "transfer")
UNCHANGED = {"kind": "weights", "alpha": 1.0, "blocks": {}}


def investigate(api):
    namespace = {}
    exec(compile(SOURCE.read_text(), str(SOURCE), "exec"), namespace)
    return namespace["investigate"](api)


def entry(index, recovered=0, losses=0, *, analytic=False, tie=None, risk=None):
    return {
        "index": index,
        "candidate": UNCHANGED.copy() if index == 0 else {
            "kind": "weights", "alpha": index / 100, "blocks": {}},
        "fit": {"recovered": recovered, "losses": losses},
        "analytic": analytic or index == 0,
        "tie": [-index] if tie is None else list(tie),
        "risk": risk,
    }


class TableAPI:
    def __init__(self, entries, outcomes, *, mode="full", expert_order=None,
                 protected_order=None, sizes=None):
        self.entries = copy.deepcopy(entries)
        self.outcomes = copy.deepcopy(outcomes)
        self.mode = mode
        self.n_batches = len(outcomes[0])
        self.expert_order = list(range(self.n_batches)) if expert_order is None else list(expert_order)
        self.protected_order = (list(reversed(self.expert_order)) if protected_order is None
                                else list(protected_order))
        self.sizes = [8] * self.n_batches if sizes is None else list(sizes)
        self.calls = []
        self.metadata_pages = []
        self.requests = []
        self.responses = []
        for candidate in self.entries:
            if candidate["risk"] is None:
                candidate["risk"] = [0.0] * self.n_batches
            candidate["transfer_risk"] = list(reversed(candidate["risk"]))
            if candidate["analytic"]:
                rows = self.outcomes[candidate["index"]]
                candidate["verification"] = {
                    "recovered": sum(row[0] for row in rows),
                    "losses": sum(row[1] for row in rows),
                }

    def record(self, method, args, response):
        number = len(self.requests) + 1
        self.requests.append({"type": "call", "id": number, "method": method, "args": args})
        self.responses.append({"id": number, "result": response})
        return response

    def describe(self):
        return self.record("describe", {}, {
            "mode": self.mode, "n_candidates": len(self.entries),
            "n_batches": self.n_batches, "unchanged_id": 0,
            "batch_sizes": self.sizes, "expert_order": self.expert_order,
            "protected_order": self.protected_order,
        })

    def examples(self, indices):
        assert 0 < len(indices) <= 16
        self.metadata_pages.append(list(indices))
        return self.record("examples", {"indices": indices}, {
            "examples": [self.entries[index] for index in indices]})

    def evaluate(self, candidate, indices=None):
        index = candidate["id"]
        assert not self.entries[index]["analytic"], "Analytic verification must be free"
        assert self.entries[index]["fit"]["losses"] == 0, "Fit-rejected candidates must be pruned"
        assert indices and len(indices) == len(set(indices))
        self.calls.append((index, list(indices)))
        values = [self.outcomes[index][batch] for batch in indices]
        return self.record("evaluate", {"candidate": candidate, "indices": indices}, {
            "recovered": sum(row[0] for row in values),
            "losses": sum(row[1] for row in values),
            "bad_batches": [batch for batch in indices if self.outcomes[index][batch][1]],
        })


def oracle(api, *, fit_only=False):
    ranked = []
    for candidate in api.entries:
        index = candidate["index"]
        recovered, losses = candidate["fit"]["recovered"], candidate["fit"]["losses"]
        if not fit_only:
            recovered += sum(row[0] for row in api.outcomes[index])
            losses += sum(row[1] for row in api.outcomes[index])
        if index and not losses and recovered:
            ranked.append(((recovered, *candidate["tie"]), -index, candidate["candidate"]))
    return max(ranked, key=lambda row: row[:2])[2] if ranked else UNCHANGED


class ContrastStrategyTests(unittest.TestCase):
    def compare(self, api):
        expected = oracle(api)
        results = {}
        for mode in VERIFIED_MODES:
            current = copy.deepcopy(api)
            current.mode = mode
            with self.subTest(mode=mode):
                self.assertEqual(investigate(current), expected)
            results[mode] = current
        return results

    def test_random_tables_match_full_selection_and_never_omit_survivors(self):
        for seed in range(30):
            rng = random.Random(seed)
            batches = rng.randint(1, 19)
            entries = [entry(0)] + [
                entry(index, rng.randrange(4), int(rng.random() < .15),
                      analytic=rng.random() < .2,
                      tie=[-rng.randrange(3), -index],
                      risk=[rng.random() for _ in range(batches)])
                for index in range(1, rng.randint(4, 24))]
            outcomes = [[(0, 0)] * batches] + [
                [(rng.randrange(3), int(rng.random() < .09)) for _ in range(batches)]
                for _ in entries[1:]]
            order = rng.sample(range(batches), batches)
            api = TableAPI(entries, outcomes, expert_order=order,
                           sizes=[rng.randrange(5, 33) for _ in range(batches)])
            with self.subTest(seed=seed):
                results = self.compare(api)
                for mode, current in results.items():
                    for candidate in entries:
                        index = candidate["index"]
                        pages = [page for cid, page in current.calls if cid == index]
                        seen = [batch for page in pages for batch in page]
                        self.assertEqual(len(seen), len(set(seen)))
                        if candidate["analytic"] or candidate["fit"]["losses"]:
                            self.assertEqual(pages, [])
                        elif mode == "full":
                            self.assertEqual(pages, [list(range(batches))])
                        elif not any(losses for _, losses in outcomes[index]):
                            self.assertEqual(set(seen), set(range(batches)))

    def test_fit_only_keeps_false_positive_and_never_reads_verification(self):
        api = TableAPI([entry(0), entry(1, 8, analytic=True), entry(2, 1)],
                       [[(0, 0)], [(2, 1)], [(3, 0)]], mode="fit_only")
        for candidate in api.entries:
            candidate.pop("verification", None)
            candidate.pop("analytic")
            candidate.pop("risk")
        self.assertEqual(investigate(api), api.entries[1]["candidate"])
        self.assertEqual(api.calls, [])

    def test_analytic_verification_is_fully_known_without_calls(self):
        api = TableAPI([entry(0), entry(1, 5, analytic=True), entry(2, analytic=True)],
                       [[(0, 0), (0, 0)], [(10, 0), (0, 1)], [(2, 0), (1, 0)]])
        for current in self.compare(api).values():
            self.assertEqual(current.calls, [])
            self.assertEqual(oracle(current), current.entries[2]["candidate"])

    def test_no_fit_recovery_still_checks_and_can_select_verification_recovery(self):
        api = TableAPI([entry(0), entry(1), entry(2)],
                       [[(0, 0), (0, 0)], [(0, 0), (2, 0)], [(0, 0), (0, 0)]])
        for current in self.compare(api).values():
            self.assertEqual(oracle(current), current.entries[1]["candidate"])
            self.assertTrue(current.calls)

    def test_zero_recovery_keeps_unchanged_even_with_better_tie(self):
        api = TableAPI([entry(0), entry(1, tie=[1000]), entry(2, analytic=True, tie=[2000])],
                       [[(0, 0)] * 3 for _ in range(3)])
        self.compare(api)
        api.mode = "fit_only"
        self.assertEqual(investigate(api), UNCHANGED)

    def test_rank_uses_fit_plus_verification_and_declared_ties(self):
        api = TableAPI([entry(0), entry(1, 4, tie=[-2, 0]),
                        entry(2, 1, tie=[-1, -1]), entry(3, 3, tie=[-1, -2])],
                       [[(0, 0)], [(1, 0)], [(4, 0)], [(2, 0)]])
        self.compare(api)
        self.assertEqual(oracle(api), api.entries[2]["candidate"])

    def test_late_failure_reused_but_not_assumed_to_fail_next_candidate(self):
        api = TableAPI([entry(0), entry(1, 3), entry(2, 1), entry(3, 2)],
                       [[(0, 0)] * 4, [(0, 0), (0, 0), (0, 0), (0, 1)],
                        [(1, 0), (0, 0), (0, 0), (0, 0)],
                        [(0, 0), (0, 0), (0, 0), (0, 1)]], mode="counterexample")
        self.assertEqual(investigate(api), api.entries[2]["candidate"])
        self.assertEqual([page for cid, page in api.calls if cid == 1], [[0], [1], [2], [3]])
        self.assertEqual([page for cid, page in api.calls if cid == 2], [[3], [0], [1], [2]])
        self.assertEqual([page for cid, page in api.calls if cid == 3], [[3]])

    def test_uniform_predictor_and_expert_orders_are_deterministic(self):
        api = TableAPI([entry(0), entry(1, risk=[.2, .7, .7, .1])],
                       [[(0, 0)] * 4, [(1, 0)] * 4],
                       expert_order=[2, 0, 3, 1], sizes=[32, 1, 16, 2])
        expected_uniform = list(range(4))
        random.Random(1730).shuffle(expected_uniform)
        for mode, expected in (("uniform", expected_uniform),
                               ("predictor", [2, 1, 0, 3]),
                               ("contrast", [2, 0, 3, 1])):
            with self.subTest(mode=mode):
                current = copy.deepcopy(api)
                current.mode = mode
                investigate(current)
                self.assertEqual([page[0] for _, page in current.calls], expected)

    def test_fit_rejections_never_query_and_metadata_pages_are_complete(self):
        api = TableAPI([entry(0)] + [entry(i, 9, 1) for i in range(1, 40)],
                       [[(0, 0)] for _ in range(40)])
        for current in self.compare(api).values():
            self.assertEqual(current.calls, [])
            self.assertEqual(current.metadata_pages, [list(range(start, start + 8))
                                                       for start in range(0, 40, 8)])

    def test_transfer_uses_frozen_transfer_risk_and_requires_it(self):
        api = TableAPI([entry(0), entry(1, risk=[.9, .1, .5])],
                       [[(0, 0)] * 3, [(1, 0)] * 3], mode="transfer")
        api.entries[1]["transfer_risk"] = [.1, .9, .5]
        self.assertEqual(investigate(api), oracle(api))
        self.assertEqual([page[0] for _, page in api.calls], [1, 2, 0])
        del api.entries[1]["transfer_risk"]
        with self.assertRaisesRegex(ValueError, "Missing batch risk"):
            investigate(api)

    def test_density_uses_declared_protected_order_and_requires_a_permutation(self):
        api = TableAPI([entry(0), entry(1)], [[(0, 0)] * 4, [(1, 0)] * 4],
                       mode="density", expert_order=[0, 1, 2, 3],
                       protected_order=[3, 1, 0, 2])
        self.assertEqual(investigate(api), oracle(api))
        self.assertEqual([page[0] for _, page in api.calls], [3, 1, 0, 2])
        for invalid in (None, [], [0, 1, 2], [0, 1, 1, 3], [0, 1, 2, 4], [False, 1, 2, 3]):
            with self.subTest(protected_order=invalid):
                api.protected_order = invalid
                with self.assertRaisesRegex(ValueError, "Protected order"):
                    investigate(api)

    def test_worst_case_calls_and_wire_payload_fit_controller_limits(self):
        risk = [0.12345678901234568] * 150
        api = TableAPI([entry(0)] + [entry(i, 1, risk=risk) for i in range(1, 40)],
                       [[(0, 0)] * 150 for _ in range(40)], mode="counterexample")
        selected = investigate(api)
        self.assertEqual(len(api.calls), 39 * 150)
        self.assertLessEqual(len(api.requests), 8192)
        messages = [{"type": "ready"}, *api.requests, {"type": "result", "candidate": selected}]
        encoded = [json.dumps(message, allow_nan=False, separators=(",", ":")).encode() + b"\n"
                   for message in messages]
        self.assertLess(sum(map(len, encoded)), MAX_OUTPUT)
        for message in [*messages, *api.responses]:
            self.assertLessEqual(len(json.dumps(message, allow_nan=False, separators=(",", ":")).encode()),
                                 MAX_MESSAGE)

    def test_invalid_expert_orders_and_metadata_fail_closed(self):
        for order in ([0, 0], [0], [0, 2], [False, 1]):
            with self.subTest(order=order):
                api = TableAPI([entry(0)], [[(0, 0), (0, 0)]], expert_order=order)
                with self.assertRaises(ValueError):
                    investigate(api)
        for corruption in ("missing", "duplicate", "wrong_index"):
            class CorruptAPI(TableAPI):
                def examples(self, indices):
                    result = super().examples(indices)
                    if corruption == "missing":
                        result["examples"].pop()
                    elif corruption == "duplicate":
                        result["examples"].append(result["examples"][0])
                    else:
                        result["examples"][0]["index"] = 99
                    return result
            with self.subTest(corruption=corruption):
                api = CorruptAPI([entry(0), entry(1)], [[(0, 0)], [(1, 0)]])
                with self.assertRaises(ValueError):
                    investigate(api)


if __name__ == "__main__":
    unittest.main()
