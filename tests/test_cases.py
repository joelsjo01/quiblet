import copy
import unittest

from quiblet.cases import split_rows


def row(identifier, *, text=None, matched="NA", split="test", label="hate"):
    return {
        "acl.id": identifier,
        "acl.id.matched": matched,
        "text": f"Unique fixture {identifier}" if text is None else text,
        "split": split,
        "label": label,
        "round.base": "1",
        "type": "fixture",
        "level": "fixture",
        "annotator": "fixture",
    }


class SplitRowsTests(unittest.TestCase):
    def setUp(self):
        # Enough independent controls to populate both fixed-seed partitions.
        self.controls = [row(f"clean-{index:02d}") for index in range(40)]
        self.seed = "fixed-unit-test-seed"

    def split(self, additions):
        return split_rows(self.controls + additions, self.seed)

    @staticmethod
    def records(partitions):
        return {record["id"]: record for part in partitions.values() for record in part}

    def test_transitive_matches_and_normalized_duplicates_remain_together(self):
        additions = [
            row("family-a", text="Straße  Ａ", matched="family-c"),
            row("family-b", text="  STRASSE\nA "),
            row("family-c", matched="family-d"),
            row("family-d"),
        ]
        partitions, audit = self.split(additions)
        records = self.records(partitions)
        family = {record["group"] for key, record in records.items() if key.startswith("family-")}
        self.assertEqual(family, {"family-a"})
        locations = [name for name, part in partitions.items()
                     if any(record["id"].startswith("family-") for record in part)]
        self.assertEqual(len(locations), 1)
        self.assertEqual(audit["source_groups"], 41)

    def test_train_and_dev_relatives_are_unioned_before_filtering(self):
        additions = [
            row("train-root", split="train"),
            row("train-child", matched="train-root"),
            row("train-grandchild", text=" Shared   TEXT ", matched="train-child"),
            row("train-duplicate", text="shared text"),
            # A dev row can point towards a test row, not just vice versa.
            row("dev-root", split="dev", matched="dev-child"),
            row("dev-child", matched="dev-grandchild"),
            row("dev-grandchild"),
        ]
        partitions, audit = self.split(additions)
        self.assertEqual(set(self.records(partitions)), {item["acl.id"] for item in self.controls})
        self.assertEqual(audit["excluded"]["test_rows_with_train_or_dev_relative"], 5)
        self.assertEqual(sum(part["rows"] for part in audit["partitions"].values()), 40)

    def test_missing_parent_connects_children_and_excludes_entire_component(self):
        additions = [
            row("orphan-a", text="duplicate orphan", matched="absent-parent"),
            row("orphan-b", matched="absent-parent"),
            row("orphan-c", matched="orphan-b"),
            row("orphan-d", text="DUPLICATE ORPHAN"),
        ]
        partitions, audit = self.split(additions)
        self.assertEqual(set(self.records(partitions)), {item["acl.id"] for item in self.controls})
        self.assertEqual(audit["excluded"]["test_rows_with_unresolved_relative"], 4)
        self.assertEqual(audit["unresolved_matches"], {"rows": 2, "identifiers": 1, "components": 1})
        self.assertEqual(audit["source_groups"], 41)

    def test_exclusion_reasons_do_not_double_count(self):
        additions = [
            row("missing-train", split="train", matched="absent-parent"),
            row("missing-test", matched="absent-parent"),
        ]
        _, audit = self.split(additions)
        self.assertEqual(audit["excluded"]["test_rows_with_train_or_dev_relative"], 1)
        self.assertNotIn("test_rows_with_unresolved_relative", audit["excluded"])
        self.assertEqual(audit["unresolved_matches"]["components"], 1)

    def test_empty_and_na_matches_are_not_shared_missing_parents(self):
        partitions, audit = self.split([row("empty-match", matched="")])
        records = self.records(partitions)
        self.assertEqual(len(records), 41)
        self.assertEqual(len({record["group"] for record in records.values()}), 41)
        self.assertEqual(audit["unresolved_matches"], {"rows": 0, "identifiers": 0, "components": 0})

    def test_order_independence_no_overlap_and_no_input_mutation(self):
        source = self.controls + [row("linked-a", matched="linked-b"), row("linked-b")]
        original = copy.deepcopy(source)
        first, audit = split_rows(source, self.seed)
        reordered, reordered_audit = split_rows(list(reversed(source)), self.seed)
        self.assertEqual(first, reordered)
        self.assertEqual(audit, reordered_audit)
        self.assertEqual(source, original)
        discovery_ids = {record["id"] for record in first["discovery"]}
        check_ids = {record["id"] for record in first["check"]}
        discovery_groups = {record["group"] for record in first["discovery"]}
        check_groups = {record["group"] for record in first["check"]}
        self.assertFalse(discovery_ids & check_ids)
        self.assertFalse(discovery_groups & check_groups)
        self.assertEqual(discovery_ids | check_ids, {record["acl.id"] for record in source})

    def test_seed_changes_assignment_without_changing_eligible_population(self):
        first, _ = split_rows(self.controls, self.seed)
        repeated, _ = split_rows(self.controls, self.seed)
        other, _ = split_rows(self.controls, "another-fixed-unit-test-seed")
        self.assertEqual(first, repeated)
        self.assertNotEqual({r["id"] for r in first["discovery"]},
                            {r["id"] for r in other["discovery"]})
        self.assertEqual(set(self.records(first)), set(self.records(other)))

    def test_duplicate_ids_fail_even_when_one_row_would_be_excluded(self):
        with self.assertRaisesRegex(ValueError, "Duplicate example IDs"):
            self.split([row("duplicate", split="train"), row("duplicate")])

    def test_no_independent_rows_and_invalid_retained_label_fail(self):
        with self.assertRaisesRegex(ValueError, "No independent examples remain"):
            split_rows([row("only-training", split="train")], self.seed)
        with self.assertRaisesRegex(ValueError, "Unknown label"):
            self.split([row("bad-label", label="unknown")])


if __name__ == "__main__":
    unittest.main()
