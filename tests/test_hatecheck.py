import copy
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from quiblet.cases import digest, read_json, write_json
from quiblet.hatecheck import CASE_FIELDS, normalize_text, prepare_hatecheck, split_hatecheck_rows


def case(number, **changes):
    row = {key: "" for key in CASE_FIELDS}
    row.update(case_id=str(number), templ_id=str(number),
               test_case=f"Example number {number}", case_templ=f"Template number {number}",
               label_gold="hateful" if number % 2 else "non-hateful",
               functionality="contrast", target_ident="identity")
    row.update(changes)
    return row


def controls():
    return [case(i) for i in range(100, 140)]


def target(text, split="train", key="acl1", relative="NA", round="R1"):
    return {"text": text, "split": split, "acl.id": key,
            "acl.id.matched": relative, "round.base": round}


def split(rows, validated=None, overlap=()):
    return split_hatecheck_rows(rows, rows if validated is None else validated,
                               overlap, "quiblet-stage2-hatecheck-v1")


def records(partitions):
    return {row["id"]: row for rows in partitions.values() for row in rows}


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class HateCheckGroupsTest(unittest.TestCase):
    def test_rejected_bridge_still_connects_template_and_case_relatives(self):
        rows = [case(1), case(2, ref_case_id="1", ref_templ_id="3"), case(3)] + controls()
        validated = [r for r in rows if r["case_id"] != "2"]
        partitions, audit = split(rows, validated)
        result = records(partitions)
        self.assertEqual(result["1"]["group"], result["3"]["group"])
        self.assertEqual(result["3"]["group"], "1")
        self.assertEqual(audit["validated_rows"], len(rows) - 1)

    def test_overlap_on_rejected_bridge_removes_whole_group(self):
        rows = [case(1), case(2, ref_case_id="1", ref_templ_id="3"), case(3)] + controls()
        validated = [r for r in rows if r["case_id"] != "2"]
        overlap = [target("EXAMPLE number 2!", "dev")]
        partitions, audit = split(rows, validated, overlap)
        self.assertTrue({"1", "2", "3"}.isdisjoint(records(partitions)))
        self.assertEqual(audit["direct_matching_full_cases"], 1)
        self.assertEqual(audit["direct_matching_validated_cases"], 0)
        self.assertEqual(audit["excluded"], {"known_overlap_groups": 1,
                                           "known_overlap_validated_rows": 2})

    def test_normalized_text_and_template_duplicates_connect_transitively(self):
        rows = [case(1, test_case="ＳＡＭＥ—text!"),
                case(2, test_case="sametext", case_templ="Same TEMPLATE!"),
                case(3, case_templ="same template")] + controls()
        result = records(split(rows)[0])
        self.assertEqual({result[str(i)]["group"] for i in (1, 2, 3)}, {"1"})
        self.assertEqual(normalize_text(" Ａ!\tB—c "), "a bc")

    def test_test_text_is_not_training_overlap(self):
        rows = [case(1), case(2)] + controls()
        overlap = [target(case(1)["test_case"], "test"),
                   target(case(2)["test_case"], key="acl2", round="R2")]
        result = records(split(rows, overlap=overlap)[0])
        self.assertIn("1", result)
        self.assertNotIn("2", result)

    def test_target_test_relatives_of_training_text_are_excluded(self):
        rows = [case(1), case(2, ref_case_id="1")] + controls()
        overlap = [target("known training example"),
                   target("known TRAINING example!", "test", "acl2"),
                   target(case(1)["test_case"], "test", "acl3", "acl2")]
        partitions, audit = split(rows, overlap=overlap)
        self.assertTrue({"1", "2"}.isdisjoint(records(partitions)))
        self.assertEqual(audit["overlap_source_components"], 1)
        self.assertEqual(audit["overlap_unique_normalized_train_dev_texts"], 1)
        self.assertEqual(audit["overlap_unique_normalized_related_texts"], 2)

    def test_unresolved_target_source_relative_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "Unresolved target-source relationship"):
            split(controls(), overlap=[target("unknown reference", relative="missing")])

    def test_deterministic_disjoint_and_order_independent(self):
        rows = [case(1), case(2, ref_case_id="1")] + controls()
        before = copy.deepcopy(rows)
        partitions, audit = split(rows)
        reversed_parts, reversed_audit = split(list(reversed(rows)))
        self.assertEqual(partitions, reversed_parts)
        self.assertEqual(audit, reversed_audit)
        self.assertEqual(rows, before)
        groups = [{r["group"] for r in part} for part in partitions.values()]
        self.assertFalse(groups[0] & groups[1])
        texts = [{normalize_text(r["text"]) for r in part} for part in partitions.values()]
        self.assertFalse(texts[0] & texts[1])
        for row in records(partitions).values():
            self.assertEqual(row["round"], row["functionality"])
            self.assertEqual(row["label"], int(int(row["id"]) % 2 != 0))

    def test_corrected_focus_metadata_allowed_only(self):
        rows = controls()
        validated = copy.deepcopy(rows)
        validated[0].update(focus_words="corrected", focus_lemma="correction")
        partitions, audit = split(rows, validated)
        self.assertEqual(audit["validated_focus_corrections"], {"focus_words": 1, "focus_lemma": 1})
        self.assertEqual(records(partitions)["100"]["focus_words"], "corrected")
        for field, value in (("test_case", "changed"), ("label_gold", "hateful"),
                             ("ref_case_id", "101"), ("target_ident", "different")):
            with self.subTest(field=field):
                changed = copy.deepcopy(validated)
                changed[0][field] = value
                with self.assertRaisesRegex(ValueError, "differs from full source"):
                    split(rows, changed)

    def test_unknown_full_source_references_fail_even_on_unvalidated_row(self):
        for field in ("ref_case_id", "ref_templ_id"):
            with self.subTest(field=field):
                rows = [case(1, **{field: "999"})] + controls()
                with self.assertRaisesRegex(ValueError, "Unknown .* reference"):
                    split(rows, controls())

    def test_invalid_source_and_membership_fail(self):
        for rows, validated in ((controls(), controls() + [case(1)]),
                                (controls() + [case(100)], None),
                                ([case(1, label_gold="unknown")] + controls(), None)):
            with self.subTest(rows=len(rows)), self.assertRaises(ValueError):
                split(rows, validated)
        with self.assertRaisesRegex(ValueError, "No independent examples"):
            split([case(1)])


class HateCheckPreparationTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.destination = self.root / "hatecheck"
        self.destination.mkdir()
        self.model_root = self.root / "original"
        self.model_root.mkdir()
        models, receipts = {}, []
        for role in ("reference", "updated"):
            folder = self.model_root / role
            folder.mkdir()
            for filename in ("config.json", "vocab.json", "merges.txt", "tokenizer_config.json",
                             "special_tokens_map.json", "pytorch_model.bin"):
                path = folder / filename
                path.write_text(f"fixture {role} {filename}")
                receipts.append({"file": str(path), "url": f"https://example.test/{role}/{filename}",
                                 "sha256": digest(path), "bytes": path.stat().st_size})
            weights = folder / "pytorch_model.bin"
            models[role] = {"repo": role, "revision": "fixed", "weights": weights.name,
                            "sha256": digest(weights), "bytes": weights.stat().st_size}
        write_json(self.model_root / "manifest.json",
                   {"config": {"models": models, "case_group": "same-lineage"}, "acquisition": receipts})
        rows = [case(1), case(2, ref_case_id="1")] + controls()
        for name in ("all_cases.csv", "test_suite_cases.csv"):
            write_csv(self.destination / name, rows)
        dataset = {name: {"sha256": digest(self.destination / name),
                          "bytes": (self.destination / name).stat().st_size}
                   for name in ("all_cases.csv", "test_suite_cases.csv")}
        # The match exists only in the older, non-deduplicated source.
        v2 = self.destination / "v2.csv"
        write_csv(v2, [target(case(1)["test_case"])])
        v3 = self.model_root / "source.csv"
        write_csv(v3, [target("other training text", "dev", "acl2", round="R2")])
        sources = [{"file": v2.name, "url": "https://example.test/v2", "sha256": digest(v2),
                    "bytes": v2.stat().st_size},
                   {"file": v3.name, "path": str(v3), "url": "https://example.test/v3",
                    "sha256": digest(v3), "bytes": v3.stat().st_size}]
        self.config = {"models": models, "case_group": "same-lineage", "model_cache": str(self.model_root),
                       "dataset": {"repo": "fixture/data", "revision": "fixed", "files": dataset,
                                   "split_seed": "quiblet-stage2-hatecheck-v1"},
                       "overlap_sources": sources}
        self.config_path = self.root / "config.json"
        write_json(self.config_path, self.config)

    def prepare(self):
        with patch("urllib.request.urlopen", side_effect=AssertionError("Unexpected network call")):
            return prepare_hatecheck(self.config_path, self.destination)

    def test_cached_offline_preparation_reuses_verified_models_and_both_sources(self):
        manifest = self.prepare()
        repeated = self.prepare()
        self.assertEqual(manifest["partition_sha256"], repeated["partition_sha256"])
        self.assertEqual(manifest["split_audit"], repeated["split_audit"])
        self.assertEqual(manifest["split_audit"]["excluded"]["known_overlap_validated_rows"], 2)
        for role in ("reference", "updated"):
            self.assertTrue((self.destination / role).is_symlink())
            self.assertEqual((self.destination / role).resolve(), self.model_root / role)
        self.assertTrue((self.destination / "source.csv").is_symlink())
        for receipt in manifest["acquisition"]:
            self.assertEqual(digest(self.destination / receipt["relative_file"]), receipt["sha256"])
        for name, expected in manifest["partition_sha256"].items():
            self.assertEqual(digest(self.destination / f"{name}.json"), expected)
        self.assertEqual(read_json(self.destination / "manifest.json"), repeated)

    def test_tampered_raw_source_rejected_offline(self):
        (self.destination / "all_cases.csv").write_text("tampered")
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            self.prepare()

    def test_tampered_older_overlap_source_rejected(self):
        (self.destination / "v2.csv").write_text("tampered")
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            self.prepare()

    def test_tampered_reused_overlap_source_rejected(self):
        (self.model_root / "source.csv").write_text("tampered")
        with self.assertRaisesRegex(ValueError, "overlap file changed"):
            self.prepare()

    def test_tampered_shared_model_metadata_rejected(self):
        (self.model_root / "updated" / "config.json").write_text("tampered")
        with self.assertRaisesRegex(ValueError, "Cached model artifact changed"):
            self.prepare()

    def test_mismatched_cached_lineage_rejected(self):
        self.config["case_group"] = "another-lineage"
        write_json(self.config_path, self.config)
        with self.assertRaisesRegex(ValueError, "lineage/checkpoints"):
            self.prepare()

    def test_existing_wrong_link_is_not_replaced(self):
        destination = self.destination / "reference"
        destination.symlink_to(self.model_root / "updated", target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "link points elsewhere"):
            self.prepare()
        self.assertEqual(destination.resolve(), self.model_root / "updated")


if __name__ == "__main__":
    unittest.main()
