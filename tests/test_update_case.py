import copy
import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from quiblet.cases import digest, read_json, write_json
from quiblet.update_case import METADATA, prepare_update, stable_source_identity


def identity(data):
    return {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


class UpdateCaseTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.source = self.root / "source"
        self.source.mkdir()
        self.destination = self.root / "next"
        self.config_path = self.root / "next.json"
        self.old_weights = b"previous checkpoint"
        self.new_files = {name: f"metadata {name}".encode() for name in METADATA}
        self.new_files["pytorch_model.bin"] = b"next checkpoint"
        old_model = {"repo": "author/m3", "revision": "old", "weights": "pytorch_model.bin",
                     **identity(self.old_weights)}
        new_model = {"repo": "author/m4", "revision": "new", "weights": "pytorch_model.bin",
                     **identity(self.new_files["pytorch_model.bin"]),
                     "metadata": {name: identity(self.new_files[name]) for name in METADATA}}
        receipts = []
        for name, contents in {"all.csv": b"all raw cases", "target.csv": b"original target source"}.items():
            path = self.source / name
            path.write_bytes(contents)
            receipts.append({"file": str(path), "relative_file": name,
                             "url": f"https://example.test/{name}", **identity(contents)})
        (self.source / "updated").mkdir()
        for name, contents in self.new_files.items():
            if name == "pytorch_model.bin":
                contents = self.old_weights
            path = self.source / "updated" / name
            path.write_bytes(contents)
            receipts.append({"file": str(path), "relative_file": f"updated/{name}",
                             "url": f"https://example.test/old/{name}", **identity(contents)})
        # Partitions are copied as opaque bytes: preparation must never parse labels.
        partitions = {}
        for name in ("discovery", "check"):
            path = self.source / f"{name}.json"
            path.write_bytes(f"opaque original {name} partition".encode())
            partitions[name] = digest(path)
        previous = {"case_id": "m2-m3", "case_group": "same-family", "partition": "development",
                    "models": {"reference": {"repo": "unused-m2"}, "updated": old_model},
                    "dataset": {"kind": "hatecheck", "files": {"all.csv": identity(b"all raw cases")}},
                    "overlap_sources": [{"file": "target.csv", **identity(b"original target source")}]}
        self.manifest = {"config": previous, "config_sha256": "old-config",
                         "partition_sha256": partitions, "split_audit": {"unchanged": "group audit"},
                         "acquisition": receipts}
        write_json(self.source / "manifest.json", self.manifest)
        self.config = {**copy.deepcopy(previous), "case_id": "m3-m4",
                       "models": {"reference": old_model, "updated": new_model},
                       "reuse_case": {"directory": str(self.source), "case_id": "m2-m3",
                                      "manifest_sha256": digest(self.source / "manifest.json")}}
        self.save_config()

    def save_config(self):
        write_json(self.config_path, self.config)

    def download(self, url, timeout):
        self.assertEqual(timeout, 90)
        name = url.rsplit("/", 1)[1]
        self.assertEqual(url, f"https://huggingface.co/author/m4/resolve/new/{name}")
        return io.BytesIO(self.new_files[name])

    def prepare(self):
        with patch("urllib.request.urlopen", side_effect=self.download) as network:
            manifest = prepare_update(self.config_path, self.destination)
        return manifest, network.call_count

    def test_initial_acquisition_and_exact_partition_data_model_reuse(self):
        before = {p: digest(p) for p in self.source.rglob("*") if p.is_file()}
        result, calls = self.prepare()
        self.assertEqual(calls, 6)
        self.assertEqual(result["partition_sha256"], self.manifest["partition_sha256"])
        self.assertEqual(result["source_partition_sha256"], result["partition_sha256"])
        self.assertEqual(result["split_audit"], self.manifest["split_audit"])
        self.assertEqual(result["source_case_manifest_sha256"], self.config["reuse_case"]["manifest_sha256"])
        for name in ("all.csv", "target.csv", "discovery.json", "check.json", "reference"):
            self.assertTrue((self.destination / name).is_symlink())
        self.assertEqual((self.destination / "reference").resolve(), self.source / "updated")
        self.assertFalse((self.destination / "updated").is_symlink())
        for receipt in result["acquisition"]:
            self.assertEqual(digest(self.destination / receipt["relative_file"]), receipt["sha256"])
        self.assertEqual(before, {p: digest(p) for p in before})
        self.assertEqual(read_json(self.destination / "manifest.json"), result)

    def test_cached_repeat_needs_no_network(self):
        first, _ = self.prepare()
        with patch("urllib.request.urlopen", side_effect=AssertionError("unexpected network")):
            repeated = prepare_update(self.config_path, self.destination)
        self.assertEqual(first["partition_sha256"], repeated["partition_sha256"])
        self.assertTrue(all(r["cached"] for r in repeated["acquisition"]))

    def test_changed_source_manifest_fails_before_download(self):
        (self.source / "manifest.json").write_text("changed")
        with patch("urllib.request.urlopen", side_effect=AssertionError("unexpected network")):
            with self.assertRaisesRegex(ValueError, "Source case manifest changed"):
                prepare_update(self.config_path, self.destination)

    def test_tampered_reused_bytes_fail_before_download(self):
        for name in ("all.csv", "target.csv", "discovery.json", "check.json",
                     "updated/config.json", "updated/pytorch_model.bin"):
            with self.subTest(name=name):
                path = self.source / name
                before = path.read_bytes()
                path.write_bytes(b"tampered")
                with patch("urllib.request.urlopen", side_effect=AssertionError("unexpected network")):
                    with self.assertRaisesRegex(ValueError, "Source (artifact|partition) changed"):
                        prepare_update(self.config_path, self.destination)
                path.write_bytes(before)

    def test_changed_reference_identity_rejected(self):
        self.config["models"]["reference"] = {**self.config["models"]["reference"], "revision": "different"}
        self.save_config()
        with self.assertRaisesRegex(ValueError, "previous updated checkpoint"):
            self.prepare()

    def test_changed_data_definition_rejected(self):
        self.config["dataset"]["new_filter"] = "not allowed"
        self.save_config()
        with self.assertRaisesRegex(ValueError, "Reused case dataset changed"):
            self.prepare()

    def test_source_destination_collision_rejected(self):
        for path in (self.source, self.source / "child", self.root):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "paths collide"):
                prepare_update(self.config_path, path)

    def test_existing_wrong_reference_link_rejected(self):
        self.destination.mkdir()
        (self.destination / "reference").symlink_to(self.source)
        with self.assertRaisesRegex(ValueError, "link points elsewhere"):
            self.prepare()

    def test_updated_directory_symlink_rejected(self):
        self.destination.mkdir()
        (self.destination / "updated").symlink_to(self.source / "updated")
        with self.assertRaisesRegex(ValueError, "must not be a symlink"):
            self.prepare()

    def test_existing_different_configuration_rejected(self):
        self.prepare()
        self.config["case_id"] = "different-update"
        self.save_config()
        with self.assertRaisesRegex(ValueError, "different configuration"):
            self.prepare()

    def test_tampered_download_rejected(self):
        self.new_files["pytorch_model.bin"] = b"wrong download"
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            self.prepare()
        self.assertFalse((self.destination / "manifest.json").exists())
        self.assertFalse((self.destination / "updated/pytorch_model.bin").exists())

    def test_tampered_cached_updated_file_rejected(self):
        self.prepare()
        (self.destination / "updated/config.json").write_text("tampered")
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            self.prepare()

    def test_unsafe_source_receipt_path_rejected(self):
        self.manifest["acquisition"][0]["relative_file"] = "../outside"
        write_json(self.source / "manifest.json", self.manifest)
        self.config["reuse_case"]["manifest_sha256"] = digest(self.source / "manifest.json")
        self.save_config()
        with self.assertRaisesRegex(ValueError, "relative artifact path"):
            self.prepare()

    def use_stable_pin(self):
        self.config["reuse_case"].pop("manifest_sha256")
        self.config["reuse_case"]["identity_sha256"] = stable_source_identity(self.manifest)
        self.save_config()

    def test_stable_pin_allows_timing_cache_paths_and_receipt_order_changes(self):
        self.use_stable_pin()
        first, _ = self.prepare()
        original_identity = self.config["reuse_case"]["identity_sha256"]
        self.manifest["preparation_seconds"] = 1234.5
        self.manifest["acquisition"].reverse()
        for item in self.manifest["acquisition"]:
            item.update(seconds=42.0, cached=True, reused=True,
                        file="/another/machine/" + item["relative_file"])
        write_json(self.source / "manifest.json", self.manifest)
        with patch("urllib.request.urlopen", side_effect=AssertionError("unexpected network")):
            repeated = prepare_update(self.config_path, self.destination)
        self.assertNotEqual(first["source_case_manifest_sha256"], repeated["source_case_manifest_sha256"])
        self.assertEqual(first["source_case_identity_sha256"], original_identity)
        self.assertEqual(repeated["source_case_identity_sha256"], original_identity)
        self.assertEqual(first["partition_sha256"], repeated["partition_sha256"])
        self.assertTrue(all(item["cached"] for item in repeated["acquisition"]))

    def test_stable_pin_rejects_config_drift_despite_unchanged_claimed_config_hash(self):
        self.use_stable_pin()
        self.manifest["config"]["execution"] = {"changed_setting": 123}
        self.assertEqual(self.manifest["config_sha256"], "old-config")
        write_json(self.source / "manifest.json", self.manifest)
        with self.assertRaisesRegex(ValueError, "Source case identity changed"):
            self.prepare()

    def test_stable_pin_rejects_metadata_and_matching_forged_receipt(self):
        self.use_stable_pin()
        changed = b"changed tokenizer metadata"
        (self.source / "updated/tokenizer_config.json").write_bytes(changed)
        for item in self.manifest["acquisition"]:
            if item["relative_file"] == "updated/tokenizer_config.json":
                item.update(identity(changed))
        write_json(self.source / "manifest.json", self.manifest)
        with self.assertRaisesRegex(ValueError, "Source case identity changed"):
            self.prepare()

    def test_stable_pin_rejects_changed_partition_and_updated_hash(self):
        self.use_stable_pin()
        path = self.source / "discovery.json"
        path.write_bytes(b"changed partition and grouping")
        self.manifest["partition_sha256"]["discovery"] = digest(path)
        write_json(self.source / "manifest.json", self.manifest)
        with self.assertRaisesRegex(ValueError, "Source case identity changed"):
            self.prepare()

    def test_stable_pin_rejects_audit_changes(self):
        self.use_stable_pin()
        self.manifest["split_audit"]["unchanged"] = "changed grouping claim"
        write_json(self.source / "manifest.json", self.manifest)
        with self.assertRaisesRegex(ValueError, "Source case identity changed"):
            self.prepare()

    def test_stable_pin_rejects_receipt_url_changes(self):
        self.use_stable_pin()
        self.manifest["acquisition"][0]["url"] = "https://example.test/different-provenance"
        write_json(self.source / "manifest.json", self.manifest)
        with self.assertRaisesRegex(ValueError, "Source case identity changed"):
            self.prepare()

    def test_exactly_one_source_pin_required(self):
        original = copy.deepcopy(self.config["reuse_case"])
        for both in (False, True):
            with self.subTest(both=both):
                self.config["reuse_case"] = copy.deepcopy(original)
                if both:
                    self.config["reuse_case"]["identity_sha256"] = stable_source_identity(self.manifest)
                else:
                    del self.config["reuse_case"]["manifest_sha256"]
                self.save_config()
                with self.assertRaisesRegex(ValueError, "Specify exactly one source pin"):
                    self.prepare()

    def test_legacy_manifest_pin_still_rejects_timing_only_change(self):
        self.manifest["preparation_seconds"] = 1234.5
        write_json(self.source / "manifest.json", self.manifest)
        with self.assertRaisesRegex(ValueError, "Source case manifest changed"):
            self.prepare()


if __name__ == "__main__":
    unittest.main()
