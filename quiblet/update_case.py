"""Prepare the next published update using exactly the previous case partitions.

Only pinned files are acquired. This module neither imports model libraries nor
loads checkpoints, and it never reads example labels or model predictions.
"""

import hashlib
import json
import time
import urllib.parse
from pathlib import Path

from .cases import digest, download, read_json, write_json
from .hatecheck import _link


METADATA = {"config.json", "vocab.json", "merges.txt", "tokenizer_config.json",
            "special_tokens_map.json"}


def _relative(value):
    path = Path(value)
    if path.is_absolute() or not path.parts or ".." in path.parts or str(path) != value:
        raise ValueError("Invalid relative artifact path")
    return path


def _verified(path, expected):
    if (not path.is_file() or digest(path) != expected["sha256"]
            or path.stat().st_size != expected["bytes"]):
        raise ValueError(f"Source artifact changed: {path.name}")


def stable_source_identity(manifest):
    """Pin scientific inputs and artifact identities, excluding acquisition timing.

    Relative receipt paths survive relocation; URLs, bytes and hashes remain
    pinned so updating a receipt cannot legitimize a changed source artifact.
    """
    receipts = sorted(
        (str(_relative(item["relative_file"])), item["url"], item["sha256"], item["bytes"])
        for item in manifest["acquisition"])
    identity = {"config": manifest["config"],
                "partition_sha256": manifest["partition_sha256"],
                "split_audit": manifest["split_audit"], "acquisition": receipts}
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def prepare_update(config_path, directory):
    """Reuse a pinned HateCheck case, promote its updated model, acquire the next."""
    started = time.monotonic()
    config_path, directory = Path(config_path), Path(directory)
    config = read_json(config_path)
    reuse = config["reuse_case"]
    if ("manifest_sha256" in reuse) == ("identity_sha256" in reuse):
        raise ValueError("Specify exactly one source pin: manifest_sha256 or identity_sha256")
    source = Path(reuse["directory"]).resolve(strict=True)
    destination = directory.resolve()
    if (directory.is_symlink() or destination.is_relative_to(source)
            or source.is_relative_to(destination)):
        raise ValueError("Source and destination case paths collide")
    source_manifest_path = source / "manifest.json"
    source_hash = digest(source_manifest_path)
    if "manifest_sha256" in reuse and source_hash != reuse["manifest_sha256"]:
        raise ValueError("Source case manifest changed")
    original = read_json(source_manifest_path)
    source_identity = stable_source_identity(original)
    if "identity_sha256" in reuse and source_identity != reuse["identity_sha256"]:
        raise ValueError("Source case identity changed")
    previous_config = original["config"]
    if (previous_config["case_id"] != reuse["case_id"]
            or config["case_id"] == previous_config["case_id"]
            or config["case_group"] != previous_config["case_group"]
            or config["partition"] != "development"):
        raise ValueError("Invalid source case or update-family identity")
    for key in ("dataset", "overlap_sources"):
        if config[key] != previous_config[key]:
            raise ValueError(f"Reused case {key} changed")
    if (set(config["models"]) != {"reference", "updated"}
            or config["models"]["reference"] != previous_config["models"]["updated"]):
        raise ValueError("New reference must be the previous updated checkpoint")
    config_hash = digest(config_path)
    existing_manifest = directory / "manifest.json"
    if existing_manifest.is_symlink():
        raise ValueError("Destination manifest must not be a symlink")
    if existing_manifest.exists() and read_json(existing_manifest)["config_sha256"] != config_hash:
        raise ValueError("Destination already belongs to a different configuration")

    receipts_by_path = {}
    for item in original["acquisition"]:
        relative = str(_relative(item["relative_file"]))
        if relative in receipts_by_path:
            raise ValueError("Duplicate source artifact receipt")
        receipts_by_path[relative] = item
    # Every reused source file is verified before creating links or downloading.
    data_files = dict(config["dataset"]["files"])
    for item in config["overlap_sources"]:
        filename = str(_relative(item["file"]))
        if len(Path(filename).parts) != 1 or filename in data_files:
            raise ValueError("Overlapping data artifact names")
        data_files[filename] = item
    for filename, expected in data_files.items():
        if len(_relative(filename).parts) != 1 or filename in {
                "reference", "updated", "manifest.json", "discovery.json", "check.json"}:
            raise ValueError("Invalid reused data filename")
        receipt = receipts_by_path.get(filename)
        if receipt is None or receipt["sha256"] != expected["sha256"]:
            raise ValueError(f"Missing or inconsistent data receipt: {filename}")
        _verified(source / filename, expected)
    if set(original["partition_sha256"]) != {"discovery", "check"}:
        raise ValueError("Expected discovery and check partition identities")
    for name, expected_hash in original["partition_sha256"].items():
        if digest(source / f"{name}.json") != expected_hash:
            raise ValueError(f"Source partition changed: {name}")
    reference = config["models"]["reference"]
    if len(_relative(reference["weights"]).parts) != 1 or reference["weights"] in METADATA:
        raise ValueError("Invalid reference checkpoint filename")
    reference_files = METADATA | {str(_relative(reference["weights"]))}
    for filename in reference_files:
        item = receipts_by_path.get(f"updated/{filename}")
        if item is None:
            raise ValueError(f"Missing reference artifact receipt: {filename}")
        if filename == reference["weights"] and (
                item["sha256"] != reference["sha256"] or item["bytes"] != reference["bytes"]):
            raise ValueError("Source checkpoint receipt does not match configured reference")
        _verified(source / "updated" / filename, item)
    updated = config["models"]["updated"]
    if (set(updated["metadata"]) != METADATA or len(_relative(updated["weights"]).parts) != 1
            or updated["weights"] in METADATA):
        raise ValueError("Expected complete pinned updated-model metadata")
    updated_files = dict(updated["metadata"])
    updated_files[updated["weights"]] = {"sha256": updated["sha256"], "bytes": updated["bytes"]}
    updated_directory = directory / "updated"
    if updated_directory.is_symlink():
        raise ValueError("Updated checkpoint directory must not be a symlink")

    directory.mkdir(parents=True, exist_ok=True)
    links = [(name, source / name, receipts_by_path[name]) for name in sorted(data_files)]
    for name, expected_hash in original["partition_sha256"].items():
        filename = f"{name}.json"
        links.append((filename, source / filename,
                      {"sha256": expected_hash, "bytes": (source / filename).stat().st_size,
                       "url": (source / filename).as_uri()}))
    receipts = []
    for name, path, item in links:
        _link(directory / name, path)
        receipts.append({**item, "file": str(directory / name), "relative_file": name,
                         "cached": True, "reused": True, "seconds": 0})
    _link(directory / "reference", source / "updated")
    for filename in sorted(reference_files):
        item = receipts_by_path[f"updated/{filename}"]
        receipts.append({**item, "file": str(directory / "reference" / filename),
                         "relative_file": f"reference/{filename}",
                         "cached": True, "reused": True, "seconds": 0})
    for filename, expected in sorted(updated_files.items()):
        path = updated_directory / filename
        if path.is_symlink():
            raise ValueError("Acquired updated-model files must not be symlinks")
        url = (f"https://huggingface.co/{updated['repo']}/resolve/{updated['revision']}/"
               + urllib.parse.quote(filename))
        item = download(url, path, expected["sha256"])
        if item["bytes"] != expected["bytes"]:
            raise ValueError(f"Updated-model artifact size mismatch: {filename}")
        item.update(relative_file=f"updated/{filename}", reused=False)
        receipts.append(item)
    manifest = {
        "config": config, "config_sha256": config_hash,
        "source_case_manifest_sha256": source_hash,
        "source_case_identity_sha256": source_identity,
        "source_case_id": previous_config["case_id"],
        "source_partition_sha256": original["partition_sha256"],
        "partition_sha256": original["partition_sha256"],
        "split_audit": original["split_audit"], "acquisition": receipts,
        "preparation_seconds": time.monotonic() - started, "external_compute_usd": 0,
        "model_license": "not specified in inspected model cards; no redistribution",
        "local_cost_note": "M3 and case files reused; new M4 download recorded. Local wall time is not priced.",
        "prospective_scope": "New M4 responses; example labels and M3 responses were previously inspected. Same development lineage.",
    }
    write_json(existing_manifest, manifest)
    return manifest
