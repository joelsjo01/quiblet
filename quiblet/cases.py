"""Artifact acquisition and conservative example grouping; no model execution."""

import csv
import hashlib
import json
import time
import unicodedata
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def read_json(path):
    return json.loads(Path(path).read_text())


def download(url, path, expected=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    cached = path.exists()
    if not cached:
        temporary = path.with_suffix(path.suffix + ".partial")
        try:
            with urllib.request.urlopen(url, timeout=90) as src, temporary.open("wb") as dst:
                while chunk := src.read(1024 * 1024):
                    dst.write(chunk)
            if expected and digest(temporary) != expected:
                raise ValueError(f"Checksum mismatch: {path.name}")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    actual = digest(path)
    if expected and actual != expected:
        raise ValueError(f"Checksum mismatch: {path.name}")
    return {"url": url, "file": str(path), "sha256": actual,
            "bytes": path.stat().st_size, "cached": cached,
            "seconds": time.monotonic() - start}


def split_rows(rows, seed):
    """Union relatives BEFORE filtering; prevent indirect cross-split leakage."""
    by_id = {row["acl.id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate example IDs")
    # This release uses literal NA, rather than an empty field, for no match.
    matches = {key: row.get("acl.id.matched", "").strip() for key, row in by_id.items()}
    matches = {key: value for key, value in matches.items() if value not in {"", "NA"}}
    missing = set(matches.values()) - by_id.keys()
    parent = {key: key for key in by_id.keys() | missing}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(a, b):
        ra, rb = find(a), find(b)
        parent[max(ra, rb)] = min(ra, rb)

    texts = {}
    for key, row in by_id.items():
        if key in matches:
            union(key, matches[key])
        normalized = " ".join(unicodedata.normalize("NFKC", row["text"]).casefold().split())
        if normalized in texts:
            union(key, texts[normalized])
        texts[normalized] = key
    groups = {}
    for key, row in by_id.items():
        groups.setdefault(find(key), []).append(row)
    unresolved_groups = {find(key) for key in missing}
    result = {"discovery": [], "check": []}
    exclusions = Counter()
    for group, members in sorted(groups.items()):
        # Target authors used dev for checkpoint selection. Exclude those relatives
        # too, not just the examples explicitly used for gradient updates.
        if any(row["split"] != "test" for row in members):
            exclusions["test_rows_with_train_or_dev_relative"] += sum(
                row["split"] == "test" for row in members)
            continue
        if group in unresolved_groups:
            exclusions["test_rows_with_unresolved_relative"] += len(members)
            continue
        bucket = int(hashlib.sha256(f"{seed}:{group}".encode()).hexdigest(), 16) % 2
        destination = result["discovery" if bucket == 0 else "check"]
        for row in sorted(members, key=lambda x: x["acl.id"]):
            if row["label"] not in {"hate", "nothate"}:
                raise ValueError("Unknown label")
            destination.append({"id": row["acl.id"], "group": group,
                                "text": row["text"], "label": int(row["label"] == "hate"),
                                "round": row["round.base"], "type": row["type"],
                                "level": row["level"], "annotator": row["annotator"]})
    for part in result.values():
        part.sort(key=lambda row: hashlib.sha256(f"{seed}:{row['id']}".encode()).digest())
    audit = {"source_rows": len(rows), "source_splits": dict(Counter(r["split"] for r in rows)),
             "source_groups": len(groups), "excluded": dict(exclusions),
             "unresolved_matches": {"rows": sum(value in missing for value in matches.values()),
                                    "identifiers": len(missing), "components": len(unresolved_groups)},
             "partitions": {name: {"rows": len(part),
                                   "groups": len({r['group'] for r in part}),
                                   "rounds": dict(Counter(r['round'] for r in part)),
                                   "labels": dict(Counter(r['label'] for r in part))}
                            for name, part in result.items()}}
    if not all(result.values()):
        raise ValueError("No independent examples remain")
    return result, audit


def prepare(config_path, directory, *, data_only=False):
    config, directory = read_json(config_path), Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    receipts = []
    previous_path = directory / "manifest.json"
    previous = read_json(previous_path) if previous_path.exists() else {}
    known_hashes = {item["url"]: item["sha256"] for item in previous.get("acquisition", [])}
    data = config["dataset"]
    url = (f"https://raw.githubusercontent.com/{data['repo']}/{data['revision']}/"
           + urllib.parse.quote(data["file"]))
    csv_path = directory / "source.csv"
    receipts.append(download(url, csv_path, data.get("sha256", known_hashes.get(url))))
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    partitions, audit = split_rows(rows, data["split_seed"])
    for name, records in partitions.items():
        write_json(directory / f"{name}.json", records)
    if not data_only:
        for role, model in config["models"].items():
            for filename in ("config.json", "vocab.json", "merges.txt", "tokenizer_config.json",
                             "special_tokens_map.json", model["weights"]):
                url = f"https://huggingface.co/{model['repo']}/resolve/{model['revision']}/{filename}"
                receipts.append(download(url, directory / role / filename,
                                         model["sha256"] if filename == model["weights"] else known_hashes.get(url)))
    manifest = {"config": config, "config_sha256": digest(config_path), "split_audit": audit,
                "partition_sha256": {name: digest(directory / f"{name}.json") for name in partitions},
                "acquisition": receipts, "external_compute_usd": 0,
                "model_license": "not specified in the inspected model cards; no redistribution",
                "local_cost_note": "Wall time/bytes recorded; electricity and prior target training not priced."}
    write_json(directory / "manifest.json", manifest)
    return manifest
