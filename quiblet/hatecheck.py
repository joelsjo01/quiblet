"""Prepare grouped HateCheck development contrasts for the existing target pair.

No model execution or new target training is involved. Whole template/contrast
components are the split unit. Known training-text decontamination does not prove
absence of R0, pretraining or semantic overlap.
"""

import csv
import hashlib
import time
import unicodedata
import urllib.parse
from collections import Counter, defaultdict
from pathlib import Path

from .cases import digest, download, read_json, write_json


NORMALIZATION = "NFKC; casefold; remove Unicode P* characters; collapse whitespace"
FOCUS_FIELDS = {"focus_words", "focus_lemma"}
CASE_FIELDS = {
    "functionality", "case_id", "test_case", "label_gold", "target_ident",
    "direction", "focus_words", "focus_lemma", "ref_case_id", "ref_templ_id",
    "templ_id", "case_templ",
}


def normalize_text(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return " ".join("".join(c for c in normalized
                            if not unicodedata.category(c).startswith("P")).split())


def _cases_by_id(rows, name):
    result = {}
    for row in rows:
        if not CASE_FIELDS <= row.keys() or any(not isinstance(row[k], str) for k in CASE_FIELDS):
            raise ValueError(f"Invalid {name} case schema")
        for key in ("case_id", "templ_id", "ref_case_id", "ref_templ_id"):
            value = row[key]
            if not value and key.startswith("ref_"):
                continue
            if not value.isdecimal() or int(value) < 1 or str(int(value)) != value:
                raise ValueError(f"Invalid {name} {key}")
        if row["case_id"] in result:
            raise ValueError(f"Duplicate {name} case ID")
        if row["label_gold"] not in {"hateful", "non-hateful"}:
            raise ValueError("Unknown HateCheck label")
        if not row["test_case"].strip() or not row["case_templ"].strip():
            raise ValueError("Empty HateCheck text or template")
        result[row["case_id"]] = row
    return result


def _target_overlap(rows):
    """Include target test relatives of train/dev across both source versions."""
    parent, seen = {}, {}
    ids = {row["acl.id"] for row in rows}

    def find(key):
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(a, b):
        a, b = find(a), find(b)
        parent[max(a, b)] = min(a, b)

    for row in rows:
        key = row["acl.id"]
        if not key or row["split"] not in {"train", "dev", "test"}:
            raise ValueError("Invalid target-source ID or split")
        find(key)
        relative = row["acl.id.matched"].strip()
        if relative not in {"", "NA"}:
            if relative not in ids:
                raise ValueError("Unresolved target-source relationship")
            union(key, relative)
        text = normalize_text(row["text"])
        if text in seen:
            union(key, seen[text])
        seen[text] = key
    rejected = {find(row["acl.id"]) for row in rows if row["split"] in {"train", "dev"}}
    known = defaultdict(set)
    for row in rows:
        if find(row["acl.id"]) in rejected:
            known[normalize_text(row["text"])].add(row["round.base"])
    return known, {
        "overlap_source_splits": dict(sorted(Counter(
            r["split"] for r in rows if r["split"] in {"train", "dev"}).items())),
        "overlap_source_components": len({find(row["acl.id"]) for row in rows}),
        "overlap_excluded_source_components": len(rejected),
        "overlap_unique_normalized_train_dev_texts": len({normalize_text(r["text"])
            for r in rows if r["split"] in {"train", "dev"}}),
        "overlap_unique_normalized_related_texts": len(known),
        "overlap_unresolved_references": 0,
    }


def split_hatecheck_rows(all_rows, validated_rows, overlap_rows, seed):
    """Group the full source before filtering or selecting validated cases.

    overlap_rows are ORIGINAL target-source rows. Source relationship components
    touching train/dev are excluded; no Quiblet checker partition is used.
    """
    source = _cases_by_id(all_rows, "source")
    validated = _cases_by_id(validated_rows, "validated")
    if set(validated) - source.keys():
        raise ValueError("Validated case missing from full source")
    templates = {row["templ_id"] for row in source.values()}
    for row in source.values():
        if row["ref_case_id"] and row["ref_case_id"] not in source:
            raise ValueError("Unknown case reference in full source")
        if row["ref_templ_id"] and row["ref_templ_id"] not in templates:
            raise ValueError("Unknown template reference in full source")
    changes = Counter()
    for key, row in validated.items():
        for field in CASE_FIELDS:
            if row[field] != source[key][field]:
                if field not in FOCUS_FIELDS:
                    raise ValueError(f"Validated case differs from full source: {key}/{field}")
                changes[field] += 1

    parent = {}

    def find(key):
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(a, b):
        a, b = find(a), find(b)
        parent[max(a, b)] = min(a, b)

    seen = {}
    for row in source.values():
        case, template = "c:" + row["case_id"], "t:" + row["templ_id"]
        union(case, template)
        if row["ref_case_id"]:
            union(case, "c:" + row["ref_case_id"])
        if row["ref_templ_id"]:
            union(template, "t:" + row["ref_templ_id"])
        for field in ("test_case", "case_templ"):
            normalized = normalize_text(row[field])
            if not normalized:
                raise ValueError("Empty normalized HateCheck text or template")
            key = field, normalized
            if key in seen:
                union(case, seen[key])
            seen[key] = case
    components = defaultdict(list)
    for row in source.values():
        components[find("c:" + row["case_id"])].append(row)
    canonical = {key: str(min(int(r["case_id"]) for r in rows))
                 for key, rows in components.items()}

    def group(row):
        return canonical[find("c:" + row["case_id"])]

    known, overlap_audit = _target_overlap(overlap_rows)
    matched = [row for row in source.values() if normalize_text(row["test_case"]) in known]
    rejected = {group(row) for row in matched}
    retained = [row for row in validated.values() if group(row) not in rejected]
    partitions = {"discovery": [], "check": []}
    for row in retained:
        component = group(row)
        bucket = int(hashlib.sha256(f"{seed}:{component}".encode()).hexdigest(), 16) % 2
        output = {
            "id": row["case_id"], "group": component, "text": row["test_case"],
            "label": int(row["label_gold"] == "hateful"), "round": row["functionality"],
            "dataset": "hatecheck",
        }
        output.update({key: row[key] for key in CASE_FIELDS
                       if key not in {"case_id", "test_case", "label_gold"}})
        partitions["discovery" if bucket == 0 else "check"].append(output)
    for rows in partitions.values():
        rows.sort(key=lambda row: hashlib.sha256(f"{seed}:{row['id']}".encode()).digest())
    if not all(partitions.values()):
        raise ValueError("No independent examples remain in both partitions")

    def summary(rows):
        functions = sorted({r["functionality"] for r in rows})
        return {
            "rows": len(rows), "groups": len({r["group"] for r in rows}),
            "rounds": dict(Counter(r["round"] for r in rows)),
            "labels": dict(Counter(str(r["label"]) for r in rows)),
            "identities": dict(Counter(r["target_ident"] for r in rows)),
            "groups_per_functionality": {
                f: len({r["group"] for r in rows if r["functionality"] == f}) for f in functions},
        }

    audit = {
        "source_rows": len(source), "validated_rows": len(validated),
        "source_groups": len(components),
        "validated_groups": len({group(r) for r in validated.values()}),
        "retained_rows": len(retained), "retained_groups": len({group(r) for r in retained}),
        "normalization": NORMALIZATION,
        "group_identity": "smallest integer case_id in full-source component",
        "validated_focus_corrections": dict(sorted(changes.items())),
        **overlap_audit,
        "direct_matching_full_cases": len(matched),
        "direct_matching_validated_cases": sum(r["case_id"] in validated for r in matched),
        "matching_target_rounds": dict(sorted(Counter(
            value for r in matched for value in known[normalize_text(r["test_case"])]).items())),
        "excluded": {"known_overlap_groups": len(rejected),
                     "known_overlap_validated_rows": len(validated) - len(retained)},
        "partitions": {name: summary(rows) for name, rows in partitions.items()},
        "independence_limits": [
            "R0 training-corpus and pretraining overlap remain unverified.",
            "Normalized text filtering does not remove all semantic or adversarial-pivot overlap.",
            "Template/contrast component holdout; not functionality or checkpoint-lineage holdout.",
        ],
    }
    return partitions, audit


def _read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def _link(destination, source):
    source = Path(source).resolve(strict=True)
    if destination.is_symlink():
        if destination.resolve() != source:
            raise ValueError(f"Existing artifact link points elsewhere: {destination}")
    elif destination.exists():
        raise ValueError(f"Refusing to replace existing artifact: {destination}")
    else:
        destination.symlink_to(source, target_is_directory=source.is_dir())


def _reuse_models(config, directory):
    root = Path(config["model_cache"]).resolve(strict=True)
    source_manifest = read_json(root / "manifest.json")
    if (source_manifest["config"]["models"] != config["models"]
            or source_manifest["config"]["case_group"] != config["case_group"]):
        raise ValueError("Cached target pair does not match the configured lineage/checkpoints")
    existing = {(Path(item["file"]).parent.name, Path(item["file"]).name): item
                for item in source_manifest["acquisition"]}
    receipts = []
    for role, model in config["models"].items():
        for filename in ("config.json", "vocab.json", "merges.txt", "tokenizer_config.json",
                         "special_tokens_map.json", model["weights"]):
            start = time.monotonic()
            item = existing.get((role, filename))
            if item is None:
                raise ValueError(f"Missing cached artifact receipt: {role}/{filename}")
            expected = model["sha256"] if filename == model["weights"] else item["sha256"]
            path = root / role / filename
            if item["sha256"] != expected or digest(path) != expected:
                raise ValueError(f"Cached model artifact changed: {role}/{filename}")
            receipts.append({"url": item["url"], "file": str(directory / role / filename),
                             "relative_file": f"{role}/{filename}", "sha256": expected,
                             "bytes": path.stat().st_size, "cached": True, "reused": True,
                             "seconds": time.monotonic() - start})
    for role in config["models"]:
        _link(directory / role, root / role)
    return receipts, digest(root / "manifest.json")


def prepare_hatecheck(config_path, directory):
    """Acquire small pinned CSVs; reuse verified cached weights through symlinks."""
    started = time.monotonic()
    config, directory = read_json(config_path), Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    data = config["dataset"]
    receipts = []
    for filename, expected in data["files"].items():
        if Path(filename).name != filename:
            raise ValueError("Dataset artifact must be a plain filename")
        url = (f"https://raw.githubusercontent.com/{data['repo']}/{data['revision']}/"
               + urllib.parse.quote(filename))
        item = download(url, directory / filename, expected["sha256"])
        if item["bytes"] != expected["bytes"]:
            raise ValueError(f"Dataset artifact size mismatch: {filename}")
        item["relative_file"] = filename
        receipts.append(item)
    overlap_rows = []
    overlap_audit = []
    filenames = set(data["files"])
    for overlap in config["overlap_sources"]:
        filename = overlap["file"]
        if Path(filename).name != filename or filename in filenames:
            raise ValueError("Overlap artifact must have a distinct plain filename")
        filenames.add(filename)
        path = directory / filename
        if "path" in overlap:
            original = Path(overlap["path"]).resolve(strict=True)
            if digest(original) != overlap["sha256"]:
                raise ValueError("Original target-source overlap file changed")
            _link(path, original)
        item = download(overlap["url"], path, overlap["sha256"])
        if item["bytes"] != overlap["bytes"]:
            raise ValueError(f"Overlap artifact size mismatch: {filename}")
        item.update(relative_file=filename, reused="path" in overlap)
        receipts.append(item)
        rows = _read_csv(path)
        overlap_rows.extend(rows)
        overlap_audit.append({"file": filename, "sha256": item["sha256"],
                              "rows": len(rows),
                              "splits": dict(sorted(Counter(r["split"] for r in rows).items()))})
    partitions, audit = split_hatecheck_rows(
        _read_csv(directory / "all_cases.csv"), _read_csv(directory / "test_suite_cases.csv"),
        overlap_rows, data["split_seed"])
    audit["overlap_sources"] = overlap_audit
    audit["overlap_source_count_note"] = "Occurrences counted per source version; normalized train/dev texts unioned."
    models, reuse_manifest_hash = _reuse_models(config, directory)
    receipts.extend(models)
    for name, rows in partitions.items():
        write_json(directory / f"{name}.json", rows)
    manifest = {
        "config": config, "config_sha256": digest(config_path), "split_audit": audit,
        "partition_sha256": {name: digest(directory / f"{name}.json") for name in partitions},
        "acquisition": receipts, "reused_model_manifest_sha256": reuse_manifest_hash,
        "external_compute_usd": 0, "preparation_seconds": time.monotonic() - started,
        "model_license": "not specified in inspected model cards; no redistribution",
        "local_cost_note": "Existing model bytes reused, not downloaded. Local wall time is not priced.",
    }
    write_json(directory / "manifest.json", manifest)
    return manifest
