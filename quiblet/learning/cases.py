"""Host-only training case registry. No training path resolves a final case.

A panel belongs to one case and purpose. Its questions are additional to the
entire existing suite, including both public splits and the original CHECK.
"""

import argparse
import hashlib
import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

from ..cases import digest, publish_json, read_json
from ..supervision import fingerprint

LABELS = {"id", "kind", "family", "lineage", "mechanism", "split"}
PATHS = {"directory", "private_sha256", "panel", "panel_sha256"}

# This pair was exposed during development. Moving its directory or changing
# its experiment name cannot make its checkpoints training examples.
TACTLM_ENDPOINTS = {
    "reference": "e79bbf24743f0e687afbeb8c84f90717f038c0edf3ebcbbf5f24e0aafd39efd0",
    "updated": "d36830d524c8983074132e24a5e1cedd4dfd9a0cf82ce511c16acd2b95a2a25c",
}
EXPOSED = {
    *TACTLM_ENDPOINTS.values(),
    # Sorted staged shard digests for the same two checkpoints. Editing
    # tokenizer metadata or generation settings must not create new weights.
    "e3eb1b1ffe49f4eefd021612fb6f3648ece2de73d1d32369d8ec935131a0a0a5",
    "0f3aa864eccac2d51855a4e87c86ae8783abf1dd317263561e485e81bed39cd1",
}


def _entry(entry):
    final = entry.get("split") == "final"
    if (
        set(entry) != (LABELS if final else LABELS | PATHS)
        or any(not isinstance(v, str) or not v.strip() or v != v.strip() for v in entry.values())
        or entry["kind"] not in ("natural", "constructed")
        or entry["split"] not in ("train", "development", "final")
    ):
        raise ValueError("Invalid case metadata. Final cases must be metadata only")
    if final:
        return
    for name in ("private_sha256", "panel_sha256"):
        if not re.fullmatch("[0-9a-f]{64}", entry[name]):
            raise ValueError(f"Bad {name} in case plan")
    if not all(Path(entry[key]).is_absolute() for key in ("directory", "panel")):
        raise ValueError("Register absolute case and independent panel paths")


def _private(entry):
    directory = Path(entry["directory"]).resolve()
    path = directory / "private.json"
    if path.is_symlink() or digest(path) != entry["private_sha256"]:
        raise ValueError("The case changed since registration")
    private = read_json(path)
    models = private["models"]
    if (
        Path(private["bundle"]).resolve() != directory / "bundle"
        or private["healthy"] is not False
        or models["updated"] == models["reference"]
    ):
        raise ValueError("Expected distinct checkpoints and the original update case")
    if digest(directory / "bundle/case.json") != private["bundle_sha256"] or any(
        digest(directory / (name + ".json")) != private[name + "_sha256"]
        for name in ("qualification", "check")
    ):
        raise ValueError("Case inputs differ from their registered hashes")
    files = read_json(directory / "bundle/case.json")["files"]
    weights = []
    for role in ("reference", "updated"):
        manifest = {Path(p).name: v for p, v in files.items() if Path(p).parent == Path(role)}
        if (
            not manifest
            or hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest() != models[role]
        ):
            raise ValueError("Checkpoint identity differs from its manifest")
        shards = sorted(v for name, v in manifest.items() if name.endswith(".safetensors"))
        identity = fingerprint(shards)
        if not shards or identity in weights:
            raise ValueError("Expected distinct checkpoint weights")
        weights.append(identity)
    if any(digest(directory / "bundle" / f) != files[f] for f in ("fit.json", "verify.json")):
        raise ValueError("Public questions differ from the frozen bundle")
    if entry["split"] == "train" and EXPOSED.intersection([*weights, *models.values()]):
        raise ValueError("An exposed development model cannot supply training data")
    return {**private, "weight_identities": weights}


def validate_plan(plan):
    """Validate metadata for every split before issuing any case, including branches."""
    if (
        set(plan) != {"version", "cases"}
        or type(plan["version"]) is not int
        or plan["version"] != 1
        or not isinstance(plan["cases"], list)
        or not plan["cases"]
    ):
        raise ValueError("Expected a version 1 learning plan containing cases")
    ids, groups, pairs = set(), {}, set()
    for entry in plan["cases"]:
        _entry(entry)
        if entry["id"] in ids:
            raise ValueError("Repeated case ID")
        ids.add(entry["id"])
        split = entry["split"]
        keys = [(name, entry[name].casefold()) for name in ("lineage", "mechanism")]
        if split != "final":
            identity = frozenset(_private(entry)["weight_identities"])
            if identity in pairs:
                raise ValueError("Repeated checkpoint pair. Additional attempts are not additional cases")
            pairs.add(identity)
            keys.extend(("checkpoint", checksum) for checksum in identity)
        for key in keys:
            if groups.setdefault(key, split) != split:
                raise ValueError(f"{key[0]} crosses case splits")
    # A private question for one target cannot be a public example for
    # another. Identical panels may be reused within, never between, splits.
    reserved, public, protected = {}, set(), set()
    for entry in plan["cases"]:
        if entry["split"] == "final":
            continue
        private, panel = _load_case(entry)
        if "screen" in private:
            tokenizer = read_json(Path(private["bundle"]) / "case.json")["files"]["updated/tokenizer.json"]
            original = _screen_partitions(Path(private["screen"]["directory"]), tokenizer)
            extra = _screen_partitions(Path(panel["screen"]), tokenizer)
            public.update(original["development"])
            protected.update(original["heldout"], extra["heldout"])
            keys = extra["development"]
        else:
            parts = _causal_parts(private, panel)
            keys = set()
            destinations = {
                "fit": public,
                "verify": public,
                "qualification": protected,
                "protected": protected,
                "check": keys,
            }
            for name, rows in parts.items():
                destinations[name].update(_question_keys(rows))
            for name, token_key in _rendered_keys(private, parts):
                destinations[name].add(token_key)
        for key in keys:
            if reserved.setdefault(key, entry["split"]) != entry["split"]:
                raise ValueError("Independent panel questions cross case splits")
    if not public.isdisjoint(protected):
        raise ValueError("A protected question overlaps a public example")
    if not public.isdisjoint(reserved) or not protected.isdisjoint(reserved):
        raise ValueError("An independent panel overlaps another case")
    return plan


def get_case(plan, case_id, *, split="train"):
    """Return only the requested partition, verifying the pinned case and panel."""
    if split not in ("train", "development"):
        raise ValueError("Final cases are inaccessible to learning")
    for entry in validate_plan(plan)["cases"]:
        if entry["id"] == case_id and entry["split"] == split:
            return dict(entry)
    raise ValueError("Case not registered for this split")


def _prompt_key(prompt):
    return ("prompt", fingerprint(" ".join(unicodedata.normalize("NFC", prompt).split()).casefold()))


def _question_keys(rows):
    for row in rows:
        yield ("id", row["id"])
        yield ("family", row["family"])
        yield _prompt_key(row["prompt"])
        if row.get("source"):
            yield ("source", row["source"]["dataset"], row["source"]["row"])


def _screen_keys(rows, tokenizer=None):
    for row in rows:
        yield ("id", row["id"])
        yield ("family", row["family"])
        yield ("tokens", tokenizer, fingerprint(row["tokens"]))


def _screen_partitions(directory, tokenizer):
    """Compare frozen question identities across backends without opening endpoint answers."""
    manifest = read_json(directory / "manifest.json")
    prompts = {}
    for name, pack in manifest["profile"]["packs"].items():
        path = directory / pack["path"] / "inputs.jsonl"
        if digest(path) != manifest["sources"][name]["inputs.jsonl"]:
            raise ValueError("Frozen screen questions changed")
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row["id"] in prompts:
                    raise ValueError("Duplicate screen question")
                prompts[row["id"]] = _prompt_key(row["prompt"])
    groups = {"development": set(), "heldout": set()}
    families = {}
    for row in read_json(directory / "rendered-inputs.json"):
        if row["split"] not in groups or row["id"] not in prompts:
            raise ValueError("Screen partition differs from its frozen inputs")
        keys = groups[row["split"]]
        keys.update(_screen_keys([row], tokenizer))
        prompt = prompts.pop(row["id"])
        if families.setdefault(prompt, row["family"]) != row["family"]:
            raise ValueError("Equivalent screen prompts must share one question family")
        keys.add(prompt)
    if prompts:
        raise ValueError("Missing screen questions")
    return groups


def _endpoint(directory, role, row):
    """Bind the stored answer and grade to the rendered question and checkpoint."""
    from .. import checkpoint_screen as screen

    path = screen.answerfile(directory, role, row)
    if path.is_symlink():
        raise ValueError("Linked learning screen endpoint")
    data = path.read_bytes()
    record = json.loads(data)
    if (
        record["role"] != role
        or record["prompt_tokens"] != len(row["tokens"])
        or any(record[k] != row[k] for k in ("split", "task", "id", "family", "pack"))
        or record["grade"]["id"] != row["id"]
        or record["grade"]["task"] != row["task"]
    ):
        raise ValueError("Invalid learning screen endpoint")
    return record, hashlib.sha256(data).hexdigest()


def _screen_panel(private, panel):
    """Read only the development partition of a *separate* learning screen."""
    from ..screen import require_stop
    from ..screen_selection import _frozen_inputs

    source = Path(private["screen"]["directory"])
    directory = Path(panel["screen"])
    original = read_json(source / "manifest.json")
    manifest = read_json(directory / "manifest.json")
    profile, baseline = manifest["profile"], original["profile"]
    if (
        digest(source / "manifest.json") != private["screen"]["manifest_sha256"]
        or directory.resolve() == source.resolve()
        or "learning_split" in baseline
        or profile.get("learning_split") != panel["split"]
        or ("protocol" in original) != ("protocol" in manifest)
        or original.get("protocol") != manifest.get("protocol")
        or any(
            manifest[k] != original[k] for k in ("models", "stop_ids", "versions", "dtype", "runner_sha256")
        )
        or any(profile[k] != baseline[k] for k in ("template_date", "primary"))
        or set(profile["packs"]) != set(baseline["packs"])
        or any(
            profile["packs"][name]["max_tokens"] != baseline["packs"][name]["max_tokens"]
            or require_stop(profile["packs"][name]) != require_stop(baseline["packs"][name])
            or ("protocol" not in original and require_stop(baseline["packs"][name]))
            or profile["packs"][name].get("interpreter") != baseline["packs"][name].get("interpreter")
            or manifest["sources"][name]["grading.py"] != original["sources"][name]["grading.py"]
            for name in profile["packs"]
        )
    ):
        raise ValueError("Use a separate, completed screen prepared specifically for this learning split")

    # Apply the same runner, input and model checks as candidate measurement,
    # including when reading an older catalog without an explicit protocol.
    checked_source, original_inputs = _frozen_inputs(source)
    checked_panel, rendered = _frozen_inputs(directory)
    if checked_source != original or checked_panel != manifest:
        raise ValueError("Screen protocol changed during panel verification")
    rows = [r for r in rendered if r["split"] == "development"]
    if set(_screen_keys(original_inputs)).intersection(_screen_keys(rows)):
        raise ValueError("Learning panel overlaps the original screen")
    critical = panel["contract"].get("critical_ids", [])
    if (
        not rows
        or len({r["id"] for r in rows}) != len(rows)
        or not isinstance(critical, list)
        or not set(critical) <= {r["id"] for r in rows}
        or set(original["task_counts"]) != {r["task"] for r in rows}
        or set(panel["contract"]["behaviors"]) != set(original["task_counts"])
    ):
        raise ValueError("A learning screen must preserve every benchmark domain")
    hashes, families = {}, {}
    for row in rows:
        if (
            not row["tokens"]
            or families.setdefault(fingerprint(row["tokens"]), row["family"]) != row["family"]
        ):
            raise ValueError("Rendered questions must have a unique family")
        for role in ("original", "updated"):
            _, hashes[(role, row["id"])] = _endpoint(directory, role, row)
    return {"manifest": digest(directory / "manifest.json"), "endpoints": fingerprint(sorted(hashes.items()))}


@lru_cache(maxsize=32)
def _validate_rendering(directory, bundle_sha256, inputs):
    """Detect prompts that differ in text but become the same target input."""
    from ..causal_lab import CHAT_TEMPLATE_DATE, AutoTokenizer

    if digest(directory / "case.json") != bundle_sha256:
        raise ValueError("Bundle changed during rendering")
    tokenizer = AutoTokenizer.from_pretrained(directory / "updated", local_files_only=True)
    info = read_json(directory / "case.json")
    date = info["execution"].get("chat_template_date", CHAT_TEMPLATE_DATE)
    seen = {}
    for part, family, prompt, tools in inputs:
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tools=json.loads(tools),
            tokenize=False,
            add_generation_prompt=True,
            date_string=date,
        )
        tokens = tokenizer.encode(rendered, add_special_tokens=False)
        if not tokens or seen.setdefault(fingerprint(tokens), (part, family)) != (part, family):
            raise ValueError("Rendered token inputs overlap distinct families or partitions")
    return tuple(
        (part, ("tokens", info["files"]["updated/tokenizer.json"], key)) for key, (part, _) in seen.items()
    )


def _causal_parts(private, panel):
    directory = Path(private["bundle"]).parent
    return {
        "fit": read_json(directory / "bundle/fit.json"),
        "verify": read_json(directory / "bundle/verify.json"),
        "qualification": read_json(directory / "qualification.json"),
        "protected": read_json(directory / "check.json"),
        "check": panel["rows"],
    }


def _rendered_keys(private, parts):
    return _validate_rendering(
        Path(private["bundle"]),
        private["bundle_sha256"],
        tuple(
            (part, r["family"], r["prompt"], json.dumps(r.get("tools")))
            for part, rows in parts.items()
            for r in rows
        ),
    )


def _validate_panel(private, panel):
    from ..causal_evaluation import validate_suite

    if (
        panel["split"] not in ("train", "development")
        or type(panel["max_stable_damage"]) not in (int, float)
        or not 0 <= panel["max_stable_damage"] <= 1
    ):
        raise ValueError("Expected train/development panel and a stable-damage limit")
    if "screen" in private:
        if _screen_panel(private, panel) != panel["screen_identity"]:
            raise ValueError("Independent screen changed")
        return
    if panel["contract"] != private["contract"]:
        raise ValueError("Panel cannot override the causal case contract")
    parts = _causal_parts(private, panel)
    # Check all independent families against the existing split rules. Do not
    # run the reserved checker or expose any part of the panel to the policy.
    validate_suite(
        {
            "version": 1,
            "contract": panel["contract"],
            "parts": {k: v for k, v in parts.items() if k != "protected"},
        }
    )
    if set(_question_keys(panel["rows"])).intersection(_question_keys(parts["protected"])):
        raise ValueError("Learning panel overlaps protected questions")
    _rendered_keys(private, parts)


def prepare_panel(directory, output, *, split, max_stable_damage, rows=None, screen=None, contract=None):
    """Register independent labeled rows or a purpose-marked catalog screen."""
    from ..causal_case import load_private

    directory, output = Path(directory).resolve(), Path(output).resolve()
    if output.is_relative_to(directory / "bundle"):
        raise ValueError("Keep the learning panel outside the public bundle")
    path = directory / "private.json"
    fields = {"directory": str(directory), "split": split, "private_sha256": digest(path)}
    _private(fields)
    private, _ = load_private(path)
    panel = {
        "version": 1,
        "split": split,
        "private_sha256": fields["private_sha256"],
        "max_stable_damage": max_stable_damage,
    }
    if "screen" in private:
        if rows is not None or not screen or not contract:
            raise ValueError("Catalog cases require an independent screen and its contract")
        panel.update(screen=str(Path(screen).resolve()), contract=contract)
        panel["screen_identity"] = _screen_panel(private, panel)
    else:
        if screen is not None or contract is not None or not rows:
            raise ValueError("Supply additional independent causal examples")
        panel.update(rows=rows, contract=private["contract"])
    _validate_panel(private, panel)
    publish_json(output, panel)
    return {**fields, "panel": str(output), "panel_sha256": digest(output)}


def _load_case(case):
    _entry(case)
    if case["split"] == "final":
        raise ValueError("Final cases are inaccessible to learning")
    private = _private(case)
    path = Path(case["panel"])
    if (
        path.is_symlink()
        or path.resolve().is_relative_to(Path(private["bundle"]).resolve())
        or digest(path) != case["panel_sha256"]
    ):
        raise ValueError("Independent panel changed or is exposed to policy")
    panel = read_json(path)
    if (
        panel["version"] != 1
        or panel["split"] != case["split"]
        or panel["private_sha256"] != case["private_sha256"]
    ):
        raise ValueError("Panel belongs to another split or case")
    _validate_panel(private, panel)
    return private, panel


def load_panel(case):
    return _load_case(case)[1]


def public_screen_rows(entry):
    """Verify staged public endpoints without opening any held-out answers."""
    from .. import causal_case, screen_case, screen_selection
    from ..public_scores import score_rows

    path = Path(entry["directory"]) / "private.json"
    if path.is_symlink() or digest(path) != entry["private_sha256"]:
        raise ValueError("The case changed since registration")
    private, info = causal_case.load_private(path)
    if (
        "screen" not in private
        or not info.get("screen_benchmark")
        or private["healthy"] is not False
        or Path(private["bundle"]).resolve() != path.parent.resolve() / "bundle"
    ):
        raise ValueError("Expected a staged public catalog case")
    source = private["screen"]
    directory = Path(source["directory"])
    manifest, rendered = screen_selection._frozen_inputs(directory)
    if (
        digest(directory / "manifest.json") != source["manifest_sha256"]
        or "learning_split" in manifest["profile"]
        or read_json(path.with_name("qualification.json"))
        != {"status": "exploratory", "baseline_manifest_sha256": source["manifest_sha256"]}
    ):
        raise ValueError("Public catalog manifest or role changed")
    assignment = screen_case.public_splits(rendered)
    public = {r["id"]: r for r in rendered if r["split"] == "development"}
    if len({r["id"] for r in rendered}) != len(rendered) or set(source["heldout_ids"]) != {
        r["id"] for r in rendered if r["split"] == "heldout"
    }:
        raise ValueError("Inconsistent screen partitions")
    rows = []
    for split in ("fit", "verify"):
        expected = [k for k, r in public.items() if assignment[r["family"]] == split]
        questions = score_rows(private["bundle"], split)
        if (
            not expected
            or expected != source["public_ids"][split]
            or expected != [r["id"] for r in questions]
            or {r["behavior"] for r in questions} != set(manifest["task_counts"])
        ):
            raise ValueError("Public catalog coverage changed")
        for question in questions:
            key = question["id"]
            frozen = public[key]
            row = {"id": key, "behavior": frozen["task"], "family": frozen["family"]}
            if question["family"] != row["family"] or question["behavior"] != row["behavior"]:
                raise ValueError("Public catalog family or task changed")
            if "metric" in question:
                row["metric"] = question["metric"]
            for role, name in (("reference", "original"), ("updated", "updated")):
                record, checksum = _endpoint(directory, name, frozen)
                if checksum != source["endpoint_files_sha256"][name][key]:
                    raise ValueError("Public catalog endpoint changed")
                if (
                    record["answer"] != question[role + "_answer"]
                    or record["grade"] != question[role + "_grade"]
                ):
                    raise ValueError("Public catalog evidence differs from the frozen bundle")
                row[role] = question[role + ("_score" if "metric" in row else "_correct")]
            rows.append({**row, "proposed": row["updated"]})
    return rows


def require_screen_qualification(entry):
    """Pool the two public splits for qualification only, after validating the independent panel."""
    from .assessment import endpoint_checks, score_outcomes

    panel = load_panel(entry)
    if "screen_identity" not in panel:
        raise ValueError("Expected a learning catalog case with a separate frozen screen")
    path = Path(entry["directory"]) / "private.json"
    rows = public_screen_rows(entry)
    # Evaluate only the endpoint criteria. Recovery and patch side effects
    # remain unknown until a submitted program reaches independent checking.
    score = score_outcomes(rows, panel["contract"], max_stable_damage=panel["max_stable_damage"])
    checks = endpoint_checks(score["checks"])
    if not checks or any(v != "pass" for v in checks.values()):
        raise ValueError("Public catalog qualification failed or has insufficient independent families")
    if digest(path) != entry["private_sha256"] or digest(entry["panel"]) != entry["panel_sha256"]:
        raise ValueError("Learning case changed during qualification")
    return fingerprint({"case": entry, "checks": checks, "public_rows": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, help="Prepared update directory")
    parser.add_argument("output", type=Path, help="New private panel JSON path")
    parser.add_argument("--split", choices=("train", "development"), required=True)
    parser.add_argument("--max-stable-damage", type=float, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--rows", type=Path, help="Independent rows in causal suite format")
    inputs.add_argument(
        "--screen", type=Path, help="Separate screen with profile.learning_split set before preparation"
    )
    parser.add_argument("--contract", type=Path, help="Required for catalog screens only")
    args = parser.parse_args()
    print(
        json.dumps(
            prepare_panel(
                args.case,
                args.output,
                split=args.split,
                max_stable_damage=args.max_stable_damage,
                rows=read_json(args.rows) if args.rows else None,
                screen=args.screen,
                contract=read_json(args.contract) if args.contract else None,
            ),
            indent=2,
        )
    )
