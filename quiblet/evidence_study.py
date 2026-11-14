"""Finite repair-evidence comparison: FIT, freeze all selections, CHECK, replay.

Discovery functions have no access to CHECK. The checker accepts only the frozen
selected arrays and evaluates them through actual model parameters.
"""

import argparse
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from . import head_repair as hr
from .cases import digest, read_json, write_json
from .runner import environment, load_partition, source_hashes
from .targets import TargetPair, tensor_digest


def versions():
    return {**environment(), **{n: importlib.metadata.version(n) for n in
                               ("osqp", "scipy", "scikit-learn")}}


def arrays(path):
    with np.load(path, allow_pickle=False) as value:
        return {k: value[k] for k in value.files}


def score(labels, updated, proposed, reference=None, categories=None):
    """Prediction-only checker; shortcut errors are never called regressions."""
    labels = np.asarray(labels)
    if labels.ndim != 1 or not len(labels) or not np.isin(labels, [0, 1]).all():
        raise ValueError("Expected nonempty binary labels")
    for logits in (updated, proposed) + (() if reference is None else (reference,)):
        hr.finite_array(logits, shape=(len(labels), 2))
    old, new = updated.argmax(1), proposed.argmax(1)
    correct = old == labels
    affected = ~correct
    if reference is not None:
        affected &= reference.argmax(1) == labels
    recovered = int((affected & (new == labels)).sum())
    lost = int((correct & (new != labels)).sum())
    result = {"n": len(labels), "primary_kind": "original_errors" if reference is None else "update_regressions",
              "affected": int(affected.sum()), "recovered": recovered,
              "recovery_fraction": recovered / int(affected.sum()) if affected.any() else None,
              "original_correct": int(correct.sum()), "corrected_errors": int((~correct & (new == labels)).sum()),
              "losses": lost, "correct": int((new == labels).sum()),
              "valid_repair": recovered > 0 and lost == 0}
    if reference is not None:
        ref_ok = reference.argmax(1) == labels
        result.update(gain_losses=int((~ref_ok & correct & (new != labels)).sum()),
                      both_correct_losses=int((ref_ok & correct & (new != labels)).sum()))
    if categories is not None:
        if len(categories) != len(labels):
            raise ValueError("Category length differs")
        categories = np.asarray(categories, dtype=str)
        result["groups"] = {g: {"n": int((categories == g).sum()),
                                    "correct": int(((categories == g) & (new == labels)).sum())}
                            for g in sorted(set(categories))}
        result["worst_group_accuracy"] = min(v["correct"] / v["n"] for v in result["groups"].values())
    return result


def category(row):
    if "category" in row:
        return str(row["category"])
    if "place" in row:
        return str(2 * int(row["label"]) + int(row["place"]))
    return str(row.get("functionality", row["label"]))


def load_discovery(case):
    directory = Path(case["discovery"])
    if case["kind"] == "update":
        from .investigation_task import load_task
        task, data, raw = load_task(directory)
    elif case["kind"] == "shortcut":
        from . import shortcut_case
        task, data = read_json(directory / "task.json"), read_json(directory / "data.json")
        if digest(shortcut_case.__file__) != task["backend_source_sha256"]:
            raise ValueError("Shortcut backend differs from feature acquisition")
        if any(importlib.metadata.version(name) != version for name, version in task["environment"].items()):
            raise ValueError("Shortcut environment differs from feature acquisition")
        for name, key in (("assets.npz", "assets_sha256"), ("data.json", "data_sha256")):
            if digest(directory / name) != task[key]:
                raise ValueError("Changed shortcut feature export")
        raw = arrays(directory / "assets.npz")
        if any("check" in k or "reference" in k for k in raw):
            raise ValueError("Shortcut discovery contains forbidden CHECK or invented reference")
    else:
        raise ValueError("Unknown case kind")
    for part in ("fit", "verify"):
        n = len(raw[part + "_labels"])
        hr.finite_array(raw[part + "_features"], shape=(n, raw["weight"].shape[1]))
        if case["kind"] == "shortcut":
            hr.compare_logits(hr.head_logits(raw[part + "_features"], raw["weight"], raw["bias"]),
                              raw[part + "_updated"], task["config"]["logit_tolerance"])
    if [r["label"] for r in data["fit_rows"]] != raw["fit_labels"].tolist():
        raise ValueError("FIT labels/rows differ")
    if {r["group"] for r in data["fit_rows"]} & set(data["verify_groups"]):
        raise ValueError("Discovery provenance groups overlap")
    return task, data, raw


def select(candidates, method):
    """The sole selector; takes development scores only, never CHECK."""
    chosen, best = 0, (0, 0.0, 0)
    for c in candidates[1:]:
        if c["method"] != method or not c["deployed_feasible"] or c["fit"]["losses"] or c["verify"]["losses"]:
            continue
        recovered = c["fit"]["recovered"] + c["verify"]["recovered"]
        key = (recovered, -c["patch_norm"], -c["id"])
        if recovered > 0 and key > best:
            chosen, best = c["id"], key
    return chosen


def discover_case(case, config, output):
    from .balanced_head import fit_balanced_heads
    from .evidence_selection import search_evidence
    started = time.monotonic()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    task, data, raw = load_discovery(case)
    y, x = raw["fit_labels"], raw["fit_features"]
    updated = raw["fit_updated"].argmax(1)
    affected = updated != y
    if case["kind"] == "update":
        affected &= raw["fit_reference"].argmax(1) == y
    repairs, protected = np.flatnonzero(affected).tolist(), np.flatnonzero(updated == y).tolist()
    categories = [category(r) for r in data["fit_rows"]]
    grouped = {g: [i for i in repairs if categories[i] == g] for g in sorted(set(categories))}
    grouped = {g: v for g, v in grouped.items() if v}
    signed = (2 * y.astype(np.float64) - 1)[:, None] * np.column_stack((x.astype(np.float64), np.ones(len(x))))
    base = np.r_[raw["weight"][1].astype(np.float64) - raw["weight"][0],
                 float(raw["bias"][1]) - float(raw["bias"][0])]
    def observe(candidate):
        receipt = {"id": candidate["id"], "method": candidate["method"],
                   "correction_id": candidate["correction_id"], "solver": candidate["solver"]}
        with (output / "attempts.jsonl").open("a") as stream:
            stream.write(json.dumps(receipt, allow_nan=False) + "\n")
        if candidate["id"] % 10 == 0:
            print(case["id"], candidate["id"], candidate["method"], candidate["status"], flush=True)
    numerical = search_evidence(signed, base, repairs, protected,
                                correction_groups=grouped, config=config["solver"], on_candidate=observe)
    balanced = fit_balanced_heads(x, y, raw["weight"], raw["bias"], categories,
                                  **config["balanced_head"]) if repairs else {"candidates": [], "attempts": [], "costs": {}}
    weights, biases, candidates = [], [], []
    scoring_seconds = 0.0
    deployed_fit_scores = 0

    def add(method, weight, bias, metadata, feasible):
        nonlocal scoring_seconds
        start = time.monotonic()
        weight, bias = np.asarray(weight, dtype=np.float32), np.asarray(bias, dtype=np.float32)
        scores = {}
        for part in ("fit", "verify"):
            scores[part] = score(raw[part + "_labels"], raw[part + "_updated"],
                                 hr.head_logits(raw[part + "_features"], weight, bias),
                                 raw.get(part + "_reference"), categories if part == "fit" else None)
        norm = float(np.sqrt(np.sum((weight.astype(np.float64) - raw["weight"]) ** 2)
                             + np.sum((bias.astype(np.float64) - raw["bias"]) ** 2)))
        candidates.append({"id": len(candidates), "method": method, "patch_norm": norm,
                           "deployed_feasible": bool(feasible), **scores, "details": metadata})
        weights.append(weight); biases.append(bias)
        scoring_seconds += time.monotonic() - start

    add("unchanged", raw["weight"], raw["bias"], {}, True)
    for candidate in numerical["candidates"]:
        item = dict(candidate)
        delta = item.pop("delta")
        # Solvers can fail or prove infeasibility; retain metadata without pretending
        # an invalid sentinel vector is a candidate patch.
        if delta is None:
            continue
        weight = (raw["weight"].astype(np.float64) + np.outer([-.5, .5], delta[:-1])).astype(np.float32)
        bias = (raw["bias"].astype(np.float64) + np.array([-.5, .5]) * delta[-1]).astype(np.float32)
        values = hr.head_logits(x, weight, bias)
        deployed_fit_scores += len(x)
        margins = (2 * y - 1) * (values[:, 1].astype(np.float64) - values[:, 0])
        indices = item["constraint_ids"]
        residual = float(np.maximum(np.asarray(item["required_margins"]) - margins[indices], 0).max(initial=0))
        feasible = residual <= config["solver"]["deployed_margin_tolerance"] and bool((values[indices].argmax(1) == y[indices]).all())
        item["deployed_primal_residual"] = residual
        add(item["method"], weight, bias, item, feasible)
    for candidate in balanced["candidates"]:
        item = dict(candidate)
        weight, bias = item.pop("weight"), item.pop("bias")
        add("balanced_head", weight, bias, item, True)
    chosen = {method: select(candidates, method) for method in config["methods"]}
    # Full attempts, including infeasible/unresolved solves, are preserved separately.
    for candidate in numerical["candidates"]:
        if candidate["delta"] is not None:
            candidate["delta"] = candidate["delta"].tolist()
    numerical_path = output / "numerical.json"
    write_json(numerical_path, numerical)
    balanced_metadata = {k: v for k, v in balanced.items() if k != "candidates"}
    def serial(value):
        if isinstance(value, np.ndarray): return value.tolist()
        if isinstance(value, np.generic): return value.item()
        if isinstance(value, dict): return {k: serial(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)): return [serial(v) for v in value]
        return value
    write_json(output / "balanced.json", serial(balanced_metadata))
    patch_sha = hr.save_arrays(output / "patches.npz", {"weights": np.stack(weights), "biases": np.stack(biases)})
    report = {"case": case, "task_sha256": digest(Path(case["discovery"]) / "task.json"),
              "patches_sha256": patch_sha, "numerical_sha256": digest(numerical_path),
              "balanced_sha256": digest(output / "balanced.json"), "candidates": serial(candidates),
              "selected": chosen, "fit_regressions_or_errors": repairs, "fit_protected": protected,
              "shared_acquisition": task.get("shared_acquisition", {}),
              "costs": {"wall_seconds": time.monotonic() - started, "scoring_seconds": scoring_seconds,
                        "head_example_scores": (len(candidates) + 1) * (len(y) + len(raw["verify_labels"])) + deployed_fit_scores,
                        "head_score_accounting": "All candidate FIT/VERIFY scores, numerical deployed feasibility FIT scores, and one original-head reconstruction of FIT/VERIFY; solver algebra and logistic fits charged separately.",
                        "numerical": numerical["costs"], "balanced": serial(balanced.get("costs", {}))}}
    write_json(output / "study.json", report)
    return report


def discover(config_path, output):
    from .evidence_selection import default_config
    started = time.monotonic()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    config = read_json(config_path)
    if "solver" not in config:
        config["solver"] = default_config()
    protocol = {"config": config, "config_sha256": digest(config_path), "environment": versions(),
                "source_sha256": source_hashes()}
    write_json(output / "protocol.json", protocol)
    with ZipFile(output / "source.zip", "w", ZIP_DEFLATED) as archive:
        for path in protocol["source_sha256"]:
            archive.write(path, path)
        for path in sorted(Path("configs").glob("*.json")):
            archive.write(path, str(path))
    reports = {}
    for case in config["cases"]:
        print("discover", case["id"], flush=True)
        report = discover_case(case, config, output / case["id"])
        reports[case["id"]] = {"study_sha256": digest(output / case["id"] / "study.json"), "selected": report["selected"]}
        print("selected", case["id"], report["selected"], flush=True)
    if source_hashes() != protocol["source_sha256"]:
        raise ValueError("Source changed during discovery; preserve run without opening CHECK")
    freeze = {"phase": "selections_frozen", "protocol_sha256": digest(output / "protocol.json"),
              "source_archive_sha256": digest(output / "source.zip"), "cases": reports,
              "wall_seconds": time.monotonic() - started}
    write_json(output / "selections.json", freeze)
    return freeze


def _check(output, case_id, *, replay=False, progress=None):
    started = time.monotonic()
    output = Path(output)
    freeze, protocol = read_json(output / "selections.json"), read_json(output / "protocol.json")
    required_cases = {case["id"] for case in protocol["config"]["cases"]}
    if (freeze.get("phase") != "selections_frozen" or set(freeze.get("cases", {})) != required_cases
            or case_id not in required_cases):
        raise ValueError("Every configured case must have a frozen selection before CHECK")
    if digest(output / "protocol.json") != freeze["protocol_sha256"] or digest(output / "source.zip") != freeze["source_archive_sha256"]:
        raise ValueError("Frozen protocol/archive changed")
    if source_hashes() != protocol["source_sha256"] or versions() != protocol["environment"]:
        raise ValueError("Replay requires frozen source/environment")
    # Validate EVERY frozen selection, not merely the case currently being checked.
    for name, identity in freeze["cases"].items():
        if digest(output / name / "study.json") != identity["study_sha256"]:
            raise ValueError("A frozen case selection changed")
    directory = output / case_id
    study = read_json(directory / "study.json")
    case = study["case"]
    validation_started = time.monotonic()
    task, data, raw = load_discovery(case)
    discovery_validation_seconds = time.monotonic() - validation_started
    if digest(Path(case["discovery"]) / "task.json") != study["task_sha256"] or digest(directory / "patches.npz") != study["patches_sha256"]:
        raise ValueError("Frozen case/patch changed")
    stage = "replay" if replay else "check"
    report_path = directory / (stage + ".json")
    if report_path.exists() or (directory / (stage + "-registration.json")).exists():
        raise FileExistsError("Preserve earlier check/replay")
    write_json(directory / (stage + "-registration.json"), {"selections_sha256": digest(output / "selections.json"),
                                                           "study_sha256": digest(directory / "study.json")})
    patches = arrays(directory / "patches.npz")
    if digest(Path(task["data_directory"]) / "manifest.json") != task["manifest_sha256"]:
        raise ValueError("Target manifest changed")
    if case["kind"] == "update":
        pair = TargetPair(task["data_directory"], device=task["device"], healthy=task["healthy"])
        if progress is not None: progress["pair"] = pair
        rows = load_partition(task["data_directory"], "check", pair.manifest)
        head, extract, patch = hr.head(pair), lambda inputs: hr.extract_features(pair, inputs), lambda w, b: hr.head_patch(pair, w, b)
    else:
        from .shortcut_case import ShortcutTarget, load_rows
        pair = ShortcutTarget(task["data_directory"], device=task["device"])
        if progress is not None: progress["pair"] = pair
        rows = load_rows(task["data_directory"], "check")
        head, extract, patch = pair.head(), pair.extract_features, pair.patch
    if {r["group"] for r in rows} & ({r["group"] for r in data["fit_rows"]} | set(data["verify_groups"])):
        raise ValueError("CHECK provenance overlaps discovery")
    original_hash = tensor_digest(pair.model.state_dict())
    expected_hash = task.get("updated_state_sha256", task.get("original_state_sha256"))
    if expected_hash is None or original_hash != expected_hash:
        raise ValueError("Complete target state differs from discovery")
    for actual, expected in ((head.weight.detach().cpu().numpy(), raw["weight"]), (head.bias.detach().cpu().numpy(), raw["bias"])):
        if not np.array_equal(actual, expected): raise ValueError("Target head changed since discovery")
    inputs, labels = pair.inputs(rows), np.array([r["label"] for r in rows])
    features, updated = extract(inputs)
    observed = {"features": features, "updated": updated, "labels": labels}
    tolerance = task["config"]["logit_tolerance"]
    reconstruction = hr.compare_logits(hr.head_logits(features, raw["weight"], raw["bias"]), updated, tolerance)
    reference = None
    if case["kind"] == "update":
        with pair.intervention({"kind": "weights", "alpha": 0}):
            reference = pair.ordinary(inputs).numpy()
        observed["reference"] = reference
    results = {"unchanged": score(labels, updated, updated, reference, [category(r) for r in rows])}
    if reference is not None:
        results["rollback"] = score(labels, updated, reference, reference, [category(r) for r in rows])
    checks, seen = {}, {}
    for method, index in study["selected"].items():
        w, b = patches["weights"][index], patches["biases"][index]
        identity = hashlib.sha256(w.tobytes() + b.tobytes()).hexdigest()
        if index == 0:
            proposed = updated
        elif identity in seen:
            proposed = seen[identity]
        else:
            # Check no-op and exception cleanup on a small slice; selected patch
            # itself is independently executed on the entire checking partition.
            clean = pair.ordinary(inputs[:8]).numpy()
            with patch(raw["weight"], raw["bias"]):
                noop = pair.ordinary(inputs[:8]).numpy()
            try:
                with patch(w, b):
                    pair.ordinary(inputs[:8])
                    raise RuntimeError("intentional evidence-study cleanup")
            except RuntimeError as error:
                if str(error) != "intentional evidence-study cleanup": raise
            restored = pair.ordinary(inputs[:8]).numpy()
            with patch(w, b):
                proposed = pair.ordinary(inputs).numpy()
            checks[method] = {"noop": hr.compare_logits(noop, clean, tolerance),
                              "exception_restore": hr.compare_logits(restored, clean, tolerance),
                              "cached_vs_live": hr.compare_logits(proposed, hr.head_logits(features, w, b), tolerance)}
            seen[identity] = proposed
        observed["selected_" + method] = proposed
        results[method] = score(labels, updated, proposed, reference, [category(r) for r in rows])
    if tensor_digest(pair.model.state_dict()) != original_hash:
        raise AssertionError("Target state leaked between repairs")
    report = {"stage": stage, "selections_sha256": digest(output / "selections.json"), "case_id": case_id,
              "scores": results, "selected": study["selected"], "live_checks": checks,
              "original_head_reconstruction": reconstruction, "restored_state_sha256": original_hash,
              "rows": [{k: v for k, v in row.items() if k != "text"} for row in rows],
              "costs": pair.costs(), "wall_seconds": time.monotonic() - started,
              "cached_validation": {"head_example_scores": len(raw["fit_labels"]) + len(raw["verify_labels"]) + len(labels) * (1 + len(seen)),
                                    "discovery_validation_seconds": discovery_validation_seconds,
                                    "interpretation": "Cached head arithmetic: discovery identity reconstruction, CHECK original-head reconstruction and each distinct selected live patch comparison. No additional full target forwards; time is included in wall."}}
    if replay:
        previous = read_json(directory / "check.json")
        if digest(directory / "check.npz") != previous["raw_sha256"]:
            raise ValueError("Original CHECK arrays changed")
        prior = arrays(directory / "check.npz")
        report["replay_exact"] = set(prior) == set(observed) and all(
            prior[k].dtype == observed[k].dtype and prior[k].shape == observed[k].shape
            and prior[k].tobytes() == observed[k].tobytes() for k in prior)
        if not report["replay_exact"] or previous["scores"] != report["scores"] or previous["rows"] != report["rows"]:
            raise AssertionError("Fresh replay differs")
        report["check_sha256"] = digest(directory / "check.json")
    if source_hashes() != protocol["source_sha256"]:
        raise ValueError("Source changed during checking")
    report["raw_sha256"] = hr.save_arrays(directory / (stage + ".npz"), observed)
    write_json(report_path, report)
    return report


def check(output, case_id, *, replay=False):
    started = time.monotonic()
    progress = {}
    try:
        return _check(output, case_id, replay=replay, progress=progress)
    except Exception as error:
        path = Path(output) / case_id / (("replay" if replay else "check") + "-failure.json")
        if not path.exists():
            write_json(path, {"error": f"{type(error).__name__}: {error}",
                              "wall_seconds": time.monotonic() - started,
                              "attempted_costs": progress["pair"].costs() if "pair" in progress else None,
                              "interpretation": "Failed checker execution; no passing outcome. Null inner counters mean failure before target construction returned, not zero cost. Preserve logs and registration."})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("discover", "check", "replay"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", default="configs/evidence_study.json")
    parser.add_argument("--case")
    args = parser.parse_args()
    if args.stage == "discover":
        result = discover(args.config, args.output)
    else:
        if not args.case: parser.error("--case is required for check/replay")
        result = check(args.output, args.case, replay=args.stage == "replay")
    print({k: result[k] for k in ("phase", "case_id", "selected", "replay_exact", "wall_seconds") if k in result}, flush=True)


if __name__ == "__main__":
    main()
