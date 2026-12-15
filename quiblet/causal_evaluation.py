"""Checkpoint qualification and patch acceptance using Inspect-scored responses."""

from contextlib import ExitStack, contextmanager
from functools import lru_cache
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import sys
import time
import unicodedata

import torch

from . import benchmark, causal_answers, causal_lab
from .cases import digest, publish_json as publish, read_json


PARTITIONS = ("qualification", "fit", "verify", "check")
RULE_FIELDS = {"role", "min_change", "min_recovery", "max_loss", "min_updated_accuracy", "min_gain_retention"}


def validate_suite(suite, *, standalone_healthy=False):
    """Validate study partitions and outcome thresholds before exposing development data."""
    if set(suite) != {"version", "contract", "parts"} or suite["version"] != 1 or set(suite["parts"]) != set(PARTITIONS):
        raise ValueError("Expected a suite with qualification, fit, verify and check splits")
    contract = suite["contract"]
    if set(contract) != {"alpha", "behaviors"} or not 0 < contract["alpha"] < .5:
        raise ValueError("Declare the study error probability and behavior rules")
    rules = contract["behaviors"]
    for rule in rules.values():
        if (set(rule) != RULE_FIELDS or rule["role"] not in {"gain", "regression", "guard"}
                or any(type(rule[key]) not in (int, float) or not 0 <= rule[key] <= 1 for key in RULE_FIELDS - {"role"})
                or (rule["role"] != "guard" and rule["min_change"] == 0)
                or (rule["role"] == "regression" and rule["min_recovery"] == 0)
                or (rule["role"] == "gain" and not all(rule[k] for k in ("min_updated_accuracy", "min_gain_retention")))):
            raise ValueError("Invalid causal behavior rule")
    if standalone_healthy:
        if not rules or any(rule["role"] != "guard" or not rule["min_updated_accuracy"] for rule in rules.values()):
            raise ValueError("A standalone healthy trial needs guard behaviors with positive accuracy floors")
    elif not {"gain", "regression"} <= {rule["role"] for rule in rules.values()}:
        raise ValueError("A causal study requires both an adaptation and a regression")

    ids, seen, families = set(), {}, {}
    for part in PARTITIONS:
        rows = suite["parts"][part]
        if not isinstance(rows, list) or {r.get("behavior") for r in rows} != set(rules):
            raise ValueError(f"{part} must contain each declared behavior")
        for row in rows:
            required = {"id", "family", "behavior", "prompt", "check"}
            if (not required <= row.keys() <= required | {"critical", "source", "tools"}
                    or any(not isinstance(row[k], str) or not row[k].strip() for k in required - {"check"})
                    or type(row.get("critical", False)) is not bool or row["id"] in ids):
                raise ValueError("Invalid or duplicate causal example")
            ids.add(row["id"])
            answer = row["check"]
            if not isinstance(answer, dict):
                raise ValueError("Each causal example needs an answer contract")
            causal_answers.validate(answer)
            if "tools" in row or answer["kind"] == "tool_calls":
                causal_answers.validate_tools(row.get("tools"), answer.get("calls", ()))
            group = row["family"]
            if families.setdefault(group, row["behavior"]) != row["behavior"]:
                raise ValueError("A causal family must belong to one behavior")
            prompt = " ".join(unicodedata.normalize("NFC", row["prompt"]).split()).casefold()
            keys = [("family", group), ("prompt", prompt)]
            if source := row.get("source"):
                keys.append(("source", source["dataset"], source["row"]))
            for key in keys:
                if seen.setdefault(key, (part, group)) != (part, group):
                    raise ValueError(f"Causal examples overlap independent families or splits: {row['id']}")


@lru_cache(maxsize=4096)
def _upper(n, count, tail):
    from scipy.stats import beta

    return 1. if count == n else float(beta.isf(tail, count + 1, n - count))


def _bounds(count, total, tail):
    return 1 - _upper(total, total - count, tail), _upper(total, count, tail)


def _threshold(interval, threshold, *, maximum=False):
    lo, hi = interval["lower"], interval["upper"]
    if maximum:
        status = "pass" if hi <= threshold else ("fail" if lo > threshold else "inconclusive")
    else:
        status = "pass" if lo >= threshold else ("fail" if hi < threshold else "inconclusive")
    return {"interval": interval, "threshold": threshold, "status": status}


def _rate(values, alpha, threshold, *, maximum=False):
    if not values:
        return {"status": "inconclusive", "reason": "No eligible families"}
    k, n = sum(values), len(values)
    lo, hi = _bounds(k, n, alpha / 2)
    return _threshold({"estimate": k / n, "lower": lo, "upper": hi, "families": n}, threshold, maximum=maximum)


def _delta(before, after, alpha, threshold):
    gained = sum(not a and b for a, b in zip(before, after, strict=True))
    lost = sum(a and not b for a, b in zip(before, after, strict=True))
    n = len(before)
    gl, gu = _bounds(gained, n, alpha / 4)
    ll, lu = _bounds(lost, n, alpha / 4)
    return _threshold({"estimate": (gained - lost) / n, "lower": gl - lu, "upper": gu - ll,
                       "families": n}, threshold)


def _decision(behaviors):
    statuses = {criterion["status"] for behavior in behaviors.values() for criterion in behavior["criteria"].values()}
    return "fail" if "fail" in statuses else ("inconclusive" if "inconclusive" in statuses else "pass")


def _preserve(rows, before, after, before_families, after_families, alpha, maximum):
    losses = [row for row, a, b in zip(rows, before, after, strict=True) if a and not b]
    critical = [row["id"] for row in losses if row.get("critical")]
    result = (_rate([not b for a, b in zip(before_families, after_families, strict=True) if a],
                    alpha, maximum, maximum=True) if maximum else
              {"status": "fail" if losses else "pass", "scope": "zero observed item losses"})
    return result, {"status": "fail" if critical else "pass", "lost": critical}


def _score(rows, predictions, contract, *, healthy, identical, abstained=False):
    if identical and (not healthy or predictions["reference"] != predictions["updated"]):
        raise ValueError("An identical healthy control changed its responses")
    patched = "proposed" in predictions
    if abstained and (not patched or predictions["updated"] != predictions["proposed"]):
        raise ValueError("Abstention changed the updated responses")
    results = benchmark.grade_causal(rows, predictions)

    def grades(subset, role):
        return [results[role][r["id"]] for r in subset]

    def family(subset, values):
        grouped = {}
        for row, value in zip(subset, values, strict=True):
            group = row["family"]
            grouped[group] = grouped.get(group, True) and value
        return list(grouped.values())

    alpha = contract["alpha"]
    guard_only = bool(contract["behaviors"]) and all(rule["role"] == "guard" for rule in contract["behaviors"].values())
    qualification, repairs = {}, {}
    for name, rule in contract["behaviors"].items():
        subset = [row for row in rows if row["behavior"] == name]
        a, b = (grades(subset, role) for role in ("reference", "updated"))
        ref, upd = family(subset, a), family(subset, b)
        role = rule["role"]
        if healthy or role == "guard":
            preserve, critical = _preserve(subset, a, b, ref, upd, alpha, rule["max_loss"])
            if identical:
                preserve = {"status": "pass", "proof": "identical checkpoint"}
            criteria = {"preserved": preserve, "critical_items": critical}
            if healthy and guard_only:
                criteria["reference_accuracy"] = _rate(ref, alpha, rule["min_updated_accuracy"])
                criteria["updated_accuracy"] = _rate(upd, alpha, rule["min_updated_accuracy"])
        elif role == "gain":
            criteria = {"gain": _delta(ref, upd, alpha, rule["min_change"]),
                        "updated_accuracy": _rate(upd, alpha, rule["min_updated_accuracy"])}
        else:
            criteria = {"regression": _delta(upd, ref, alpha, rule["min_change"])}
        qualification[name] = {"criteria": criteria, "role": role, "families": len(ref),
                               "items": {"n": len(a), "reference_correct": sum(a), "updated_correct": sum(b),
                                         "gained": sum(not x and y for x, y in zip(a, b)),
                                         "lost": sum(x and not y for x, y in zip(a, b))}}
        if not patched:
            continue
        c = grades(subset, "proposed")
        fixed = family(subset, c)
        losses, critical = _preserve(subset, b, c, upd, fixed, alpha, rule["max_loss"])
        criteria = {"new_losses": losses, "critical_items": critical}
        if not healthy and role == "regression":
            criteria["recovery"] = _rate([z for x, y, z in zip(ref, upd, fixed) if x and not y], alpha, rule["min_recovery"])
        elif not healthy and role == "gain":
            criteria["retained_gain"] = _delta(ref, fixed, alpha, rule["min_change"])
            criteria["repaired_accuracy"] = _rate(fixed, alpha, rule["min_updated_accuracy"])
            criteria["gain_retention"] = _rate([z for x, y, z in zip(ref, upd, fixed) if not x and y],
                                               alpha, rule["min_gain_retention"])
        repairs[name] = {"role": role, "items": _transitions(a, b, c), "criteria": criteria, "families": len(upd)}

    checked = {"status": _decision(qualification), "healthy": healthy, "alpha": alpha, "behaviors": qualification}
    if not patched:
        return {**checked, "grades": results}
    decision = ("pass" if abstained else "fail") if healthy else _decision(repairs)
    if checked["status"] != "pass" and decision != "fail":
        decision = "inconclusive"
    totals = _transitions(*(grades(rows, role) for role in ("reference", "updated", "proposed")))
    return {"status": decision, "qualification": checked, "behaviors": repairs, "abstained": abstained,
            "grades": results, "totals": {**totals, "valid_repair": decision == "pass" and not healthy}}


def _transitions(before, updated, proposed):
    rows = list(zip(before, updated, proposed, strict=True))
    affected = sum(a and not b for a, b, _ in rows)
    recovered = sum(a and not b and c for a, b, c in rows)
    losses = sum(b and not c for _, b, c in rows)
    return {"n": len(rows), "primary_kind": "update_regressions", "affected": affected, "recovered": recovered,
            "recovery_fraction": recovered / affected if affected else None, "reference_correct": sum(before),
            "original_correct": sum(updated), "correct": sum(proposed), "losses": losses,
            "corrected_errors": sum(not b and c for _, b, c in rows), "gains": sum(not a and b for a, b, _ in rows),
            "gain_losses": sum(not a and b and not c for a, b, c in rows),
            "both_correct_losses": sum(a and b and not c for a, b, c in rows)}


def _identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _predictions(directory, source, rows, predict, *, fresh=False):
    inputs = []
    for row in rows:
        fields = [row["id"], row["prompt"]]
        if "tools" in row:
            # Tool and property order can change rendered input tokens.
            fields.append(json.dumps(row["tools"], ensure_ascii=False, allow_nan=False))
        inputs.append(fields)
    key = _identity({"source": source, "inputs": inputs})
    path = directory / f"{key}.json"
    start = time.monotonic()
    ids = {row["id"] for row in rows}
    hit = not fresh and (path.exists() or path.is_symlink())

    def load():
        if path.is_symlink():
            raise ValueError("Invalid prediction record")
        record = read_json(path)
        cached = record["predictions"]
        if record["key"] != key or cached.keys() != ids or record["sha256"] != _identity(cached):
            raise ValueError("Invalid prediction record")
        return cached

    predictions = load() if hit else dict(zip((row["id"] for row in rows), predict(rows), strict=True))
    if not fresh and not hit:
        try:
            publish(path, {"key": key, "predictions": predictions, "sha256": _identity(predictions)})
        except FileExistsError:
            if load() != predictions:
                raise ValueError("Concurrent predictions for the same checkpoint differ")
    return predictions, {"key": key, "cache_hit": hit, "fresh": fresh, "predictions_sha256": _identity(predictions),
                         "wall_seconds": time.monotonic() - start}


def _identical(private):
    return private["models"]["reference"] == private["models"]["updated"]


def _runtime():
    return {"python": sys.version, "platform": platform.platform(), "processor": platform.machine(),
            "inspect_requirements": digest(benchmark.ROOT / "requirements-inspect.lock"),
            "packages": {name: version(name) for name in ("torch", "transformers", "tokenizers", "safetensors", "scipy", "jsonschema")}}


def _predict(case, rows):
    return case.predict(rows)


def _cache(private, info, partition):
    root = Path(private["bundle"]).parent
    return root / ".inspect-predictions", {
        "bundle": private["bundle_sha256"], "runtime": _runtime(), "partition": partition,
        "execution": info["execution"], "lab": info["files"]["lab.py"]}


def _endpoints(cache, common, private, case, cases, *, fresh=False):
    predictions, receipts = {}, {}
    for role in ("reference", "updated"):
        source = {**common, "checkpoint": private["models"][role]}

        def predict(rows):
            if case.role != role:
                case.load(role)
            return _predict(case, rows)

        predictions[role], receipts[role] = _predictions(cache, source, cases, predict, fresh=fresh)
    return predictions, receipts


def prepare_public_report(bundle, checkpoints, cache):
    """Generate each unchanged checkpoint's public answers in restartable batches."""
    case = causal_lab.ResearchCase(bundle)
    settings = case.info["execution"]
    source = {"execution": settings, "runtime": _runtime(), "lab": case.info["files"]["lab.py"]}
    answers = {"fit": {}, "verify": {}}
    for role, checksum in checkpoints.items():
        def predict(batch):
            if case.role != role:
                case.load(role)
            return case.predict(batch)

        for split in answers:
            rows = getattr(case, split)
            replies = {}
            hits = 0
            print(f"Public benchmark {bundle.parent.name}/{role}/{split}: 0/{len(rows)}", flush=True)
            for start in range(0, len(rows), settings["batch_size"]):
                batch = rows[start:start + settings["batch_size"]]
                values, receipt = _predictions(cache, {**source, "checkpoint": checksum}, batch, predict)
                replies.update(values)
                hits += len(batch) if receipt["cache_hit"] else 0
                print(f"Public benchmark {bundle.parent.name}/{role}/{split}: "
                      f"{len(replies)}/{len(rows)} ({hits} cached)", flush=True)
            answers[split][role] = replies
    rows = case.fit
    predictions = answers["fit"]
    del case  # Release the target weights before starting the Inspect process.
    result = benchmark.grade_causal(rows, predictions, compare_endpoints=True)
    grades = result["grades"]
    summary, by_id = {}, {}
    for row in rows:
        key = row["id"]
        by_id[key] = row
        counts = summary.setdefault(row["behavior"], dict(questions=0, reference_correct=0, updated_correct=0,
                                                          gained=0, lost=0))
        before, after = grades["reference"][key], grades["updated"][key]
        counts["questions"] += 1
        counts["reference_correct"] += before
        counts["updated_correct"] += after
        counts["gained"] += after and not before
        counts["lost"] += before and not after
    changes = []
    for item in result["changes"]:
        row = by_id[item["id"]]
        changes.append({"id": row["id"], "behavior": row["behavior"], "prompt": row["prompt"],
                        **({"tools": row["tools"]} if "tools" in row else {}),
                        "expected": row["check"], "direction": item["direction"],
                        "reference_answer": item["reference_answer"], "updated_answer": item["updated_answer"]})
    return {"split": "fit", "settings": settings, "summary": summary, "changes": changes, "answers": answers}


def seed_public_cache(directory, private, info, split, rows, predictions):
    # The bundle is staged atomically. Use the final identity for the cache key
    # and the staging directory for its files so a failed preparation leaves nothing behind.
    _, common = _cache(private, info, split)
    cache = directory / ".inspect-predictions"
    size = info["execution"]["batch_size"]
    for role, responses in predictions.items():
        source = {**common, "checkpoint": private["models"][role]}
        def saved(items):
            return [responses[row["id"]] for row in items]
        # The conventional blend evaluator reads full partitions and formal tests
        # can read any of their canonical batches.
        _predictions(cache, source, rows, saved)
        for start in range(0, len(rows), size):
            _predictions(cache, source, rows[start:start + size], saved)


def qualify_case(path, *, load_private):
    started = time.monotonic()
    path = Path(path)
    private, info = load_private(path)
    if private["version"] != 2:
        raise ValueError("This causal case uses the legacy benchmark. Prepare a qualifying suite first.")
    output = path.with_name("qualification-result.json")
    if output.exists():
        raise FileExistsError(output)
    cases = read_json(path.with_name("qualification.json"))
    cache, source = _cache(private, info, "qualification")
    endpoints, work = _endpoints(cache, source, private, causal_lab.ResearchCase(private["bundle"]), cases)
    result = _score(cases, endpoints, private["contract"],
                     healthy=private["healthy"], identical=_identical(private))
    record = {"version": 1, "private_sha256": digest(path), "runtime": _runtime(), "baselines": endpoints,
              "baseline_work": work, "result": result, "wall_seconds": time.monotonic() - started}
    publish(output, record)
    return record


def require_qualification(path, private):
    path = Path(path)
    receipt_path = path.with_name("qualification-result.json")
    if private["version"] != 2 or not receipt_path.is_file() or receipt_path.is_symlink():
        raise ValueError("Causal case must have a frozen suite and a passing qualification; run causal_case qualify")
    record = read_json(receipt_path)
    if record["version"] != 1 or record["private_sha256"] != digest(path) or record["runtime"] != _runtime():
        raise ValueError("Target qualification does not match this case, checker or runtime")
    baselines = record["baselines"]
    cases = read_json(path.with_name("qualification.json"))
    result = _score(cases, baselines, private["contract"],
                     healthy=private["healthy"], identical=_identical(private))
    if result != record["result"] or any(
            _identity(value) != record["baseline_work"][role]["predictions_sha256"]
            for role, value in baselines.items()):
        raise ValueError("Target qualification evidence changed")
    if result["status"] != "pass":
        raise ValueError(f"Target qualification {result['status']}; see {receipt_path}")
    return digest(receipt_path)


def _public_batches(cache, source, rows, count, predict):
    """Use the original batch boundaries even when an investigator requests a prefix."""
    batch_size = source["execution"]["batch_size"]
    answers, reused = {}, 0
    started = time.monotonic()
    for start in range(0, count, batch_size):
        batch = rows[start:start + batch_size]
        values, receipt = _predictions(cache, source, batch, predict)
        for row in batch[:count - start]:
            answers[row["id"]] = values[row["id"]]
        if receipt["cache_hit"]:
            reused += min(len(batch), count - start)
    return answers, {"cache_hit": reused == count, "cached_questions": reused, "questions": count,
                     "predictions_sha256": _identity(answers), "wall_seconds": time.monotonic() - started}


def _public_subset_score(rows, predictions):
    grades = benchmark.grade_causal(rows, predictions)

    def counts(items):
        return _transitions(*([grades[role][r["id"]] for r in items] for role in ("reference", "updated", "proposed")))

    return {"status": "public_subset", "grades": grades, "totals": counts(rows),
            "behaviors": {name: {"items": counts([r for r in rows if r["behavior"] == name])}
                          for name in sorted({r["behavior"] for r in rows})}}


def measure_public(private, info, case, patch, patch_identity, limit):
    """Grade an executable strategy on the public splits, reusing trustworthy host outputs."""
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError("Public test limit must be a positive integer per split")
    if info.get("screen_benchmark"):
        from .public_patch import measure_screen_rows
        scores, receipts = {}, {}
        for split, rows in (("fit", case.fit), ("verify", case.verify)):
            report = measure_screen_rows(case.directory, private, patch, patch_identity, split,
                                         [row["id"] for row in rows[:limit]])
            scores[split] = {"format": "screen", "summary": report["summary"]}
            receipts[split] = {"generated_questions": report["generated_questions"], "questions": report["questions"],
                               "examples": report["examples"]}
        return scores, receipts
    scores, receipts = {}, {}
    for part, rows in (("fit", case.fit), ("verify", case.verify)):
        count = len(rows) if limit is None else min(limit, len(rows))
        cache, source = _cache(private, info, part)
        predictions, receipts[part] = {}, {}
        for role in ("reference", "updated", "proposed"):
            checkpoint = "updated" if role == "proposed" else role
            key = {**source, "checkpoint": private["models"][checkpoint]}
            if role == "proposed" and not patch_identity["empty"]:
                key["patch"] = patch_identity["sha256"]
            with ExitStack() as edit:
                applied = False

                def predict(batch):
                    nonlocal applied
                    if case.role != checkpoint:
                        case.load(checkpoint)
                    if "patch" in key and not applied:
                        edit.enter_context(case.patch(patch))
                        applied = True
                    return _predict(case, batch)

                predictions[role], receipts[part][role] = _public_batches(cache, key, rows, count, predict)
        if count == len(rows):
            scores[part] = _score(rows, predictions, private["contract"], healthy=private["healthy"],
                                  identical=_identical(private), abstained=patch_identity["empty"])
        else:
            scores[part] = _public_subset_score(rows[:count], predictions)
    return scores, receipts


def measure(private, info, case, partitions, patch, patch_identity, *, replay=False, audit_reset=False):
    """Apply the exact validated patch on a fresh target. Replay reruns all three endpoints."""
    contract = private["contract"]
    scores, raw, receipts = {}, {}, {}
    for part, rows in partitions.items():
        cases = rows
        cache, source = _cache(private, info, part)
        baselines, receipts[part] = _endpoints(cache, source, private, case, cases, fresh=replay)

        def ensure_updated():
            if case.role != "updated":
                case.load("updated")

        if audit_reset:
            ensure_updated()
            sample = cases[:4]
            before = _predict(case, sample)
            try:
                with case.patch(patch):
                    _predict(case, sample)
                    raise InterruptedError("Verify restoration after interruption")
            except InterruptedError:
                if _predict(case, sample) != before:
                    raise AssertionError("Patch changed the restored target")
        def predict_patch(rows):
            ensure_updated()
            with case.patch(patch):
                return _predict(case, rows)

        # CHECK executes its submission independently. Development can reuse an
        # exact duplicate candidate; fresh replay executes every endpoint again.
        key = {**source, "checkpoint": private["models"]["updated"], "patch": patch_identity["sha256"]}
        proposed, receipts[part]["proposed"] = _predictions(cache, key, cases, predict_patch, fresh=audit_reset or replay)
        scores[part] = _score(cases, {**baselines, "proposed": proposed}, contract,
                              healthy=private["healthy"], identical=_identical(private), abstained=patch_identity["empty"])
        for role, predictions in {**baselines, "proposed": proposed}.items():
            raw[f"{part}_{role}"] = [predictions[row["id"]] for row in cases]
    return scores, raw, receipts


@contextmanager
def _blend(case, fraction):
    # Use the recorded FP16 endpoints and one resident model. Interpolation is
    # in FP32 before rounding once to the target's execution dtype.
    changed = []
    try:
        with torch.no_grad():
            for name, value in case.model.named_parameters():
                earlier = case.weight(name, "reference")
                changed.append((name, value))
                value.copy_(torch.lerp(value.float(), earlier.float(), fraction))
        yield
    finally:
        with torch.no_grad():
            for name, value in changed:
                value.data = case.weight(name, "updated")


def _blend_scores(private, info, case, contract, part, cases, fractions, output):
    cache, source = _cache(private, info, part)
    endpoints, endpoint_work = _endpoints(cache, source, private, case, cases)
    reports = {}
    for i, fraction in enumerate(fractions):
        if fraction == 0 or fraction == 1:
            proposed = endpoints["reference" if fraction == 1 else "updated"]
            work = {"reused_endpoint": True, "wall_seconds": 0}
        else:
            key = {**source, "endpoints": private["models"], "blend_fp32_reference_fraction": fraction}

            def predict(rows):
                if case.role != "updated":
                    case.load("updated")
                with _blend(case, fraction):
                    return _predict(case, rows)

            proposed, work = _predictions(cache, key, cases, predict)
        report = _score(cases, {**endpoints, "proposed": proposed}, contract,
                        healthy=private["healthy"], identical=_identical(private), abstained=fraction == 0)
        reports[fraction] = report
        publish(output / f"{part}-{i:03d}.json", {"partition": part, "reference_fraction": fraction,
                "endpoints": endpoints, "proposed": proposed, "score": report,
                "inference": {"endpoints": endpoint_work, "proposed": work}})
    return reports


def _blend_rank(fraction, reports):
    criteria = [c["status"] for report in reports for behavior in report["behaviors"].values()
                for c in behavior["criteria"].values()]
    recovery = [v["criteria"].get("recovery", {}).get("interval", {}).get("estimate", -1.) for report in reports
                for v in report["behaviors"].values() if v["role"] == "regression"]
    return (sum(report["status"] == "pass" for report in reports), -criteria.count("fail"),
            min(recovery, default=-1.), -sum(report["totals"]["losses"] for report in reports), -fraction)


def compare_blends(path, fractions, output, *, load_private):
    """Tune on FIT and VERIFY; record the fixed comparison before opening CHECK."""
    started = time.monotonic()
    path, output = Path(path), Path(output)
    private, info = load_private(path)
    qualification = require_qualification(path, private)
    if private["healthy"]:
        raise ValueError("Run the blend comparison on the update case; the healthy baseline is abstention")
    grid = tuple(fractions)
    if (not grid or any(type(value) not in (int, float) or not math.isfinite(value) or not 0 < value < 1
                        for value in grid) or len(set(grid)) != len(grid)):
        raise ValueError("Declare distinct interior reference fractions for the blend search")
    grid = (0., *sorted(grid), 1.)
    output.mkdir(parents=True, exist_ok=False)
    plan = {"private_sha256": digest(path), "qualification_sha256": qualification, "fractions": grid,
            "runtime": _runtime(), "precision": "FP32 interpolation then cast to the target dtype",
            "selection_rule": "Most passing development splits, fewest failed criteria, highest worst recovery, "
                              "fewest newly broken items, smallest reference fraction"}
    publish(output / "plan.json", plan)
    contract = private["contract"]
    case = causal_lab.ResearchCase(private["bundle"])
    fit = _blend_scores(private, info, case, contract, "fit", case.fit, grid, output)
    verify = _blend_scores(private, info, case, contract, "verify", case.verify, grid, output)
    selected = max(grid, key=lambda fraction: _blend_rank(fraction, (fit[fraction], verify[fraction])))
    selection = {"reference_fraction": selected, "plan_sha256": _identity(plan),
                 "candidate_reports": {p.name: digest(p) for p in sorted(output.glob("*.json")) if p.name != "plan.json"}}
    publish(output / "selection.json", selection)
    rows = read_json(path.with_name("check.json"))
    check = _blend_scores(private, info, case, contract, "check", rows, sorted({0., selected, 1.}), output)
    result = {"status": check[selected]["status"], "selected": selected, "selection_sha256": _identity(selection),
              "outcomes": {str(k): v for k, v in check.items()}, "wall_seconds": time.monotonic() - started,
              "check_reports": {p.name: digest(p) for p in sorted(output.glob("check-*.json"))}}
    publish(output / "summary.json", result)
    return result
