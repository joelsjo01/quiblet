"""Private learning outcomes. Grade regenerated weights, never public test receipts."""

import fcntl
import re
import shutil
import tempfile
import time
from collections import defaultdict
from pathlib import Path

from ..cases import digest, publish_json, read_json
from ..supervision import ControlledInterrupt, ExecutionControl, fingerprint
from .cases import _endpoint, load_panel, require_screen_qualification
from .failures import execution_failed, require_healthy_workers


def _counts(triples):
    before, after, fixed = zip(*triples, strict=True) if triples else ((), (), ())
    lost = [c for a, b, c in triples if a and not b]
    gained = [c for a, b, c in triples if not a and b]
    stable = [c for a, b, c in triples if a and b]
    return {
        "n": len(triples),
        "reference": sum(before),
        "updated": sum(after),
        "proposed": sum(fixed),
        "lost": len(lost),
        "recovered": sum(lost),
        "gains": len(gained),
        "retained": sum(gained),
        "stable": len(stable),
        "damaged": stable.count(False),
        "newly_wrong": stable.count(False) + gained.count(False),
        "R": sum(lost) / len(lost) if lost else None,
        "G": sum(gained) / len(gained) if gained else None,
        "D": stable.count(False) / len(stable) if stable else None,
    }


def _families(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["family"]].append((row["reference"], row["updated"], row["proposed"]))
    # Consistent with causal qualification: a family passes only if all its variants pass.
    return {
        family: tuple(all(values) for values in zip(*group, strict=True)) for family, group in groups.items()
    }


def _objective(families, roles, totals):
    """Pool related variants once per declared role. Stable damage spans all binary tasks."""
    regression = _counts([triple for key, triple in families.items() if roles[key] == "regression"])
    gain = _counts([triple for key, triple in families.items() if roles[key] == "gain"])
    recovery, retention, damage = regression["R"], gain["G"], totals["D"]
    utility = None if None in (recovery, retention, damage) else recovery * retention * (1 - damage)
    return {
        "formula": "R_regression * G_gain * (1 - D_all)",
        "utility": utility,
        "lost": regression["lost"],
        "recovered": regression["recovered"],
        "R": regression["R"],
        "gains": gain["gains"],
        "retained": gain["retained"],
        "G": gain["G"],
        "stable": totals["stable"],
        "damaged": totals["damaged"],
        "D": totals["D"],
    }


def _bounded(value):
    return type(value) in (float, int) and 0 <= value <= 1


def endpoint_checks(checks):
    """Checks determined by the two baselines, including every required denominator."""
    baseline = {"gain", "regression", "updated_accuracy", "baseline_guard", "baseline_critical", "evidence"}
    return {k: v for k, v in checks.items() if k.split("/")[-1] in baseline}


def score_outcomes(rows, contract, *, max_stable_damage):
    """Apply the registered family-level contract to paired, independently graded rows.

    The minimum recovery threshold decides success. A below-threshold recovery
    can still train if every preservation constraint passes. Ambiguous panels
    and inconclusive guards cannot contribute a policy gradient.
    """
    from ..causal_evaluation import RULE_FIELDS, _delta, _preserve, _rate

    alpha, rules = contract["alpha"], contract["behaviors"]
    if (
        not _bounded(max_stable_damage)
        or not _bounded(alpha)
        or not 0 < alpha < 0.5
        or not {"gain", "regression"} <= {r["role"] for r in rules.values()}
    ):
        raise ValueError("Declare error probability, gain, regression and damage limits")
    groups, ids, family_roles = defaultdict(list), set(), {}
    for row in rows:
        if (
            row["id"] in ids
            or row["behavior"] not in rules
            or type(row.get("critical", False)) is not bool
            or any(not isinstance(row[k], str) or not row[k].strip() for k in ("id", "family", "behavior"))
        ):
            raise ValueError("Invalid or duplicate independent outcome")
        ids.add(row["id"])
        role = rules[row["behavior"]]["role"]
        if family_roles.setdefault(row["family"], role) != role:
            raise ValueError("A question family cannot supply multiple behavior roles")
        groups[row["behavior"]].append(row)

    checks, details, binary = {}, {}, []
    for name, rule in rules.items():
        subset = groups[name]
        role = rule["role"]
        if not subset:
            checks[f"{name}/evidence"] = "inconclusive"
            continue
        if "metric" in rule:
            if (
                role != "guard"
                or set(rule) != {"role", "metric", "max_drop"}
                or not _bounded(rule["max_drop"])
                or any(
                    row.get("metric") != rule["metric"]
                    or row.get("critical")
                    or not all(_bounded(row[k]) for k in ("reference", "updated", "proposed"))
                    for row in subset
                )
            ):
                raise ValueError("Invalid continuous guard")
            by_family = defaultdict(list)
            for row in subset:
                by_family[row["family"]].append(row)
            means = {
                k: sum(sum(r[k] for r in rs) / len(rs) for rs in by_family.values()) / len(by_family)
                for k in ("reference", "updated", "proposed")
            }
            details[name] = {"metric": rule["metric"], "families": len(by_family), **means}
            for key, before, after in (
                ("baseline_guard", "reference", "updated"),
                ("guard", "updated", "proposed"),
            ):
                checks[f"{name}/{key}"] = (
                    "pass" if means[before] - means[after] <= rule["max_drop"] else "fail"
                )
            continue
        if (
            role not in ("gain", "regression", "guard")
            or set(rule) != RULE_FIELDS
            or not all(_bounded(rule[k]) for k in RULE_FIELDS - {"role"})
            or (role != "guard" and rule["min_change"] == 0)
            or (role == "gain" and not (rule["min_gain_retention"] and rule["min_updated_accuracy"]))
            or (role == "regression" and not rule["min_recovery"])
            or any(
                "metric" in r or any(type(r[k]) is not bool for k in ("reference", "updated", "proposed"))
                for r in subset
            )
        ):
            raise ValueError("Invalid binary grade or behavior rule")
        binary.extend(subset)
        triples = _families(subset).values()
        a, b, c = map(list, zip(*triples, strict=True))
        items = [(r["reference"], r["updated"], r["proposed"]) for r in subset]
        ref, upd, proposed = zip(*items, strict=True)
        loss, critical = _preserve(subset, upd, proposed, b, c, alpha, rule["max_loss"])
        criteria = {"new_losses": loss, "critical_items": critical}
        if rule["min_updated_accuracy"]:
            criteria["updated_accuracy"] = _rate(b, alpha, rule["min_updated_accuracy"])
            criteria["repaired_accuracy"] = _rate(c, alpha, rule["min_updated_accuracy"])
        if role == "gain":
            criteria.update(
                gain=_delta(a, b, alpha, rule["min_change"]),
                retained_gain=_delta(a, c, alpha, rule["min_change"]),
                gain_retention=_rate(
                    [z for x, y, z in triples if not x and y], alpha, rule["min_gain_retention"]
                ),
            )
        elif role == "regression":
            criteria.update(
                regression=_delta(b, a, alpha, rule["min_change"]),
                recovery=_rate([z for x, y, z in triples if x and not y], alpha, rule["min_recovery"]),
            )
        elif role == "guard":
            criteria["baseline_guard"], criteria["baseline_critical"] = _preserve(
                subset, ref, upd, a, b, alpha, rule["max_loss"]
            )
        details[name] = {"families": _counts(triples), "items": _counts(items), "criteria": criteria}
        for key, criterion in criteria.items():
            checks[f"{name}/{key}"] = criterion["status"]

    # Keep pooled diagnostics separate. Recovering a guard loss must never
    # earn more reward than fixing the regression the study set out to repair.
    families = _families(binary)
    totals = _counts(families.values())
    items = _counts([(r["reference"], r["updated"], r["proposed"]) for r in binary])
    objective = _objective(families, family_roles, totals)
    if objective["utility"] is None:
        checks["evidence"] = "inconclusive"
    else:
        checks["stable_damage"] = (
            "pass"
            if (totals["D"] <= max_stable_damage and (max_stable_damage or not items["damaged"]))
            else "fail"
        )
    # Insufficient *endpoint* evidence is a case issue, never a negative reward for the actor.
    qualified = all(value == "pass" for value in endpoint_checks(checks).values())
    safety = [v for k, v in checks.items() if not k.endswith("/recovery")]
    success = all(value == "pass" for value in checks.values())
    if not qualified or ("inconclusive" in safety and "fail" not in safety):
        status, reward = "inconclusive", None
    else:
        status = "graded"
        # A partial recovery with perfect retention must never outrank a
        # verified success. Keep the scalar independent of the other draw.
        reward = 0.0 if "fail" in safety else (int(success) + objective["utility"]) / 2
    return {
        "status": status,
        "reward": reward,
        "success": success,
        "checks": checks,
        "objective": objective,
        "families": totals,
        "items": items,
        "behaviors": details,
    }


def _causal(private, info, panel, patch, identity):
    from .. import causal_evaluation, causal_lab

    examples = panel["rows"]
    split = "learning-" + fingerprint(panel)
    scores, answers, costs = causal_evaluation.measure(
        private, info, causal_lab.ResearchCase(private["bundle"]), {split: examples}, patch, identity
    )
    grades = scores[split]["grades"]
    rows = [
        {
            "id": r["id"],
            "family": r["family"],
            "behavior": r["behavior"],
            "critical": r.get("critical", False),
            **{k: grades[k][r["id"]] for k in grades},
        }
        for r in examples
    ]
    return rows, {"answers": answers, "inference": costs[split], "original_score": scores[split]}


def _catalog(panel, patch, *, public=None):
    from ..screen_selection import measure_selection

    directory = Path(public["screen"]["directory"] if public else panel["screen"])
    rows = [r for r in read_json(directory / "rendered-inputs.json") if r["split"] == "development"]
    cache = directory / ".learning-measurements"
    if public:
        cache = Path(public["bundle"]).parent / ".screen-measurements"
        ids = public["screen"]["public_ids"]
        if {r["id"] for r in rows} != set(ids["fit"] + ids["verify"]):
            raise ValueError("Unexpected public screen questions")
    candidate = measure_selection(directory, patch, [r["id"] for r in rows], cache)
    results, evidence = [], {}
    for row in rows:
        key = row["id"]
        records = {}
        for role, name in (("reference", "original"), ("updated", "updated")):
            records[role], checksum = _endpoint(directory, name, row)
            if public and checksum != public["screen"]["endpoint_files_sha256"][name][key]:
                raise ValueError("Public endpoint changed")
        records["proposed"] = candidate[key]
        result = {
            "id": key,
            "behavior": row["task"],
            "family": row["family"],
            "critical": key in panel["contract"].get("critical_ids", []),
        }
        for role, record in records.items():
            grade = record["grade"]
            if grade["id"] != key or grade["task"] != row["task"]:
                raise ValueError("Grade does not match the panel")
            if ("correct" in grade) == ("score" in grade):
                raise ValueError("Ambiguous grade")
            if "correct" in grade:
                result[role] = grade["correct"]
            else:
                result[role] = grade["score"]
                if result.setdefault("metric", grade["metric"]) != grade["metric"]:
                    raise ValueError("Grade metric changed")
        results.append(result)
        evidence[key] = records
    return results, {
        "answers": evidence,
        "generated_questions": sum(r["generated_questions"] for r in candidate.values()),
    }


def _unchanged(bundle, patch):
    """Nonempty identity submissions also count as unchanged weights."""
    import torch
    from safetensors import safe_open

    updated = Path(bundle) / "updated"
    shards = read_json(updated / "model.safetensors.index.json")["weight_map"]
    with safe_open(patch, framework="pt") as proposed:
        for name in proposed.keys():
            with safe_open(updated / shards[name], framework="pt") as original:
                if not torch.equal(proposed.get_tensor(name), original.get_tensor(name).half()):
                    return False
    return True


def _require_endpoint(evidence, role):
    """Prevent worker or batch differences from masquerading as a repair."""
    if "generated_questions" in evidence:
        for record in evidence["answers"].values():
            if any(record[role][k] != record["proposed"][k] for k in ("tokens", "answer", "grade")) or record[
                role
            ].get("finish") != record["proposed"].get("finish"):
                raise ValueError(f"{role} token or grade calibration failed")
    else:
        # The causal runner returns decoded strings per question. Its prediction
        # hash covers every answer keyed by ID before independent grading.
        work = evidence["inference"]
        grades = evidence["original_score"]["grades"]
        if (
            work[role]["predictions_sha256"] != work["proposed"]["predictions_sha256"]
            or grades[role] != grades["proposed"]
        ):
            raise ValueError(f"{role} prediction or grade calibration failed")


def _write_blend(pair, fraction, path):
    import torch
    from safetensors.torch import save_file

    specs = pair.info["parameters"]
    if fraction == 0:
        # Empty patches reuse the recorded baseline without running the candidate worker.
        name = min(specs, key=lambda n: specs[n]["bytes"])
        tensors = {name: pair.weight(name)}
    elif fraction == 1:
        tensors = {name: pair.weight(name, "reference") for name in specs}
    else:
        tensors = {
            name: torch.lerp(
                pair.weight(name).float(), pair.weight(name, "reference").float(), fraction
            ).half()
            for name in specs
        }
    save_file(tensors, path)


def _calibrate_catalog(case, private, panel):
    """Verify both endpoints through the candidate runner before crediting an edit.

    The historical screen batched both partitions together. A learning worker
    batches only development questions. Neither batching drift nor a different
    model-loading path should earn a positive reward. Check after submission,
    inside the supervised private worker, never in the agent's public loop.
    """
    from .. import causal_lab, screen_selection

    cache = Path(panel["screen"]) / ".learning-measurements"
    cache.mkdir(exist_ok=True)
    key = fingerprint(
        [
            private["bundle_sha256"],
            private["screen"],
            panel["screen_identity"],
            digest(__file__),
            digest(screen_selection.__file__),
        ]
    )
    receipt = cache / f"calibration-{key}.json"
    expected = {"key": key, "endpoints": ["updated", "reference"], "screens": ["public", "independent"]}
    with receipt.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if receipt.exists():
            if receipt.is_symlink() or read_json(receipt) != expected:
                raise ValueError("Invalid catalog calibration receipt")
            return {"key": key, "cache_hit": True, "generated_questions": 0}
        pair = causal_lab.ResearchCase(private["bundle"])
        generated = 0
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            for fraction, role in enumerate(expected["endpoints"]):
                patch = Path(tmp) / f"{role}.safetensors"
                _write_blend(pair, fraction, patch)
                for source in (private, None):
                    _, evidence = _catalog(panel, patch, public=source)
                    _require_endpoint(evidence, role)
                    generated += evidence["generated_questions"]
        if load_panel(case) != panel:
            raise ValueError("Independent panel changed during calibration")
        publish_json(receipt, expected)
        return {"key": key, "cache_hit": False, "generated_questions": generated}


def _measure(case, panel, patch, output):
    from .. import causal_case
    from ..research_case import validate_patch

    path = Path(case["directory"]) / "private.json"
    private, info = causal_case.load_private(path)
    identity = validate_patch(private["bundle"], patch)
    unchanged = _unchanged(private["bundle"], patch)
    if "screen" in private:
        calibration = None if unchanged else _calibrate_catalog(case, private, panel)
        rows, evidence = _catalog(panel, patch)
        if calibration:
            evidence["calibration"] = calibration
    else:
        rows, evidence = _causal(private, info, panel, patch, identity)
    if digest(patch) != identity["sha256"] or panel != load_panel(case):
        raise ValueError("Patch or independent panel changed during measurement")
    publish_json(output, {"rows": rows, **evidence})
    if unchanged:
        _require_endpoint(evidence, "updated")
    score = score_outcomes(rows, panel["contract"], max_stable_damage=panel["max_stable_damage"])
    if case["split"] != "train":
        score["reward"] = None
    return {"unchanged": unchanged, **score}


def _rerun(selected, bundle, output, control):
    """Recreate the program from the audited source files, without previous weight artifacts."""
    from .. import research_investigator as flow
    from ..checkpoint_screen import tensor_digest
    from ..research_case import validate_patch
    from ..research_evaluation import _copy_patch

    snapshot = Path(selected["snapshot"])
    scripts = output / "program"
    scripts.mkdir()
    for name, checksum in selected["files"].items():
        if not name.endswith(".py"):
            continue
        source = flow.relative_file(snapshot, name)
        dest = scripts / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
        if digest(dest) != checksum:
            raise ValueError("Selected source changed during freeze")
    if not selected["strategy"].endswith(".py"):
        return "missing_python_strategy", None
    original = _copy_patch(bundle, selected["patch"], output / "patch.safetensors", selected["patch_sha256"])
    publish_json(
        output / "freeze.json",
        {
            "test": selected["test"],
            "strategy": selected["strategy"],
            "files": flow.tree_identity(scripts),
            **original,
        },
    )
    replay = flow.run_strategy(
        scripts,
        selected["strategy"],
        bundle,
        output / "replay",
        interpreter=flow.ROOT / ".venv/bin/python",
        control=control,
    )
    publish_json(output / "replay.json", replay)
    if event := replay["execution"].get("supervision"):
        raise ControlledInterrupt(event)
    if execution_failed(replay["execution"]):
        raise RuntimeError("Strategy worker did not complete")
    if not replay["patch"]:
        return "replay_execution_failed", None
    patch = Path(replay["patch"])
    from safetensors import SafetensorError

    try:
        validation = validate_patch(bundle, patch)
    except (ValueError, SafetensorError):
        return "invalid_replay_patch", None
    names = original["validation"]["names"]
    if validation["names"] != names or any(
        tensor_digest(patch, name) != tensor_digest(Path(original["patch"]), name) for name in names
    ):
        return "replay_weights_differ", None
    if digest(original["patch"]) != selected["patch_sha256"] or digest(patch) != replay["patch_sha256"]:
        raise ValueError("Frozen weights changed")
    # Identical tensors may have a different serialization order. The selected
    # bytes have a stable cache key shared by both arms of a comparison.
    return None, original


def _check_weights(case, patch, output, control):
    import sys

    from ..research_investigator import controlled_process

    registration = output / "measurement.json"
    publish_json(registration, {"case": case, "patch": str(patch), "patch_sha256": digest(patch)})
    checksum = digest(registration)
    report = output / "score.json"
    work = controlled_process(
        [sys.executable, "-m", "quiblet.learning.assessment", "--measure", str(registration), checksum],
        report,
        control=control,
    )
    if work.get("supervision"):
        raise ControlledInterrupt(work["supervision"])
    if work["status"] != "ok":
        raise RuntimeError(f"Independent worker failed. See {work['log']}")
    score = read_json(report)
    if (
        digest(registration) != checksum
        or score["measurement_sha256"] != checksum
        or score["evidence_sha256"] != digest(output / "evidence.json")
    ):
        raise ValueError("Independent measurement or evidence changed")
    return score


def _worker(registration, checksum):
    if digest(registration) != checksum:
        raise ValueError("Measurement inputs changed")
    record = read_json(registration)
    case, patch = record["case"], Path(record["patch"])
    if digest(patch) != record["patch_sha256"]:
        raise ValueError("Selected patch changed")
    path = registration.with_name("evidence.json")
    score = _measure(case, load_panel(case), patch, path)
    if digest(patch) != record["patch_sha256"] or digest(registration) != checksum:
        raise ValueError("Frozen measurement changed")
    publish_json(
        registration.with_name("score.json"),
        {**score, "measurement_sha256": checksum, "evidence_sha256": digest(path)},
    )


def _attribution(record):
    """Teacher or operator involvement anywhere in the history precludes a policy gradient."""
    meta = record.get("learning", {})
    actor = meta.get("actor", "untracked")
    start = meta.get("start_turn", 0)
    calls = record["generations"]
    assisted = (
        actor == "teacher"
        or meta.get("assisted", False)
        or meta.get("automatic_tests", False)
        or any("automatic_test" in row for row in record.get("turns", ()))
        or any("teacher" in g for g in calls)
        or any(event["reason"] == "host_interrupt" for event in record["interruptions"])
    )
    policy = meta.get("policy") or {}
    student = (
        actor == "student"
        and not assisted
        and type(start) is int
        and 0 <= start < len(calls)
        and all(isinstance(g.get("learning"), dict) for g in calls)
        and all(g["learning"] == {"policy": policy, "capture": meta["capture"]} for g in calls[start:])
        and all(re.fullmatch("[0-9a-f]{64}", s or "") for s in (policy.get("sha256"), meta.get("state")))
        and type(meta.get("arm_seed")) is int
    )
    return dict(
        actor=actor,
        assisted=bool(assisted),
        student_only=student,
        start_turn=start,
        captured=(
            meta.get("capture") is True
            and not record["interruptions"]
            and all(
                g.get("features_sha256") and g.get("status") in ("response_ready", "generated")
                for g in calls[start:]
            )
        ),
        arm_seed=meta.get("arm_seed"),
        state=meta.get("state"),
        policy_sha256=policy.get("sha256"),
        max_turns=meta.get("max_turns"),
        wall_seconds=meta.get("wall_seconds"),
    )


def _audit_session(session, case, result, control, *, screen):
    """Check the complete generation and worker history before executing a submission."""
    from .. import team_audit

    if event := control.poll():
        raise ControlledInterrupt(event)
    checksum = digest(session)
    record = team_audit.verify_session(session.parent, control=control)
    if (
        record["private_sha256"] != case["private_sha256"]
        or Path(record["case_directory"]).resolve() != Path(case["directory"]).resolve()
        or digest(session) != checksum
    ):
        raise ValueError("Session differs from the declared training case")
    assisted = result["assisted"]
    result.update(_attribution(record))
    meta = record.get("learning")
    if screen and (
        not meta
        or record.get("study_kind")
        or record.get("screen_qualification_sha256") != result["qualification_sha256"]
    ):
        raise ValueError("Session lacks matching public screen qualification")
    if meta and (meta["case_sha256"] != result["case_sha256"] or meta["split"] != result["split"]):
        raise ValueError("Learning case or split differs")
    result.update(
        session_sha256=checksum,
        termination=record.get("termination"),
        assisted=bool(assisted or result["assisted"]),
        seed=record["seed"],
        config_sha256=record["config_sha256"],
        sources_sha256=fingerprint(record["sources"]),
        model_sha256=record["model_manifest_sha256"],
        first_prompt_sha256=record["turns"][0]["prompt_tokens_sha256"] if record["turns"] else None,
        turns=len(record["turns"]),
        tests=len(record["tests"]),
        investigation_seconds=record["wall_seconds"],
        paid_usd=record["paid_usd"],
        paid_eur=record.get("paid_eur", 0.0),
        output_tokens=sum(g.get("recorded_generation_tokens", 0) for g in record["generations"]),
    )
    if case["split"] == "development" and result["assisted"]:
        raise ValueError("Assisted trajectories are restricted to training")
    require_healthy_workers(record)
    return record


def _replay_selection(record, bundle, output, control, result):
    from .. import research_investigator as flow

    if record["selection"] is None:
        policy_stops = {"model_stop", "session_deadline", "turn_limit", "token_limit", "repeated_stagnation"}
        if all(g.get("finish_reason") == "length" for g in record["generations"][-2:]):
            policy_stops.add("repeated_device_memory_boundary")
        if record["phase"] != "stopped" or result["termination"] not in policy_stops:
            raise RuntimeError("Incomplete or interrupted investigator session")
        result.update(status="failed", reason=result["termination"], reward=0.0)
        return
    if record["phase"] != "finished" or record["termination"] != "model_finish":
        raise ValueError("No matching FINISH")
    selected = flow.select_test(record["tests"], record["selection"]["test"])
    if selected != record["selection"]:
        raise ValueError("Session selection differs from the tested code")
    result.update(submitted=True, test=selected["test"], patch_sha256=selected["patch_sha256"])
    error, frozen = _rerun(selected, bundle, output, control)
    if error:
        result.update(status="failed", reason=error, reward=0.0)
        return
    result.update(replayed=True, empty_patch=frozen["validation"]["empty"])
    return Path(frozen["patch"])


def _assess_attempt(session, case, output, *, control, assisted, evaluate):
    session, output = Path(session).resolve(), Path(output).resolve()
    if session.is_dir():
        session = session / "session.json"
    if session.name != "session.json" or case.get("split") not in ("train", "development"):
        raise ValueError("Expected a complete learning session and a non-final case")
    if output.is_relative_to(session.parent / "workspace") or output.is_relative_to(
        Path(case["directory"]) / "bundle"
    ):
        raise ValueError("Private checks must run outside all public inputs")
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    control = control or ExecutionControl(stop_path=output / "STOP")
    result = {
        "version": 1,
        "case_id": case["id"],
        "split": case["split"],
        "case_sha256": fingerprint(case),
        "panel_sha256": case.get("panel_sha256"),
        "kind": case["kind"],
        "lineage": case["lineage"],
        "mechanism": case["mechanism"],
        "family": case["family"],
        "assisted": assisted,
        "submitted": False,
        "replayed": False,
        "status": "infra_error",
        "reward": None,
        "success": False,
    }

    try:
        evaluate(session, output, control, result)
        if result["replayed"] and (
            digest(session) != result["session_sha256"]
            or digest(output / "patch.safetensors") != result["patch_sha256"]
        ):
            raise ValueError("Session or submission changed while independently checking")
    except Exception as error:
        # A corrupt receipt, cancelled grader, failed worker or inconclusive
        # measurement is never a negative learning target.
        result.update(
            status="infra_error", success=False, reward=None, reason=f"{type(error).__name__}: {error}"
        )
    if case["split"] != "train":
        result["reward"] = None
    result.update(
        eligible_for_rl=(
            result["reward"] is not None
            and result.get("student_only", False)
            and result.get("captured", False)
            and not result["assisted"]
        ),
        assessment_seconds=time.monotonic() - started,
    )
    publish_json(output / "assessment.json", result)
    return result


def assess_attempt(session, case, output, *, control=None, assisted=False):
    """Independently verify one submitted strategy. Keep operational failures distinct."""
    from .. import causal_case

    def evaluate(session, output, control, result):
        path = Path(case["directory"]) / "private.json"
        private = read_json(path)
        if "screen" in private:
            result["qualification_sha256"] = require_screen_qualification(case)
        else:
            load_panel(case)
            result["qualification_sha256"] = causal_case.require_qualification(path)
        record = _audit_session(session, case, result, control, screen="screen" in private)
        patch = _replay_selection(record, Path(private["bundle"]), output, control, result)
        if patch is not None:
            result.update(_check_weights(case, patch, output, control))

    return _assess_attempt(session, case, output, control=control, assisted=assisted, evaluate=evaluate)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measure", nargs=2, required=True, metavar=("MEASUREMENT", "SHA256"))
    args = parser.parse_args()
    _worker(Path(args.measure[0]), args.measure[1])
