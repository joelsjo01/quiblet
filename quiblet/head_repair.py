"""Bounded conventional binary-head repair, with separate discovery and checking.

The representation is fixed. Hildreth's dual coordinate descent projects the
original affine decision vector onto sampled margin halfspaces. At the iteration
limit, a deployed feasible iterate may qualify without an optimality claim;
nonconvergence never certifies that a repair is impossible.
"""

import argparse
import contextlib
import time
from pathlib import Path

import numpy as np
import torch

from .cases import digest, read_json, write_json
from .checking import score_case
from .contrast import partition, SPLIT_SEED
from .runner import environment, source_hashes, load_partition
from .targets import TargetPair, tensor_digest


MODULE = "classifier.out_proj"


def validate_config(config):
    required = {"version", "module", "repair_margin", "preservation_margin_cap", "tie_guard", "deployed_margin_tolerance",
                "solver", "logit_tolerance", "candidate_family", "selection", "interpretation"}
    if set(config) != required or type(config["version"]) is not int or config["version"] != 1 or config["module"] != MODULE:
        raise ValueError("Unsupported head-repair configuration")
    for key in ("repair_margin", "preservation_margin_cap", "tie_guard"):
        if type(config[key]) not in (int, float) or not np.isfinite(config[key]) or config[key] <= 0:
            raise ValueError("Margins and tie guard must be positive finite numbers")
    if config["tie_guard"] > min(config["repair_margin"], config["preservation_margin_cap"]):
        raise ValueError("Tie guard exceeds a declared margin")
    if (type(config["deployed_margin_tolerance"]) not in (int, float)
            or not 0 < config["deployed_margin_tolerance"] < config["tie_guard"]):
        raise ValueError("Deployed margin tolerance must be positive and smaller than the tie guard")
    solver = config["solver"]
    if set(solver) != {"max_sweeps", "primal_tolerance", "kkt_tolerance"}:
        raise ValueError("Invalid solver fields")
    if type(solver["max_sweeps"]) is not int or solver["max_sweeps"] <= 0:
        raise ValueError("max_sweeps must be a positive integer")
    for key in ("primal_tolerance", "kkt_tolerance"):
        if type(solver[key]) not in (int, float) or not 0 < solver[key] < config["tie_guard"]:
            raise ValueError("Solver tolerance must be positive and smaller than tie guard")
    if set(config["logit_tolerance"]) != {"atol", "rtol"} or any(
        type(v) not in (int, float) or not np.isfinite(v) or v < 0
        for v in config["logit_tolerance"].values()
    ):
        raise ValueError("Invalid logit tolerances")
    return config


def hildreth(a, b, *, max_sweeps, primal_tolerance, kkt_tolerance):
    """Minimize .5||delta||² subject to a @ delta >= b, in float64.

    The intercept is one ordinary coordinate in the Euclidean metric. Returned
    dual variables permit checking stationarity and complementary slackness.
    All rows are visited in fixed order; no randomness or wall-time stopping.
    """
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if (a.ndim != 2 or b.shape != (len(a),) or not len(a) or not a.shape[1]
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("Invalid finite constraint matrix/vector")
    if (type(max_sweeps) is not int or max_sweeps <= 0
            or not np.isfinite([primal_tolerance, kkt_tolerance]).all()
            or min(primal_tolerance, kkt_tolerance) <= 0):
        raise ValueError("Invalid solver bounds")
    norms = np.einsum("ij,ij->i", a, a)
    if (norms <= 0).any():
        raise ValueError("Constraint rows must have positive norm")
    delta, dual = np.zeros(a.shape[1]), np.zeros(len(a))
    updates = 0
    started = time.monotonic()
    status = "iteration_limit"
    for sweep in range(1, max_sweeps + 1):
        for i in range(len(a)):
            new = max(0.0, dual[i] + (b[i] - a[i] @ delta) / norms[i])
            change = new - dual[i]
            if change:
                delta += change * a[i]
                dual[i] = new
            updates += 1
        if not np.isfinite(delta).all() or not np.isfinite(dual).all():
            raise ValueError("Non-finite numerical solve")
        slack = a @ delta - b
        primal = float(np.maximum(-slack, 0).max())
        dual_direction = a.T @ dual
        stationarity = float(np.abs(delta - dual_direction).max())
        complementarity = float(np.abs(dual * slack).max())
        objective = float(delta @ delta / 2)
        dual_objective = float(dual @ b - dual_direction @ dual_direction / 2)
        gap = objective - dual_objective
        scale = 1 + objective
        if (primal <= primal_tolerance and stationarity <= kkt_tolerance
                and complementarity <= kkt_tolerance * scale
                and abs(gap) <= kkt_tolerance * scale):
            status = "converged"
            break
    return delta, dual, {"status": status, "sweeps": sweep, "coordinate_updates": updates,
                         "constraints": len(a), "dimension": a.shape[1],
                         "primal_residual": primal, "stationarity_residual": stationarity,
                         "complementarity_residual": complementarity,
                         "objective": objective, "dual_objective": dual_objective,
                         "duality_gap": gap, "seconds": time.monotonic() - started,
                         "interpretation": "Sampled margin projection only; iteration limit is not infeasibility."}


def head(pair):
    result = pair.model.get_submodule(MODULE)
    if (not isinstance(result, torch.nn.Linear) or result.out_features != 2
            or result.bias is None or result.weight.dtype != torch.float32):
        raise ValueError("Expected a float32 affine binary classifier.out_proj")
    return result


def finite_array(value, *, shape=None):
    value = np.asarray(value)
    if value.dtype.kind != "f" or not np.isfinite(value).all() or (shape is not None and value.shape != shape):
        raise ValueError("Invalid finite floating-point array or shape")
    return value


def head_logits(features, weight, bias):
    features = finite_array(features)
    if features.ndim != 2:
        raise ValueError("Expected a feature matrix")
    weight = finite_array(weight, shape=(2, features.shape[1]))
    bias = finite_array(bias, shape=(2,))
    with torch.inference_mode():
        result = torch.nn.functional.linear(torch.from_numpy(features.astype(np.float32)),
                                             torch.from_numpy(weight.astype(np.float32)),
                                             torch.from_numpy(bias.astype(np.float32))).numpy()
    return finite_array(result)


def compare_logits(actual, expected, tolerance):
    actual, expected = finite_array(actual), finite_array(expected)
    if actual.shape != expected.shape or actual.ndim != 2 or actual.shape[1] != 2:
        raise ValueError("Binary logit shapes differ")
    result = {"max_abs_error": float(np.max(np.abs(actual.astype(np.float64) - expected))),
              "within_tolerance": bool(np.allclose(actual, expected, **tolerance)),
              "prediction_changes": int((actual.argmax(1) != expected.argmax(1)).sum()),
              "exact": bool(np.array_equal(actual, expected))}
    if not result["within_tolerance"] or result["prediction_changes"]:
        raise AssertionError("Cached/live or replay logits disagree")
    return result


def extract_features(pair, inputs):
    """Capture the actual final Linear input; remove the hook even on failure."""
    values = []
    module = head(pair)
    if pair.model.training:
        raise ValueError("Feature extraction requires evaluation mode")
    def capture(_module, args):
        if len(args) != 1 or args[0].ndim != 2 or args[0].shape[1] != module.in_features:
            raise ValueError("Unexpected classifier activation")
        values.append(args[0].detach().cpu().clone())
    handle = module.register_forward_pre_hook(capture)
    try:
        logits = pair.ordinary(inputs).numpy()
    finally:
        handle.remove()
    features = torch.cat(values).numpy()
    finite_array(features, shape=(len(inputs), module.in_features))
    finite_array(logits, shape=(len(inputs), 2))
    return features, logits


@contextlib.contextmanager
def head_patch(pair, weight, bias):
    """Own the actual weights and RNG for the entire edit/reset lifecycle."""
    module = head(pair)
    weight = finite_array(weight, shape=tuple(module.weight.shape))
    bias = finite_array(bias, shape=tuple(module.bias.shape))
    previous = {"weight": module.weight.detach().clone(), "bias": module.bias.detach().clone()}
    cpu_rng = torch.get_rng_state()
    mps_rng = torch.mps.get_rng_state() if pair.device.type == "mps" else None
    was_training = pair.model.training
    start = time.monotonic()
    try:
        with torch.no_grad():
            module.weight.copy_(torch.as_tensor(weight, device=module.weight.device, dtype=module.weight.dtype))
            module.bias.copy_(torch.as_tensor(bias, device=module.bias.device, dtype=module.bias.dtype))
        pair.model.eval()
        pair.synchronize()
        pair.intervention_seconds += time.monotonic() - start
        yield
    finally:
        start = time.monotonic()
        with torch.no_grad():
            module.weight.copy_(previous["weight"])
            module.bias.copy_(previous["bias"])
        pair.model.train(was_training)
        torch.set_rng_state(cpu_rng)
        if mps_rng is not None:
            torch.mps.set_rng_state(mps_rng)
        pair.synchronize()
        pair.intervention_seconds += time.monotonic() - start


def verify_reset(pair, inputs, weight, bias, tolerance):
    before_hash = tensor_digest(pair.model.state_dict())
    module = head(pair)
    before = pair.ordinary(inputs).numpy()
    with head_patch(pair, module.weight.detach().cpu().numpy().copy(), module.bias.detach().cpu().numpy().copy()):
        noop = pair.ordinary(inputs).numpy()
    rng = torch.get_rng_state().clone()
    try:
        with head_patch(pair, weight, bias):
            changed = pair.ordinary(inputs).numpy()
            torch.rand(3)
            raise RuntimeError("intentional head reset check")
    except RuntimeError as error:
        if str(error) != "intentional head reset check":
            raise
    after = pair.ordinary(inputs).numpy()
    if before_hash != tensor_digest(pair.model.state_dict()) or not torch.equal(rng, torch.get_rng_state()):
        raise AssertionError("Head intervention leaked weights or RNG")
    return {"noop": compare_logits(noop, before, tolerance),
            "after_exception": compare_logits(after, before, tolerance),
            "intervention_max_abs_effect": float(np.max(np.abs(changed - before))),
            "restored_state_sha256": before_hash}


def score(labels, reference, updated, proposed, intervened=True):
    return score_case([int(v) for v in labels], *[v.argmax(1).tolist() for v in (reference, updated, proposed)],
                      intervened=intervened)


def losses(result):
    return result["gain_losses"] + result["both_correct_losses"]


def fit_candidates(features, labels, reference, updated, weight, bias, config):
    """Every argument contains FIT only. VERIFY cannot influence fitting."""
    validate_config(config)
    features = finite_array(features)
    labels = np.asarray(labels)
    if labels.shape != (len(features),) or labels.dtype.kind not in "iu" or not np.isin(labels, [0, 1]).all():
        raise ValueError("Expected binary integer labels")
    finite_array(reference, shape=(len(features), 2)); finite_array(updated, shape=(len(features), 2))
    finite_array(weight, shape=(2, features.shape[1])); finite_array(bias, shape=(2,))
    ref, new = reference.argmax(1), updated.argmax(1)
    regression = np.flatnonzero((ref == labels) & (new != labels)).tolist()
    protected = np.flatnonzero(new == labels).tolist()
    z = np.column_stack((features.astype(np.float64), np.ones(len(features))))
    old = np.r_[weight[1].astype(np.float64) - weight[0], float(bias[1]) - float(bias[0])]
    signed = (2 * labels.astype(np.float64) - 1)[:, None] * z
    original_margin = signed @ old
    preservation = np.maximum(config["tie_guard"], np.minimum(original_margin[protected], config["preservation_margin_cap"]))
    candidates = [{"id": 0, "kind": "unchanged", "target_indices": [], "solver": None, "patch_norm": 0.0}]
    weights, biases, deltas, duals = [weight.copy()], [bias.copy()], [np.zeros(z.shape[1])], [np.zeros(0)]
    target_sets = [regression] + [[i] for i in regression] if regression else []
    for targets in target_sets:
        indices = protected + targets
        margins = np.r_[preservation, np.full(len(targets), config["repair_margin"])]
        a, b = signed[indices], margins - original_margin[indices]
        delta, dual, report = hildreth(a, b, **config["solver"])
        w = (weight.astype(np.float64) + np.outer([-0.5, 0.5], delta[:-1])).astype(np.float32)
        bias_new = (bias.astype(np.float64) + np.array([-0.5, 0.5]) * delta[-1]).astype(np.float32)
        finite_array(w); finite_array(bias_new)
        norm = float(np.sqrt(np.sum((w.astype(np.float64) - weight) ** 2)
                             + np.sum((bias_new.astype(np.float64) - bias) ** 2)))
        candidates.append({"id": len(candidates), "kind": "joint" if len(candidates) == 1 else "single",
                           "target_indices": targets, "constraint_indices": indices,
                           "solver": report, "patch_norm": norm})
        weights.append(w); biases.append(bias_new); deltas.append(delta); duals.append(dual)
        print(f"FIT head candidate {len(candidates) - 1}: {report['status']}, {report['sweeps']} sweeps", flush=True)
    for candidate, w, b in zip(candidates, weights, biases):
        values = head_logits(features, w, b)
        candidate["fit"] = score(labels, reference, updated, values, candidate["id"] != 0)
        if candidate["id"] == 0:
            candidate.update(fit_eligible=True, fit_status="unchanged", deployed_primal_residual=None)
            continue
        indices = candidate["constraint_indices"]
        margins = np.r_[preservation, np.full(len(candidate["target_indices"]), config["repair_margin"])]
        deployed_signed_margin = (2 * labels[indices].astype(np.float64) - 1) * (
            values[indices, 1].astype(np.float64) - values[indices, 0])
        residual = float(np.maximum(margins - deployed_signed_margin, 0).max())
        feasible = (residual <= config["deployed_margin_tolerance"] and losses(candidate["fit"]) == 0
                    and all(values[i].argmax() == labels[i] for i in candidate["target_indices"]))
        candidate.update(deployed_primal_residual=residual, fit_eligible=feasible,
                         fit_status=("converged_feasible" if candidate["solver"]["status"] == "converged"
                                     else "feasible_at_limit") if feasible else "unresolved")
    return candidates, {"weights": np.stack(weights), "biases": np.stack(biases), "deltas": np.stack(deltas),
                        **{f"dual_{i}": value for i, value in enumerate(duals)}}, regression, protected


def select_candidate(candidates):
    best, key = 0, (0, 0.0, 0)
    for c in candidates:
        if not c["fit_eligible"] or losses(c["verify"]):
            continue
        recovered = c["fit"]["cohorts"]["regression"]["candidate_correct"] + c["verify"]["cohorts"]["regression"]["candidate_correct"]
        proposed = (recovered, -c["patch_norm"], -c["id"])
        if recovered > 0 and proposed > key:
            best, key = c["id"], proposed
    return best


def model_costs(pair):
    return {**pair.costs(), "forward_calls": getattr(pair, "_head_forward_calls", 0)}


def count_forwards(pair):
    pair._head_forward_calls = 0
    def before(_module, _args):
        pair._head_forward_calls += 1
    return pair.model.register_forward_pre_hook(before)


def cost_difference(pair, before):
    now = model_costs(pair)
    return {key: now[key] - before[key] for key in
            ("forward_examples", "padded_tokens", "forward_calls", "forward_seconds", "intervention_seconds")}


def save_arrays(path, values):
    np.savez_compressed(path, **values)
    return digest(path)


def discover(directory, output, config_path, *, device="cpu", healthy=False):
    started = time.monotonic()
    directory, output = Path(directory), Path(output)
    config = validate_config(read_json(config_path))
    output.mkdir(parents=True, exist_ok=False)
    protocol = {"config": config, "config_sha256": digest(config_path), "data_directory": str(directory.resolve()),
                "manifest_sha256": digest(directory / "manifest.json"), "source_sha256": source_hashes(),
                "environment": environment(), "split_seed": SPLIT_SEED, "healthy": healthy, "device": device,
                "fit_metric": "Euclidean norm of binary decision-vector change, including intercept; equal/opposite class-row updates",
                "selection": config["selection"], "interpretation": config["interpretation"]}
    write_json(output / "protocol.json", protocol)
    report = {"phase": "protocol_frozen", "protocol_sha256": digest(output / "protocol.json"),
              "protocol": protocol, "cost_phases": {}}
    write_json(output / "study.json", report)
    pair, counter = None, None
    try:
        pair = TargetPair(directory, device=device, healthy=healthy)
        counter = count_forwards(pair)
        rows = load_partition(directory, "discovery", pair.manifest)
        fit, verify = partition(rows)
        if {rows[i]["group"] for i in fit} & {rows[i]["group"] for i in verify}:
            raise AssertionError("FIT/VERIFY groups overlap")
        inputs = pair.inputs(rows)
        labels = np.array([r["label"] for r in rows], dtype=np.int64)
        module = head(pair)
        weight, bias = module.weight.detach().cpu().numpy().copy(), module.bias.detach().cpu().numpy().copy()
        before = model_costs(pair)
        features, updated = extract_features(pair, inputs)
        report["cost_phases"]["updated_features"] = cost_difference(pair, before)
        reconstruction = compare_logits(head_logits(features, weight, bias), updated, config["logit_tolerance"])
        before = model_costs(pair)
        with pair.intervention({"kind": "weights", "alpha": 0}):
            reference = pair.ordinary(inputs).numpy()
        report["cost_phases"]["reference_endpoint"] = cost_difference(pair, before)
        report.update(case_id=pair.config["case_id"], case_group=pair.config["case_group"], manifest=pair.manifest,
                      rows=[{k: v for k, v in row.items() if k != "text"} for row in rows],
                      fit_indices=fit, verify_indices=verify, tokenization=pair.tokenization,
                      original_head_reconstruction=reconstruction,
                      updated_state_sha256=tensor_digest(pair.updated))
        raw = {"features": features, "updated_logits": updated, "reference_logits": reference,
               "original_weight": weight, "original_bias": bias, "labels": labels,
               "fit_indices": np.array(fit), "verify_indices": np.array(verify)}
        report["features_sha256"] = save_arrays(output / "features.npz", raw)
        fitting_start = time.monotonic()
        try:
            candidates, patches, regressions, protected = fit_candidates(
                features[fit], labels[fit], reference[fit], updated[fit], weight, bias, config)
        finally:
            report["numerical_fit_seconds"] = time.monotonic() - fitting_start
        report.update(fit_regression_indices=[fit[i] for i in regressions], protected_fit_indices=[fit[i] for i in protected],
                      candidate_bound=2 + len(regressions) if regressions else 1,
                      numerical_coordinate_updates=sum(c["solver"]["coordinate_updates"] for c in candidates[1:]))
        report["patches_sha256"] = save_arrays(output / "patches.npz", patches)
        write_json(output / "fit-candidates.json", {"candidates": candidates, "patches_sha256": report["patches_sha256"],
                                                     "features_sha256": report["features_sha256"]})
        report["fit_candidates_sha256"] = digest(output / "fit-candidates.json")
        report["phase"] = "fit_frozen_before_verification"
        write_json(output / "study.json", report)
        verification_start = time.monotonic()
        for c in candidates:
            values = head_logits(features[verify], patches["weights"][c["id"]], patches["biases"][c["id"]])
            c["verify"] = score(labels[verify], reference[verify], updated[verify], values, c["id"] != 0)
        report["numerical_verify_seconds"] = time.monotonic() - verification_start
        selected = select_candidate(candidates)
        report.update(candidates=candidates, selected_id=selected, phase="selection_frozen_before_live_replay")
        write_json(output / "selection.json", {"selected_id": selected, "patches_sha256": report["patches_sha256"],
                                               "fit_candidates_sha256": report["fit_candidates_sha256"],
                                               "candidates": candidates})
        report["selection_sha256"] = digest(output / "selection.json")
        write_json(output / "study.json", report)
        w, b = patches["weights"][selected], patches["biases"][selected]
        before = model_costs(pair)
        report["reset_verification"] = verify_reset(pair, inputs[:8], w, b, config["logit_tolerance"])
        report["cost_phases"]["reset_controls"] = cost_difference(pair, before)
        before = model_costs(pair)
        with head_patch(pair, w, b):
            live = pair.ordinary(inputs).numpy()
        report["cost_phases"]["selected_live_replay"] = cost_difference(pair, before)
        report["selected_live_comparison"] = compare_logits(live, head_logits(features, w, b), config["logit_tolerance"])
        report["selected_live_sha256"] = save_arrays(output / "selected-live.npz", {"logits": live})
        if tensor_digest(pair.model.state_dict()) != report["updated_state_sha256"]:
            raise AssertionError("Discovery did not restore target state")
        if source_hashes() != protocol["source_sha256"] or digest(directory / "manifest.json") != protocol["manifest_sha256"]:
            raise ValueError("Execution source or manifest changed during discovery")
        report["phase"] = "complete"
    except Exception as error:
        report.update(phase="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report.update(wall_seconds=time.monotonic() - started)
        if pair is not None:
            report["total_costs"] = model_costs(pair)
        if counter is not None:
            counter.remove()
        write_json(output / "study.json", report)
    return report


def load_study(directory):
    directory = Path(directory)
    report = read_json(directory / "study.json")
    protocol = report["protocol"]
    if (report["phase"] != "complete" or protocol["source_sha256"] != source_hashes()
            or protocol["environment"] != environment()):
        raise ValueError("Incomplete study or changed source/dependencies")
    for name, field in (("protocol.json", "protocol_sha256"), ("features.npz", "features_sha256"),
                        ("patches.npz", "patches_sha256"), ("fit-candidates.json", "fit_candidates_sha256"),
                        ("selection.json", "selection_sha256"), ("selected-live.npz", "selected_live_sha256")):
        if digest(directory / name) != report[field]:
            raise ValueError("Changed study artifact: " + name)
    if read_json(directory / "protocol.json") != protocol:
        raise ValueError("Protocol mismatch")
    selection = read_json(directory / "selection.json")
    if selection["selected_id"] != report["selected_id"] or selection["candidates"] != report["candidates"]:
        raise ValueError("Selected candidate changed")
    if digest(Path(protocol["data_directory"]) / "manifest.json") != protocol["manifest_sha256"]:
        raise ValueError("Input manifest changed")
    validate_config(protocol["config"])
    with np.load(directory / "patches.npz", allow_pickle=False) as archive:
        patches = dict(archive)
    count = len(report["candidates"])
    if patches["weights"].ndim != 3 or patches["weights"].shape[:2] != (count, 2):
        raise ValueError("Invalid saved head weight shape")
    finite_array(patches["weights"]); finite_array(patches["biases"], shape=(count, 2))
    if type(report["selected_id"]) is not int or not 0 <= report["selected_id"] < count:
        raise ValueError("Invalid selected ID")
    return report, patches


def check(study_directory, output, *, device="cpu", replay_report=None):
    """Evaluate the frozen selection once; replay explicitly reuses that check."""
    started = time.monotonic()
    study_directory, output = Path(study_directory), Path(output)
    raw_path = output.with_suffix(".npz")
    if output.exists() or raw_path.exists():
        raise FileExistsError("Preserve previous check/replay outputs")
    study, patches = load_study(study_directory)
    protocol = study["protocol"]
    if device != protocol["device"]:
        raise ValueError("Use the discovery device for checking and replay")
    receipt = study_directory / "check-receipt.json"
    registration = study_directory / "check-registration.json"
    previous = None
    if replay_report is None:
        if registration.exists():
            raise FileExistsError("CHECK already requested; use replay, never retune or rerun selection")
        write_json(registration, {"study_sha256": digest(study_directory / "study.json"), "output": str(output.resolve())})
    else:
        previous = read_json(replay_report)
        saved = read_json(receipt)
        if (saved["report_sha256"] != digest(replay_report) or previous["phase"] != "complete"
                or previous["study_sha256"] != digest(study_directory / "study.json")
                or previous["raw_sha256"] != digest(previous["raw_file"])):
            raise ValueError("Changed or incomplete original check")
    report = {"phase": "registered", "stage": "replay" if previous else "check",
              "study_sha256": digest(study_directory / "study.json"), "selected_id": study["selected_id"],
              "source_sha256": source_hashes(), "environment": environment(), "device": device,
              "interpretation": protocol["config"]["interpretation"], "cost_phases": {}}
    write_json(output, report)
    pair, counter, raw = None, None, {}
    try:
        pair = TargetPair(protocol["data_directory"], device=device, healthy=protocol["healthy"])
        counter = count_forwards(pair)
        if tensor_digest(pair.updated) != study["updated_state_sha256"]:
            raise ValueError("Updated checkpoint state changed")
        rows = load_partition(protocol["data_directory"], "check", pair.manifest)
        if {r["group"] for r in rows} & {r["group"] for r in study["rows"]}:
            raise ValueError("CHECK groups overlap discovery")
        inputs = pair.inputs(rows)
        labels = np.array([r["label"] for r in rows])
        selected = study["selected_id"]
        w, b = patches["weights"][selected], patches["biases"][selected]
        module = head(pair)
        if (not np.array_equal(module.weight.detach().cpu().numpy(), patches["weights"][0])
                or not np.array_equal(module.bias.detach().cpu().numpy(), patches["biases"][0])):
            raise ValueError("Saved original head differs from the loaded checkpoint")
        before = model_costs(pair)
        features, updated = extract_features(pair, inputs)
        raw.update(features=features, updated_logits=updated, labels=labels)
        report["cost_phases"]["updated_features"] = cost_difference(pair, before)
        report["original_head_reconstruction"] = compare_logits(
            head_logits(features, patches["weights"][0], patches["biases"][0]), updated,
            protocol["config"]["logit_tolerance"])
        before = model_costs(pair)
        with pair.intervention({"kind": "weights", "alpha": 0}):
            reference = pair.ordinary(inputs).numpy()
        raw["reference_logits"] = reference
        report["cost_phases"]["reference_endpoint"] = cost_difference(pair, before)
        before = model_costs(pair)
        report["reset_verification"] = verify_reset(pair, inputs[:8], w, b, protocol["config"]["logit_tolerance"])
        report["cost_phases"]["reset_controls"] = cost_difference(pair, before)
        before = model_costs(pair)
        with head_patch(pair, w, b):
            proposed = pair.ordinary(inputs).numpy()
        raw["selected_logits"] = proposed
        report["cost_phases"]["selected_live"] = cost_difference(pair, before)
        report["live_comparison"] = compare_logits(proposed, head_logits(features, w, b), protocol["config"]["logit_tolerance"])
        report.update(rows=[{k: v for k, v in r.items() if k != "text"} for r in rows], tokenization=pair.tokenization,
                      scores={"unchanged": score(labels, reference, updated, updated, False),
                              "rollback": score(labels, reference, updated, reference, not protocol["healthy"]),
                              "selected": score(labels, reference, updated, proposed, selected != 0)})
        if tensor_digest(pair.model.state_dict()) != study["updated_state_sha256"]:
            raise AssertionError("CHECK did not restore target state")
        if previous is not None:
            with np.load(previous["raw_file"], allow_pickle=False) as old:
                if set(old.files) != set(raw) or any(old[k].shape != raw[k].shape for k in raw):
                    raise ValueError("Replay array identity/shape mismatch")
                report["replay_exact"] = all(np.array_equal(raw[k], old[k]) for k in raw)
                report["replay_logits"] = {k: compare_logits(raw[k], old[k], protocol["config"]["logit_tolerance"])
                                           for k in ("reference_logits", "updated_logits", "selected_logits")}
            if report["scores"] != previous["scores"] or report["rows"] != previous["rows"]:
                raise AssertionError("Replay outcomes differ")
        if source_hashes() != protocol["source_sha256"]:
            raise ValueError("Execution source changed during CHECK")
        report["phase"] = "complete"
    except Exception as error:
        report.update(phase="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report.update(raw_file=str(raw_path.resolve()), raw_sha256=save_arrays(raw_path, raw),
                      wall_seconds=time.monotonic() - started)
        if pair is not None:
            report["total_costs"] = model_costs(pair)
        if counter is not None:
            counter.remove()
        write_json(output, report)
    if previous is None:
        write_json(receipt, {"report_sha256": digest(output), "raw_sha256": digest(raw_path)})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("discover", "check", "replay"):
        command = subparsers.add_parser(name)
        command.add_argument("--output", required=True)
        command.add_argument("--device", choices=("cpu", "mps"), default="cpu")
        if name == "discover":
            command.add_argument("--data", required=True)
            command.add_argument("--config", default="configs/head_repair.json")
            command.add_argument("--healthy", action="store_true")
        else:
            command.add_argument("--study", required=True)
            if name == "replay":
                command.add_argument("--report", required=True)
    args = parser.parse_args()
    if args.command == "discover":
        result = discover(args.data, args.output, args.config, device=args.device, healthy=args.healthy)
        print("discovery complete; selected", result["selected_id"], "of", len(result["candidates"]))
    else:
        result = check(args.study, args.output, device=args.device, replay_report=getattr(args, "report", None))
        print(args.command, "complete; observed_pareto_improvement", result["scores"]["selected"]["observed_pareto_improvement"])


if __name__ == "__main__":
    main()
