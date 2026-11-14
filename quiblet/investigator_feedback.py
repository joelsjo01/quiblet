"""Development feedback from saved policy observations; no checker or file access.

Call ordinals are zero-based, matching inspect_call. Consecutive identical call
inventory entries share an inclusive ordinal range; actual calls remain distinct.
Summaries omit example rows and full constraint lists; inspect_call exposes the
already-recorded observation.
This module neither executes tools nor discovers unrequested VERIFY outcomes.
"""

from copy import deepcopy


SCORE_FIELDS = (
    "n", "recovered", "regressions", "gain_losses", "both_correct_losses",
    "losses", "correct", "prediction_changes",
)
FIT_FIELDS = (
    "patch_id", "attempt_id", "fit_loss_ids", "recovered_ids", "patch_norm",
    "deployed_primal_residual", "cache_hit",
)
SOLVER_FIELDS = (
    "status", "sweeps", "coordinate_updates", "constraints", "dimension",
    "primal_residual", "stationarity_residual", "complementarity_residual",
    "objective", "dual_objective", "duality_gap", "seconds", "interpretation",
)
EXAMPLE_FIELDS = (
    "index", "text", "label", "group", "functionality", "reference_prediction",
    "updated_prediction", "reference_logits", "updated_logits",
    "updated_signed_margin", "feature_norm",
)
INVENTORY_FORMAT = (
    "Singleton ordinal or inclusive ordinal_range=[first,last] with count. Ranges "
    "compress consecutive identical inventory metadata, not arguments or results. "
    "Inspect any original zero-based call ordinal in the range; compressed list "
    "positions are not call indices. All recorded calls remain available."
)


def _pick(value, fields):
    if not isinstance(value, dict):
        raise ValueError("Expected an observation dictionary")
    return {key: deepcopy(value[key]) for key in fields if key in value}


def _score(value):
    score = _pick(value, SCORE_FIELDS)
    if set(score) != set(SCORE_FIELDS) or any(type(v) is not int or v < 0 for v in score.values()):
        raise ValueError("Expected a complete integer task Score")
    return score


def _calls(episode):
    if not isinstance(episode, dict) or not isinstance(episode.get("execution", {}), dict):
        raise ValueError("Expected an episode with an execution dictionary")
    calls = episode.get("execution", {}).get("calls", [])
    if not isinstance(calls, list) or any(not isinstance(call, dict) for call in calls):
        raise ValueError("Expected an execution call list")
    return calls


def _operation(call):
    args = call.get("args", {})
    candidate = args.get("candidate", {}) if isinstance(args, dict) else {}
    return candidate.get("op") if isinstance(candidate, dict) else None


def _result(call):
    raw = call["result"]
    method, op = call.get("method"), _operation(call)
    if method == "describe":
        result = _pick(raw, ("version", "n_fit", "n_verify", "feature_dimension", "label_names",
                             "regression_ids", "protected_ids", "unchanged_id"))
        if "baseline_fit" in raw:
            result["baseline_fit"] = _score(raw["baseline_fit"])
        if "budgets" in raw:
            result["budgets"] = _pick(raw["budgets"], ("fits", "verifies", "calls", "seconds"))
        if "solver" in raw:
            result["solver"] = _pick(raw["solver"], (
                "max_sweeps", "primal_tolerance", "kkt_tolerance", "module", "repair_margin",
                "preservation_margin_cap", "tie_guard", "deployed_margin_tolerance"))
        return result
    if method == "examples" or (method == "evaluate" and op == "features"):
        fields = EXAMPLE_FIELDS if method == "examples" else ("index", "features")
        return {"examples": [_pick(row, fields) for row in raw["examples"]]}
    if method == "evaluate" and op in ("fit", "verify"):
        result = _pick(raw, FIT_FIELDS if op == "fit" else ("patch_id", "patch_norm", "cache_hit"))
        for key in ("fit", "verification") if op == "verify" else ("fit",):
            if key in raw:
                result[key] = _score(raw[key])
        if op == "fit" and "solver" in raw:
            result["solver"] = _pick(raw["solver"], SOLVER_FIELDS)
        return result
    # A forbidden operation can be recorded before the handler rejects it.
    return {}


def inspect_call(episode: dict, index: int) -> dict:
    """Return one recorded call, never a recomputation or backend-private state.

Arguments are the program's own submitted JSON, including malformed arguments;
results use the published API schema. Unknown host-added fields are excluded.
"""
    calls = _calls(episode)
    if type(index) is not int or not 0 <= index < len(calls):
        raise ValueError("Call index must be an existing nonnegative integer ordinal")
    call = calls[index]
    result = _pick(call, ("method", "args", "error"))
    if "result" in call:
        result["result"] = _result(call)
    return result


def _append_inventory(inventory, entry):
    """Losslessly encode consecutive equal metadata, excluding original ordinal."""
    metadata = {key: value for key, value in entry.items() if key != "ordinal"}
    if inventory:
        previous = inventory[-1]
        previous_metadata = {key: value for key, value in previous.items()
                             if key not in ("ordinal", "ordinal_range", "count")}
        if previous_metadata == metadata:
            if "ordinal" in previous:
                first = previous.pop("ordinal")
                previous.update(ordinal_range=[first, entry["ordinal"]], count=2)
            else:
                previous["ordinal_range"][1] = entry["ordinal"]
                previous["count"] += 1
            return
    inventory.append(entry)


def summarize_episode(episode: dict) -> dict:
    """Summarize execution and previously requested FIT/VERIFY feedback only."""
    calls = _calls(episode)
    execution = episode.get("execution", {})
    summary = _pick(episode, ("status", "selection_error", "error", "selected_id"))
    if "status" in execution:
        summary["execution_status"] = deepcopy(execution["status"])
    if "error" in execution:
        summary["execution_error"] = deepcopy(execution["error"])
    selected = episode.get("selected_id")
    summary.update(call_count=len(calls), call_inventory=[], call_inventory_format=INVENTORY_FORMAT,
                   fit_attempts=[], selected_verify=None)
    if selected is not None and "selected_fit" in episode:
        summary["selected_fit"] = _score(episode["selected_fit"])
    for ordinal in range(len(calls)):
        call = inspect_call(episode, ordinal)
        observation = call.get("result")
        inventory = {"ordinal": ordinal, "method": call.get("method"),
                     "result_keys": sorted(observation) if observation is not None else [],
                     "has_result": observation is not None}
        op = _operation(call)
        if call.get("method") == "evaluate":
            inventory["op"] = op
        _append_inventory(summary["call_inventory"], inventory)
        if call.get("method") != "evaluate":
            continue
        if op == "fit":
            attempt = {"ordinal": ordinal, "has_result": observation is not None}
            if "error" in call:
                attempt["error"] = deepcopy(call["error"])
            if observation is not None:
                attempt.update(_pick(observation, ("patch_id", "attempt_id", "fit", "patch_norm",
                                                   "deployed_primal_residual", "cache_hit")))
                for key in ("fit_loss_ids", "recovered_ids"):
                    if key in observation:
                        attempt[key.removesuffix("_ids") + "_count"] = len(observation[key])
            summary["fit_attempts"].append(attempt)
        if (op == "verify" and selected is not None and observation is not None
                and call["args"]["candidate"].get("patch_id") == selected
                and observation.get("patch_id") == selected and "verification" in observation):
            summary["selected_verify"] = deepcopy(observation["verification"])
            summary["selected_verify_ordinal"] = ordinal
    return summary
