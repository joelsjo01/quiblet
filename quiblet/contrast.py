"""Fit-frozen intervention portfolios and grouped verification experiments.

Matrix acquisition is an audit cost. Replay counts are hypothetical additional
execution until verified by live replay; cached endpoint algebra is always free.
The original checker partition is never opened here.
"""

import hashlib
import json
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from .cases import digest, read_json, write_json
from .checking import score_case
from .response_predictor import ResponsePredictor, response_features, event_targets, brier_score
from .runner import environment, source_hashes, load_partition, predictions
from .sandbox import run_strategy
from .targets import open_target, validate_candidate, tensor_digest


SPLIT_SEED = "quiblet-contrast-transfer-v1"
MODES = ("fit_only", "full", "uniform", "contrast", "density", "counterexample", "predictor")


def bucket(group, modulus=2):
    return int(hashlib.sha256(f"{SPLIT_SEED}:{group}".encode()).hexdigest(), 16) % modulus


def partition(rows):
    fit = [i for i, row in enumerate(rows) if bucket(row["group"]) == 0]
    verify = [i for i, row in enumerate(rows) if bucket(row["group"]) == 1]
    if not fit or not verify:
        raise ValueError("Both component-disjoint partitions must be nonempty")
    return fit, verify


def canonical(candidate, blocks, classes):
    candidate = validate_candidate(candidate, blocks, classes)
    if candidate["kind"] == "weights":
        candidate["blocks"] = {k: v for k, v in candidate["blocks"].items() if v != candidate["alpha"]}
        coefficients = [candidate["blocks"].get(k, candidate["alpha"]) for k in blocks]
        if coefficients and len(set(coefficients)) == 1:
            candidate = {"kind": "weights", "alpha": coefficients[0], "blocks": {}}
    elif candidate["kind"] == "ensemble" and candidate["alpha"] in (0, 1):
        candidate = {"kind": "weights", "alpha": candidate["alpha"], "blocks": {}}
    elif candidate["kind"] == "threshold" and candidate["threshold"] == 0.5:
        candidate = {"kind": "weights", "alpha": 1.0, "blocks": {}}
    return candidate


def analytical(candidate):
    return (candidate["kind"] != "weights" or
            (not candidate["blocks"] and candidate["alpha"] in (0, 1)))


def counts(labels, reference, updated, proposed):
    labels, reference, updated, proposed = map(np.asarray, (labels, reference, updated, proposed))
    return {"recovered": int(((reference == labels) & (updated != labels) & (proposed == labels)).sum()),
            "losses": int(((updated == labels) & (proposed != labels)).sum())}


def candidate_tie(candidate, blocks, index):
    copies = 2 if candidate["kind"] in {"ensemble", "gate"} else 1
    if candidate["kind"] == "weights":
        distance = np.mean([abs(1 - candidate["blocks"].get(b, candidate["alpha"])) for b in blocks])
    elif candidate["kind"] == "threshold":
        distance = abs(candidate["threshold"] - 0.5)
    else:
        distance = 1 - candidate.get("alpha", 0)
    return [-copies, -float(distance), -index]


def _cost_difference(after, before):
    return {k: after[k] - before[k] for k in ("forward_examples", "forward_seconds", "intervention_seconds", "padded_tokens")}


def build(directory, output, *, device="cpu", transfer_model=None, healthy=False):
    """Acquire a response matrix after freezing FIT-only forecasts on VERIFY."""
    start = time.monotonic()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    protocol = {"split_seed": SPLIT_SEED, "source_sha256": source_hashes(), "environment": environment(),
                "input_manifest_sha256": digest(Path(directory) / "manifest.json"),
                "construction": "39-evaluation block_search; nine ensembles; full-fit and five leave-fold-out gates; binary threshold",
                "selection": "zero fit and verification losses; maximum combined recovery, then fewer copies/smaller change/stable ID",
                "transfer_model": str(transfer_model) if transfer_model else None,
                "transfer_model_sha256": digest(transfer_model) if transfer_model else None,
                "healthy": healthy, "predictor_l2": 0.01,
                "interpretation": "Grouped development study; new model responses do not create independent lineage or unseen input data."}
    write_json(output / "protocol.json", protocol)
    pair = open_target(directory, device=device, healthy=healthy)
    rows = load_partition(directory, "discovery", pair.manifest)
    fit, verify = partition(rows)
    inputs = pair.inputs(rows)
    reset = pair.verify_reset(inputs[:8])
    endpoints = tuple(pair.predict({"kind": "weights", "alpha": a}, inputs) for a in (0, 1))
    labels = np.array([r["label"] for r in rows])
    reference, updated = (p.argmax(-1).numpy() for p in endpoints)
    groups = [pair.config["case_group"] + ":" + r["group"] for r in rows]
    setup = pair.costs()
    setup_wall = time.monotonic() - start
    fit_start = time.monotonic()
    candidates, fit_values, keys = [], [], {}
    fit_inputs = [inputs[i] for i in fit]
    fit_endpoints = tuple(p[fit] for p in endpoints)

    def register(candidate):
        candidate = canonical(candidate, pair.blocks, len(pair.label_names))
        key = json.dumps(candidate, sort_keys=True)
        if key not in keys:
            index = len(candidates)
            keys[key] = index
            candidates.append(candidate)
            if candidate["kind"] == "weights" and analytical(candidate):
                values = fit_endpoints[int(candidate["alpha"])]
            else:
                values = pair.predict(candidate, fit_inputs, endpoints=fit_endpoints)
            fit_values.append(values)
            print(f"FIT candidate {index}: {candidate}", flush=True)
        return keys[key]

    unchanged_id = register({"kind": "weights", "alpha": 1})
    register({"kind": "weights", "alpha": 0})
    construction = []

    def run_fit(name, subset):
        local_endpoints = tuple(p[subset] for p in fit_endpoints)
        local_labels = labels[np.array(fit)[subset]].tolist()
        local_ref, local_new = [p.argmax(-1).tolist() for p in local_endpoints]
        def handler(method, args):
            if method == "describe":
                return {"blocks": pair.blocks, "n_examples": len(subset), "label_names": pair.label_names,
                        "observation_page_size": pair.observation_page_size,
                        "updated": score_case(local_labels, local_ref, local_new, local_new)}
            if method != "evaluate":
                raise ValueError("Fit construction supports describe/evaluate only")
            positions = args.get("indices", list(range(len(subset))))
            if not positions or len(set(positions)) != len(positions) or any(type(i) is not int or not 0 <= i < len(subset) for i in positions):
                raise ValueError("Invalid fit subset")
            cid = register(args["candidate"])
            values = fit_values[cid][[subset[i] for i in positions]]
            cand = candidates[cid]
            result = score_case(*[[v[i] for i in positions] for v in (local_labels, local_ref, local_new)], predictions(values, cand))
            result.update(indices=positions, predictions=predictions(values, cand), observation_page_size=pair.observation_page_size)
            if len(positions) <= pair.observation_page_size:
                a, b = (p[positions] for p in local_endpoints)
                result.update(probabilities=values.tolist(), labels=[local_labels[i] for i in positions],
                              groups=[groups[fit[subset[i]]] for i in positions],
                              reference_predictions=a.argmax(-1).tolist(), updated_predictions=b.argmax(-1).tolist(),
                              reference_confidence=a.max(-1).values.tolist(), updated_confidence=b.max(-1).values.tolist())
            return result
        result = run_strategy(Path("strategies", name + ".py").read_text(), handler, seconds=1800, max_calls=8192)
        construction.append({"name": name, "fit_rows": len(subset), "fit_subset_indices": subset,
                             "status": result["status"], "candidate": result["candidate"],
                             "calls": [{"method": c["method"], "args": c["args"]} for c in result["calls"]],
                             "elapsed_seconds": result["elapsed_seconds"], "error": result.get("error")})
        if result["status"] != "ok":
            write_json(output / "construction-failure.json", {"construction": construction, "costs": pair.costs()})
            raise RuntimeError(f"Candidate construction failed: {name}: {result}")
        register(result["candidate"])

    # Keep the same declared grid even when the adaptive constructor abstains
    # early on a healthy/no-regression fit partition.
    for step in range(11):
        register({"kind": "weights", "alpha": step / 10})
    run_fit("block_search", list(range(len(fit))))
    for step in range(1, 10):
        register({"kind": "ensemble", "alpha": step / 10})
    run_fit("gate", list(range(len(fit))))
    for fold in range(5):
        subset = [j for j, i in enumerate(fit) if bucket(rows[i]["group"], 5) != fold]
        if subset:
            run_fit("gate", subset)
    if len(pair.label_names) == 2:
        run_fit("threshold", list(range(len(fit))))
    fit_cost = _cost_difference(pair.costs(), setup)
    fit_wall = time.monotonic() - fit_start
    unknown = [i for i, c in enumerate(candidates) if not analytical(c)]
    if not unknown:
        raise ValueError("The portfolio has no unknown weight interventions")
    features = np.concatenate([response_features(*(p[fit].numpy() for p in endpoints), candidates[i], pair.blocks) for i in unknown])
    outcomes = [event_targets(labels[fit], reference[fit], updated[fit], fit_values[i].argmax(-1).numpy()) for i in unknown]
    targets = {event: np.concatenate([v[event] for v in outcomes]) for event in ("harm", "recovery")}
    predictor = ResponsePredictor().fit(features, targets, [groups[j] for _ in unknown for j in fit])
    (output / "predictor.json").write_text(predictor.to_json())
    forecast_start = time.monotonic()
    models = {"local": predictor}
    transfer_costs = None
    if transfer_model:
        if digest(transfer_model) != protocol["transfer_model_sha256"]:
            raise ValueError("Transferred predictor changed during candidate fitting")
        models["transfer"] = ResponsePredictor.from_json(Path(transfer_model).read_text())
        parent = Path(transfer_model).parent / "study.json"
        if parent.exists():
            origin = read_json(parent)
            if origin["predictor_sha256"] != protocol["transfer_model_sha256"]:
                raise ValueError("Transferred model and original study differ")
            transfer_costs = {k: origin[k] for k in ("case_id", "setup_costs", "fit_costs", "predictor_fit")}
    forecasts = {}
    for name, model in models.items():
        by_candidate = [model.predict(response_features(*(p[verify].numpy() for p in endpoints), c, pair.blocks),
                                      [groups[i] for i in verify]) for c in candidates]
        for estimator in ("logistic", "constant"):
            for event in ("harm", "recovery"):
                forecasts[f"{name}_{estimator}_{event}"] = np.stack([v[estimator][event] for v in by_candidate])
    # A pooled prevalence is too weak when candidate strength already predicts
    # much of the response. Also condition the constant baseline on candidate.
    for event in ("harm", "recovery"):
        constants = []
        for cid, c in enumerate(candidates):
            target = event_targets(labels[fit], reference[fit], updated[fit],
                                   np.array(predictions(fit_values[cid], c)))[event]
            group_values = {}
            for group, value in zip([groups[i] for i in fit], target):
                if np.isfinite(value):
                    group_values.setdefault(group, []).append(value)
            prevalence = float(np.mean([np.mean(v) for v in group_values.values()])) if group_values else 0.5
            constants.append(np.full(len(verify), prevalence))
        forecasts["candidate_constant_" + event] = np.stack(constants)
    np.savez_compressed(output / "forecasts.npz", **forecasts)
    if source_hashes() != protocol["source_sha256"]:
        raise ValueError("Execution source changed during fitting")
    report = {"protocol": protocol, "protocol_sha256": digest(output / "protocol.json"), "manifest": pair.manifest,
              "case_id": pair.config["case_id"], "case_group": pair.config["case_group"],
              "healthy_no_update_control": healthy, "environment": environment(), "source_sha256": source_hashes(),
              "reset_verification": reset, "tokenization": pair.tokenization,
              "rows": [{k: v for k, v in r.items() if k != "text"} for r in rows], "fit_indices": fit, "verify_indices": verify,
              "groups": groups, "blocks": pair.blocks, "batch_size": pair.execution["batch_size"],
              "unchanged_id": unchanged_id, "candidates": candidates, "unknown_candidates": unknown,
              "construction": construction, "setup_costs": setup, "fit_costs": fit_cost,
              "setup_wall_seconds": setup_wall, "fit_wall_seconds": fit_wall,
              "forecast_seconds": time.monotonic() - forecast_start, "transfer_origin_costs": transfer_costs,
              "predictor_fit": predictor.fit_report, "forecasts_sha256": digest(output / "forecasts.npz"),
              "predictor_sha256": digest(output / "predictor.json"), "phase": "forecasts_frozen_before_verification"}
    write_json(output / "study.json", report)
    # This registration exists before any non-endpoint VERIFY intervention runs.
    write_json(output / "forecast-registration.json", report)
    np.savez_compressed(output / "endpoints.npz", reference=endpoints[0].numpy(), updated=endpoints[1].numpy())
    matrix = np.lib.format.open_memmap(output / "responses.npy", mode="w+", dtype=np.float32,
                                      shape=(len(candidates), len(rows), len(pair.label_names)))
    matrix[:] = np.nan
    for i, values in enumerate(fit_values):
        matrix[i, fit] = values.numpy()
    verify_inputs = [inputs[i] for i in verify]
    verify_endpoints = tuple(p[verify] for p in endpoints)
    before = pair.costs()
    for i, candidate in enumerate(candidates):
        if candidate["kind"] == "weights" and analytical(candidate):
            values = verify_endpoints[int(candidate["alpha"])]
        else:
            values = pair.predict(candidate, verify_inputs, endpoints=verify_endpoints)
        matrix[i, verify] = values.numpy()
        matrix.flush()
        report.update(completed_verification_candidates=i + 1, total_costs=pair.costs(), wall_seconds=time.monotonic() - start)
        write_json(output / "study.json", report)
        print(f"VERIFY matrix {i + 1}/{len(candidates)}", flush=True)
    report.update(phase="complete", matrix_sha256=digest(output / "responses.npy"), endpoints_sha256=digest(output / "endpoints.npz"),
                  verification_audit_costs=_cost_difference(pair.costs(), before), total_costs=pair.costs(), wall_seconds=time.monotonic() - start)
    write_json(output / "study.json", report)
    if source_hashes() != protocol["source_sha256"]:
        raise ValueError("Execution source changed during verification")
    return report


def load_study(directory):
    directory = Path(directory)
    report = read_json(directory / "study.json")
    if report["phase"] != "complete" or report["source_sha256"] != source_hashes() or report["environment"] != environment():
        raise ValueError("Incomplete study or changed execution source/dependencies")
    for filename, field in (("responses.npy", "matrix_sha256"), ("endpoints.npz", "endpoints_sha256"),
                            ("forecasts.npz", "forecasts_sha256"), ("predictor.json", "predictor_sha256"), ("protocol.json", "protocol_sha256")):
        if digest(directory / filename) != report[field]:
            raise ValueError(f"Changed study artifact: {filename}")
    matrix = np.load(directory / "responses.npy", mmap_mode="r", allow_pickle=False)
    with np.load(directory / "endpoints.npz", allow_pickle=False) as data:
        endpoints = (data["reference"], data["updated"])
    with np.load(directory / "forecasts.npz", allow_pickle=False) as data:
        forecasts = dict(data)
    return report, matrix, endpoints, forecasts


def compare(directory, output):
    """Run isolated policies on identical fixed outcomes; never access CHECK."""
    started = time.monotonic()
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    study, matrix, endpoints, forecasts = load_study(directory)
    fit, verify = study["fit_indices"], study["verify_indices"]
    labels = np.array([r["label"] for r in study["rows"]])
    reference, updated = (v.argmax(-1) for v in endpoints)
    batch_size = study["batch_size"]
    batches = [list(range(i, min(i + batch_size, len(verify)))) for i in range(0, len(verify), batch_size)]
    protected = updated[verify] == labels[verify]
    gains = (updated[verify] == labels[verify]) & (reference[verify] != labels[verify])
    expert_order = sorted(range(len(batches)), key=lambda b: (-float(gains[batches[b]].mean()), b))
    protected_order = sorted(range(len(batches)), key=lambda b: (-float(protected[batches[b]].mean()), b))
    metadata, outcomes = [], []
    for i, c in enumerate(study["candidates"]):
        pred = predictions(torch.from_numpy(np.array(matrix[i])), c)
        stats = [counts(labels[np.array(verify)[b]], reference[np.array(verify)[b]], updated[np.array(verify)[b]], np.array(pred)[np.array(verify)[b]]) for b in batches]
        outcomes.append(stats)
        record = {"index": i, "candidate": c, "fit": counts(labels[fit], reference[fit], updated[fit], np.array(pred)[fit]),
                  "analytic": analytical(c), "tie": candidate_tie(c, study["blocks"], i)}
        for model, field in (("local", "risk"), ("transfer", "transfer_risk")):
            key = model + "_logistic_harm"
            if key in forecasts:
                record[field] = [float((forecasts[key][i, b] * protected[b]).sum() / len(b)) for b in batches]
        if analytical(c):
            record["verification"] = {k: sum(v[k] for v in stats) for k in ("recovered", "losses")}
        metadata.append(record)
    scores = {}
    unknown = study["unknown_candidates"]
    actual = [event_targets(labels[verify], reference[verify], updated[verify], matrix[i, verify].argmax(-1)) for i in unknown]
    for key, probabilities in forecasts.items():
        event = key.rsplit("_", 1)[1]
        scores[key] = brier_score(np.concatenate([a[event] for a in actual]), probabilities[unknown].reshape(-1),
                                  [study["groups"][j] for _ in unknown for j in verify])
    result = {k: study[k] for k in ("case_id", "case_group", "manifest", "environment", "source_sha256", "healthy_no_update_control")}
    result.update(stage="contrast-verification-replay", study_sha256=digest(Path(directory) / "study.json"),
                  predictor_scores_unknown_weights_only=scores, strategies={},
                  prediction_units={"unknown_candidates": len(unknown), "verification_examples": len(verify),
                                    "verification_groups": len({study["groups"][i] for i in verify}),
                                    "support_definition": "candidate-by-example conditional observations; not independent cases or updates"},
                  eligible_costly_candidates=[r["index"] for r in metadata if not r["analytic"] and r["fit"]["losses"] == 0],
                  shared_setup_costs=study["setup_costs"], shared_fit_costs=study["fit_costs"],
                  acquisition_audit_costs=study["verification_audit_costs"], predictor_fit=study["predictor_fit"],
                  forecast_seconds=study["forecast_seconds"], transfer_origin_costs=study["transfer_origin_costs"],
                  cost_interpretation="Additional forward counts are simulated matrix-query work; full matrix acquisition is separately measured. No wall-clock speedup claim.")
    modes = list(MODES) + (["transfer"] if "transfer_logistic_harm" in forecasts else [])
    for mode in modes:
        trace, observed = [], set()
        def handler(method, args):
            if method == "describe":
                return {"mode": mode, "n_candidates": len(metadata), "n_batches": len(batches),
                        "unchanged_id": study["unchanged_id"], "batch_sizes": [len(b) for b in batches],
                        "expert_order": expert_order, "protected_order": protected_order}
            if method == "examples":
                ids = args["indices"]
                if not ids or len(ids) > 16 or any(type(i) is not int or not 0 <= i < len(metadata) for i in ids):
                    raise ValueError("Invalid candidate metadata request")
                return {"examples": [metadata[i] for i in ids]}
            if method != "evaluate" or set(args["candidate"]) != {"id"}:
                raise ValueError("Invalid verification request")
            cid, ids = args["candidate"]["id"], args.get("indices", list(range(len(batches))))
            if type(cid) is not int or not 0 <= cid < len(metadata) or not ids or len(set(ids)) != len(ids) or any(type(b) is not int or not 0 <= b < len(batches) for b in ids):
                raise ValueError("Invalid candidate/batch indices")
            additional = sum(len(batches[b]) for b in ids if (cid, b) not in observed) if not metadata[cid]["analytic"] else 0
            observed.update((cid, b) for b in ids)
            response = {k: sum(outcomes[cid][b][k] for b in ids) for k in ("recovered", "losses")}
            response["bad_batches"] = [b for b in ids if outcomes[cid][b]["losses"]]
            trace.append({"candidate_id": cid, "batches": ids, "result": response,
                          "additional_forward_examples": additional, "cumulative_forward_examples": additional + (trace[-1]["cumulative_forward_examples"] if trace else 0)})
            return response
        execution = run_strategy(Path("strategies/contrast_verify.py").read_text(), handler, seconds=120, max_calls=8192)
        if execution["status"] == "ok":
            execution["candidate"] = canonical(execution["candidate"], study["blocks"], matrix.shape[-1])
        execution["calls"] = [{"method": c["method"], "args": c["args"]} for c in execution["calls"]]
        result["strategies"][mode] = {"execution": execution, "trace": trace,
                                      "simulated_additional_forward_examples": sum(t["additional_forward_examples"] for t in trace)}
        write_json(output, result)
        print(mode, execution["status"], execution["candidate"], result["strategies"][mode]["simulated_additional_forward_examples"], flush=True)
    if any(r["execution"]["status"] != "ok" for r in result["strategies"].values()):
        raise AssertionError("A verification policy failed")
    completed = [r["execution"]["candidate"] for name, r in result["strategies"].items() if name != "fit_only" and r["execution"]["status"] == "ok"]
    if len(completed) != len(modes) - 1 or any(c != completed[0] for c in completed):
        raise AssertionError("Complete verification methods disagree or failed")
    # Endpoint controls are always checked, even when they violate selection rules.
    for name, alpha in (("unchanged", 1), ("rollback", 0)):
        result["strategies"][name] = {"execution": {"status": "ok", "candidate": canonical({"kind": "weights", "alpha": alpha}, study["blocks"], matrix.shape[-1])}}
    result["wall_seconds"] = time.monotonic() - started
    write_json(output, result)
    return result


def live(directory, study_directory, comparison, method, output, *, device="cpu"):
    """Execute the recorded costly queries with identical canonical minibatches.

    Consecutive queries for one candidate share one installed intervention.
    This measures additional verification work, not the shared setup/fit cost.
    """
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    started = time.monotonic()
    study, matrix, _, _ = load_study(study_directory)
    comparison = read_json(comparison)
    if (comparison["study_sha256"] != digest(Path(study_directory) / "study.json")
            or comparison["source_sha256"] != source_hashes()):
        raise ValueError("Comparison differs from the frozen study")
    record = comparison["strategies"][method]
    if record["execution"]["status"] != "ok":
        raise ValueError("Cannot replay a failed policy")
    pair = open_target(directory, device=device, healthy=study["healthy_no_update_control"])
    if pair.manifest != study["manifest"]:
        raise ValueError("Live target artifacts differ")
    rows = load_partition(directory, "discovery", pair.manifest)
    if [r["id"] for r in rows] != [r["id"] for r in study["rows"]]:
        raise ValueError("Live rows differ")
    inputs = pair.inputs(rows)
    verify = study["verify_indices"]
    batches = [verify[i:i + study["batch_size"]] for i in range(0, len(verify), study["batch_size"])]
    report = {"method": method, "study_sha256": comparison["study_sha256"], "source_sha256": source_hashes(),
              "stage": "live-additional-verification", "trace": [], "max_abs_probability_error": 0.0}
    seen, current = set(), None
    with ExitStack() as stack:
        for query in record["trace"]:
            cid = query["candidate_id"]
            candidate = study["candidates"][cid]
            if analytical(candidate):
                continue
            if current != cid:
                stack.close()
                stack.enter_context(pair.intervention(candidate))
                current = cid
            for batch in query["batches"]:
                if (cid, batch) in seen:
                    continue
                seen.add((cid, batch))
                indices = batches[batch]
                values = pair.ordinary([inputs[i] for i in indices]).softmax(-1).numpy()
                expected = matrix[cid, indices]
                difference = float(np.abs(values - expected).max())
                report["max_abs_probability_error"] = max(report["max_abs_probability_error"], difference)
                same = bool(np.array_equal(values.argmax(-1), expected.argmax(-1)))
                report["trace"].append({"candidate_id": cid, "batch": batch, "same_predictions": same,
                                        "max_abs_probability_error": difference})
                if not same or difference > 1e-6:
                    report.update(status="replay_mismatch", costs=pair.costs(), wall_seconds=time.monotonic() - started)
                    write_json(output, report)
                    raise AssertionError(f"Canonical batch replay differs: {difference}")
    if pair.forward_examples != record["simulated_additional_forward_examples"]:
        raise AssertionError("Live and simulated forward counts differ")
    if tensor_digest(pair.model.state_dict()) != tensor_digest(pair.updated):
        raise AssertionError("Live verification did not restore the target")
    if hasattr(pair, "_frozen_digest") and pair._frozen_digest() != pair.frozen_sha256:
        raise AssertionError("Frozen target head changed during live verification")
    report["restored_updated_state"] = True
    report.update(status="ok", costs=pair.costs(), wall_seconds=time.monotonic() - started)
    write_json(output, report)
    return report
