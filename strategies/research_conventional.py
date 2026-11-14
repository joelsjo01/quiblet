"""Conventional full-development repair with the same visible pool as research.

Two full-protection numerical policies and group-balanced logistic refits form
one finite portfolio. No CHECK information or private host API is used. Every
candidate is evaluated after actual FP32 weight conversion. The final policy
requires zero development losses, maximizes recovered update regressions, then
minimizes parameter-change norm and stable candidate index. Empty means abstain.
"""

import json
from pathlib import Path
import time

import numpy as np
import torch
from safetensors.torch import save_file

from evidence_selection import default_config, search_evidence
from balanced_head import fit_balanced_heads


def _serial(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, dict): return {key: _serial(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)): return [_serial(item) for item in value]
    return value


def _write(path, value):
    Path(path).write_text(json.dumps(_serial(value), allow_nan=False, indent=2) + "\n")


def investigate(case_dir, output_dir):
    started = time.monotonic()
    torch.set_num_threads(4)
    case_dir, output_dir = Path(case_dir), Path(output_dir)
    info = json.loads((case_dir / "case.json").read_text())
    with np.load(case_dir / "assets.npz", allow_pickle=False) as saved:
        assets = {key: saved[key] for key in saved.files}
    rows = [row for part in ("fit", "verify") for row in json.loads((case_dir / (part + ".json")).read_text())]
    x, y, reference, updated = [np.concatenate([assets[part + "_" + key] for part in ("fit", "verify")])
                                for key in ("features", "labels", "reference", "updated")]
    weight, bias = assets["weight"], assets["bias"]
    if len(rows) != len(y) or [row["label"] for row in rows] != y.tolist():
        raise ValueError("Development rows/labels differ from cached evidence")
    regression = (reference.argmax(1) == y) & (updated.argmax(1) != y)
    protected = updated.argmax(1) == y
    repairs = np.flatnonzero(regression).tolist()
    protect_ids = np.flatnonzero(protected).tolist()
    categories = [str(row.get("functionality", row["label"])) for row in rows]
    groups = {group: [i for i in repairs if categories[i] == group] for group in sorted(set(categories))}
    groups = {key: ids for key, ids in groups.items() if ids}
    x_t = torch.from_numpy(x.astype(np.float32, copy=False))
    def logits(w, b):
        return torch.nn.functional.linear(x_t, torch.from_numpy(np.ascontiguousarray(w)),
                                           torch.from_numpy(np.ascontiguousarray(b))).numpy()
    original_values = logits(weight, bias)
    if not np.allclose(original_values, updated, atol=1e-5, rtol=1e-5) or not np.array_equal(original_values.argmax(1), updated.argmax(1)):
        raise ValueError("Original cached head does not reproduce supplied endpoint")
    config = default_config()
    config["methods"] = ["full_capped", "full_guard"]
    base = np.r_[weight[1].astype(np.float64) - weight[0], float(bias[1]) - float(bias[0])]
    signed = (2 * y.astype(np.float64) - 1)[:, None] * np.column_stack((x.astype(np.float64), np.ones(len(x))))
    scoring_seconds = 0.
    head_example_scores = len(y)
    candidates = []
    deployed = []

    def add(method, w, b, details, requirements=None):
        nonlocal scoring_seconds, head_example_scores
        start = time.monotonic()
        w, b = np.asarray(w, dtype=np.float32), np.asarray(b, dtype=np.float32)
        values = logits(w, b)
        head_example_scores += len(y)
        prediction = values.argmax(1)
        recovered = int((regression & (prediction == y)).sum())
        losses = int((protected & (prediction != y)).sum())
        residual, feasible = 0., True
        if requirements is not None:
            ids, needed = requirements
            margins = (2 * y - 1) * (values[:, 1].astype(np.float64) - values[:, 0])
            residual = float(np.maximum(np.asarray(needed) - margins[ids], 0).max(initial=0))
            feasible = residual <= config["deployed_margin_tolerance"] and bool((prediction[ids] == y[ids]).all())
        norm = float(np.sqrt(np.square(w.astype(np.float64) - weight).sum() + np.square(b.astype(np.float64) - bias).sum()))
        candidates.append({"id": len(candidates), "method": method, "recovered": recovered,
                           "losses": losses, "correct": int((prediction == y).sum()),
                           "patch_norm": norm, "deployed_feasible": bool(feasible),
                           "deployed_primal_residual": residual, "details": details})
        deployed.append((w, b))
        scoring_seconds += time.monotonic() - start

    add("unchanged", weight, bias, {})
    def observe(candidate):
        with (output_dir / "numerical-attempts.jsonl").open("a") as stream:
            stream.write(json.dumps(_serial(candidate), allow_nan=False) + "\n")
        if candidate["id"] % 10 == 0:
            print("conventional", candidate["id"], candidate["method"], candidate["status"], flush=True)
    numerical = search_evidence(signed, base, repairs, protect_ids, correction_groups=groups,
                                config=config, on_candidate=observe)
    for item in numerical["candidates"]:
        if item["delta"] is None: continue
        delta = item["delta"]
        w = (weight.astype(np.float64) + np.outer([-.5, .5], delta[:-1])).astype(np.float32)
        b = (bias.astype(np.float64) + np.array([-.5, .5]) * delta[-1]).astype(np.float32)
        add(item["method"], w, b, {"numerical_id": item["id"], "solver": item["solver"]},
            (item["constraint_ids"], item["required_margins"]))
    balanced = fit_balanced_heads(x, y, weight, bias, categories, penalties=("l1", "l2"),
                                  max_iter=10000, tol=1e-6, seed=1729) if repairs else {
                                      "candidates": [], "attempts": [], "costs": {}}
    for item in balanced["candidates"]:
        add("balanced_head", item["weight"], item["bias"],
            {"balanced_attempt_id": item["attempt_id"], **item["metadata"]})
    eligible = [c for c in candidates if c["deployed_feasible"] and c["losses"] == 0 and c["recovered"] > 0]
    selected = min(eligible, key=lambda c: (-c["recovered"], c["patch_norm"], c["id"]))["id"] if eligible else 0
    selected_weight, selected_bias = deployed[selected]
    patch = {}
    for name, value, original in (("classifier.out_proj.weight", selected_weight, weight),
                                   ("classifier.out_proj.bias", selected_bias, bias)):
        if not np.array_equal(value, original): patch[name] = torch.from_numpy(value.copy())
    save_file(patch, str(output_dir / "patch.safetensors"))
    _write(output_dir / "numerical.json", numerical)
    _write(output_dir / "balanced.json", balanced)
    _write(output_dir / "conventional.json", {"case_id": info["case_id"], "selected": selected,
           "candidates": candidates, "regressions": len(repairs), "protected": len(protect_ids),
           "fit_rows": len(assets["fit_labels"]), "verify_rows": len(assets["verify_labels"]),
           "pool": "All visible FIT+VERIFY development rows; CHECK inaccessible",
           "solver_config": config, "numerical_uncertainty": numerical["solver_uncertain"],
           "costs": {"wall_seconds": time.monotonic() - started, "head_example_scores": head_example_scores,
                     "scoring_seconds": scoring_seconds, "numerical": numerical["costs"],
                     "balanced": balanced["costs"], "shared_acquisition": info["shared_acquisition"],
                     "interpretation": "Cached arithmetic; no full target forwards here. Host deployment/checking and acquisition are additional. Nested timers overlap."}})
    return "patch.safetensors"
