"""Trusted, discovery-only evidence construction for actual head-weight repair.

Policies execute only through the existing OS sandbox. CHECK and its replay are
separate commands; a policy's selected patch is never replaced by host selection.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from . import head_repair as hr
from .cases import digest, read_json, write_json
from .runner import environment, source_hashes, load_partition
from .sandbox import run_strategy
from .targets import TargetPair, tensor_digest


HISTORICAL_ARCHIVE_SHA256 = "20cf9ce5ac3d85da7251a9161338ef22502a52ee24bfbf30c16375d6cfefc638"
MAX_CALLS, MAX_SECONDS = 512, 1800

TASK_API = """Write Python source defining investigate(api), returning exactly {'patch_id': ID}.
Use Python standard library only. No files, subprocesses, network or external packages.
The program itself observes results, chooses experiments, and selects its final patch.
All example indices below are LOCAL FIT indices. CHECK is never accessible.

api.describe() returns:
  version=1, n_fit, n_verify, feature_dimension, label_names=['nothate','hate'],
  regression_ids (reference correct / updated wrong), protected_ids (updated correct),
  unchanged_id='unchanged', baseline_fit (Score),
  budgets={'fits': R+1 if R>0 else 0, 'verifies': R+1 if R>0 else 0,
           'calls':512, 'seconds':1800}, solver (frozen numerical settings).
R is the number of FIT regressions. Every fit/verify request consumes its budget,
including duplicate requests. All RPCs consume the call budget.
The wall deadline can overshoot by one synchronous bounded solver call; actual
elapsed work, including failed calls, is recorded rather than hidden.

api.examples(indices) accepts 1..16 distinct FIT IDs and returns {'examples': [...]};
each example has index,text,label,group,functionality,reference_prediction,
updated_prediction,reference_logits,updated_logits,updated_signed_margin,feature_norm.
updated_signed_margin is (2*label-1)*(updated_logit_1-updated_logit_0).

api.evaluate({'op':'features'}, indices=[...]) accepts 1..2 distinct FIT IDs and
returns {'examples':[{'index':i,'features':[float,...]}]}: the exact fixed input to
the updated classifier.out_proj. Its dimension is feature_dimension.

api.evaluate({'op':'fit','repair_ids':[...],'protect_ids':[...]}) accepts a nonempty
subset of regression_ids and any subset (including empty) of protected_ids.
Every fit starts from ORIGINAL updated weights, never from a previous patch.
The shared solver changes only the actual classifier.out_proj weight and bias.
Repair constraints require signed margin1; selected preservation constraints require
max(1e-4,min(original signed margin,1)). The frozen bounded numerical solve uses
1000 sweeps. FP32 deployed constraint tolerance is1e-5; this never relaxes labels.
Returns patch_id (string or null if requested constraints unresolved), attempt_id,
fit (Score on ALL FIT examples), fit_loss_ids (all damaged updated-correct FIT IDs),
recovered_ids, patch_norm, deployed_primal_residual, solver diagnostics, cache_hit.
A feasible-at-limit patch is usable without an optimality claim. Missing protection
constraints can cause damage: inspect fit_loss_ids and choose subsequent experiments.
Patches are immutable; fit requests cannot use VERIFY data or choose margins/budgets.

api.evaluate({'op':'verify','patch_id':ID}) returns patch_id,fit (Score),
verification (Score on ALL development VERIFY rows),patch_norm,cache_hit.
No VERIFY texts, labels, indices or features are exposed. These observations can
guide later FIT-only experiments; they are development feedback, not final evidence.

Every Score contains integer n,recovered,regressions,gain_losses,both_correct_losses,
losses (=gain_losses+both_correct_losses),correct,prediction_changes.
The useful outcome is positive regression recovery with ZERO gain losses and ZERO
both-correct losses on independently checked examples. Do not trade damage for recovery.
You may select only an existing non-null patch_id, or 'unchanged' to abstain.
Return the chosen ID yourself. The host will not substitute a better patch or silently
convert a poor choice into abstention. A valid but damaging choice remains your result.
All cases here are previously inspected development cases, not a protected final set.
"""


def bytes_sha(value):
    return hashlib.sha256(value).hexdigest()


def arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def export_task(head_study, output, *, source_archive="artifacts/weight-repair-source.zip"):
    """Read only historical discovery inputs; never open a CHECK report/partition."""
    started = time.monotonic()
    head_study, output, source_archive = map(Path, (head_study, output, source_archive))
    study = read_json(head_study / "study.json")
    protocol = read_json(head_study / "protocol.json")
    if (study["phase"] != "complete" or study["protocol"] != protocol
            or digest(head_study / "protocol.json") != study["protocol_sha256"]
            or digest(head_study / "features.npz") != study["features_sha256"]):
        raise ValueError("Historical discovery receipt mismatch")
    if digest(source_archive) != HISTORICAL_ARCHIVE_SHA256:
        raise ValueError("Historical source archive is not the audited archive")
    with ZipFile(source_archive) as archive:
        for name, checksum in protocol["source_sha256"].items():
            if bytes_sha(archive.read(name)) != checksum:
                raise ValueError("Historical source identity mismatch: " + name)
        frozen_config = archive.read("configs/head_repair.json")
        if bytes_sha(frozen_config) != protocol["config_sha256"] or json.loads(frozen_config) != protocol["config"]:
            raise ValueError("Historical solver configuration mismatch")
    if digest(hr.__file__) != protocol["source_sha256"]["quiblet/head_repair.py"]:
        raise ValueError("Shared head solver changed from the audited source")
    hr.validate_config(protocol["config"])
    data_directory = Path(protocol["data_directory"])
    if digest(data_directory / "manifest.json") != protocol["manifest_sha256"]:
        raise ValueError("Historical data manifest changed")
    manifest = read_json(data_directory / "manifest.json")
    rows = load_partition(data_directory, "discovery", manifest)
    if [{k: v for k, v in r.items() if k != "text"} for r in rows] != study["rows"]:
        raise ValueError("Discovery row identities changed")
    raw = arrays(head_study / "features.npz")
    n = len(rows)
    features = hr.finite_array(raw["features"])
    if features.ndim != 2 or len(features) != n:
        raise ValueError("Invalid historical feature shape")
    for key in ("reference_logits", "updated_logits"):
        hr.finite_array(raw[key], shape=(n, 2))
    if not np.array_equal(raw["labels"], [r["label"] for r in rows]):
        raise ValueError("Historical labels differ from discovery data")
    fit, verify = study["fit_indices"], study["verify_indices"]
    expected = [[i for i, r in enumerate(rows) if int(bytes_sha(
        f"{protocol['split_seed']}:{r['group']}".encode()), 16) % 2 == part] for part in (0, 1)]
    if [fit, verify] != expected or not fit or not verify:
        raise ValueError("Historical FIT/VERIFY split mismatch")
    if not np.array_equal(raw["fit_indices"], fit) or not np.array_equal(raw["verify_indices"], verify):
        raise ValueError("Historical split arrays mismatch")
    hr.compare_logits(hr.head_logits(features, raw["original_weight"], raw["original_bias"]),
                      raw["updated_logits"], protocol["config"]["logit_tolerance"])
    output.mkdir(parents=True, exist_ok=False)
    safe = {f"{part}_{name}": raw[key][indices] for part, indices in (("fit", fit), ("verify", verify))
            for name, key in (("features", "features"), ("labels", "labels"),
                              ("reference", "reference_logits"), ("updated", "updated_logits"))}
    safe.update(weight=raw["original_weight"], bias=raw["original_bias"])
    assets_sha = hr.save_arrays(output / "assets.npz", safe)
    data = {"fit_rows": [rows[i] for i in fit], "verify_groups": [rows[i]["group"] for i in verify]}
    write_json(output / "data.json", data)
    result = {"version": 1, "case_id": study["case_id"], "case_group": study["case_group"],
              "healthy": protocol["healthy"], "config": protocol["config"],
              "data_directory": str(data_directory.resolve()), "manifest_sha256": protocol["manifest_sha256"],
              "updated_state_sha256": study["updated_state_sha256"], "device": protocol["device"],
              "assets_sha256": assets_sha, "data_sha256": digest(output / "data.json"),
              "operator_sha256": digest(hr.__file__), "export_source_sha256": source_hashes(),
              "origin": {"study_sha256": digest(head_study / "study.json"),
                         "protocol_sha256": study["protocol_sha256"], "features_sha256": study["features_sha256"],
                         "source_archive_sha256": digest(source_archive), "source_sha256": protocol["source_sha256"],
                         "environment": protocol["environment"], "config_sha256": protocol["config_sha256"],
                         "discovery_sha256": manifest["partition_sha256"]["discovery"]},
              "shared_acquisition": {"updated_features": study["cost_phases"]["updated_features"],
                                     "reference_endpoint": study["cost_phases"]["reference_endpoint"],
                                     "load_seconds": study["total_costs"]["load_seconds"],
                                     "interpretation": "Previously paid feature/endpoint acquisition; charge once per case or explicitly amortize, never call cached target work free."},
              "interpretation": "Previously observed development data only; no CHECK data exported.",
              "export_seconds": time.monotonic() - started}
    write_json(output / "task.json", result)
    return result


def load_task(directory):
    directory = Path(directory)
    task = read_json(directory / "task.json")
    if task["version"] != 1 or digest(hr.__file__) != task["operator_sha256"]:
        raise ValueError("Task version or shared solver changed")
    for name, field in (("assets.npz", "assets_sha256"), ("data.json", "data_sha256")):
        if digest(directory / name) != task[field]:
            raise ValueError("Changed task asset: " + name)
    hr.validate_config(task["config"])
    data, raw = read_json(directory / "data.json"), arrays(directory / "assets.npz")
    d = raw["weight"].shape[-1]
    hr.finite_array(raw["weight"], shape=(2, d)); hr.finite_array(raw["bias"], shape=(2,))
    for part in ("fit", "verify"):
        n = len(raw[part + "_labels"])
        hr.finite_array(raw[part + "_features"], shape=(n, d))
        for key in ("reference", "updated"):
            hr.finite_array(raw[f"{part}_{key}"], shape=(n, 2))
        labels = raw[part + "_labels"]
        if not n or labels.dtype.kind not in "iu" or not np.isin(labels, [0, 1]).all():
            raise ValueError("Invalid binary task labels")
        hr.compare_logits(hr.head_logits(raw[part + "_features"], raw["weight"], raw["bias"]),
                          raw[part + "_updated"], task["config"]["logit_tolerance"])
    if len(data["fit_rows"]) != len(raw["fit_labels"]) or len(data["verify_groups"]) != len(raw["verify_labels"]):
        raise ValueError("Task row/array lengths differ")
    if [r["label"] for r in data["fit_rows"]] != raw["fit_labels"].tolist():
        raise ValueError("Task FIT labels differ")
    if {r["group"] for r in data["fit_rows"]} & set(data["verify_groups"]):
        raise ValueError("FIT and VERIFY groups overlap")
    return task, data, raw


def compact_score(labels, reference, updated, proposed):
    r, u, p = (v.argmax(1) for v in (reference, updated, proposed))
    regression = (r == labels) & (u != labels)
    gain_losses = int(((r != labels) & (u == labels) & (p != labels)).sum())
    stable_losses = int(((r == labels) & (u == labels) & (p != labels)).sum())
    return {"n": len(labels), "regressions": int(regression.sum()), "recovered": int((regression & (p == labels)).sum()),
            "gain_losses": gain_losses, "both_correct_losses": stable_losses, "losses": gain_losses + stable_losses,
            "correct": int((p == labels).sum()), "prediction_changes": int((p != u).sum())}


class InvestigationTask:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.task, self.data, self.raw = load_task(directory)
        y, ref, upd = self.raw["fit_labels"], self.raw["fit_reference"].argmax(1), self.raw["fit_updated"].argmax(1)
        self.regressions = np.flatnonzero((ref == y) & (upd != y)).tolist()
        self.protected = np.flatnonzero(upd == y).tolist()
        self.limit = len(self.regressions) + 1 if self.regressions else 0
        self.costs = dict(calls=0, fit_requests=0, fits_executed=0, verify_requests=0, verifies_executed=0,
                          examples_returned=0, feature_rows_returned=0, head_examples_scored=0,
                          solver_coordinate_updates=0, numerical_fit_seconds=0.0, cached_score_seconds=0.0,
                          fit_handler_seconds_inclusive=0.0)
        self.attempts, self.fit_cache, self.verify_cache = [], {}, {}
        self.patches = {"unchanged": {"weight": self.raw["weight"].copy(), "bias": self.raw["bias"].copy(),
                                      "valid": True, "patch_norm": 0.0,
                                      "fit": self._score("fit", self.raw["fit_updated"])}}
        self.deadline = time.monotonic() + MAX_SECONDS

    def _score(self, part, values):
        return compact_score(self.raw[part + "_labels"], self.raw[part + "_reference"], self.raw[part + "_updated"], values)

    def _indices(self, indices, *, allowed=None, maximum=None, empty=False):
        if (not isinstance(indices, list) or any(type(i) is not int for i in indices)
                or len(indices) != len(set(indices)) or (not indices and not empty)
                or (maximum is not None and len(indices) > maximum)):
            raise ValueError("Invalid distinct FIT indices")
        allowed = set(range(len(self.data["fit_rows"]))) if allowed is None else set(allowed)
        if any(i not in allowed for i in indices):
            raise ValueError("Index is outside the permitted FIT cohort")
        return sorted(indices)

    def _patch(self, identifier):
        if not isinstance(identifier, str) or identifier not in self.patches or not self.patches[identifier]["valid"]:
            raise ValueError("Patch ID is unknown or numerically unresolved")
        return self.patches[identifier]

    def handle(self, method, args):
        if self.costs["calls"] >= MAX_CALLS or time.monotonic() >= self.deadline:
            raise ValueError("Investigation budget exhausted")
        self.costs["calls"] += 1
        if method == "describe" and args == {}:
            return {"version": 1, "n_fit": len(self.data["fit_rows"]), "n_verify": len(self.data["verify_groups"]),
                    "feature_dimension": self.raw["weight"].shape[1], "label_names": ["nothate", "hate"],
                    "regression_ids": self.regressions, "protected_ids": self.protected,
                    "unchanged_id": "unchanged", "baseline_fit": self.patches["unchanged"]["fit"],
                    "budgets": {"fits": self.limit, "verifies": self.limit, "calls": MAX_CALLS, "seconds": MAX_SECONDS},
                    "solver": {**self.task["config"]["solver"], **{key: self.task["config"][key] for key in
                        ("module", "repair_margin", "preservation_margin_cap", "tie_guard", "deployed_margin_tolerance")}}}
        if method == "examples" and set(args) == {"indices"}:
            indices = self._indices(args["indices"], maximum=16)
            values = []
            for i in indices:
                row, ref, upd = self.data["fit_rows"][i], self.raw["fit_reference"][i], self.raw["fit_updated"][i]
                values.append({"index": i, "text": row["text"], "label": row["label"], "group": row["group"],
                               "functionality": row.get("functionality"), "reference_prediction": int(ref.argmax()),
                               "updated_prediction": int(upd.argmax()), "reference_logits": ref.tolist(), "updated_logits": upd.tolist(),
                               "updated_signed_margin": float((2 * row["label"] - 1) * (float(upd[1]) - float(upd[0]))),
                               "feature_norm": float(np.linalg.norm(self.raw["fit_features"][i]))})
            self.costs["examples_returned"] += len(values)
            return {"examples": values}
        if method != "evaluate" or not isinstance(args, dict) or set(args) - {"candidate", "indices"}:
            raise ValueError("Forbidden task API operation")
        candidate = args.get("candidate")
        if not isinstance(candidate, dict):
            raise ValueError("Expected an operation dict")
        if candidate == {"op": "features"} and set(args) == {"candidate", "indices"}:
            indices = self._indices(args["indices"], maximum=2)
            self.costs["feature_rows_returned"] += len(indices)
            return {"examples": [{"index": i, "features": self.raw["fit_features"][i].tolist()} for i in indices]}
        if "indices" in args:
            raise ValueError("indices is supported only for FIT feature queries")
        if set(candidate) == {"op", "repair_ids", "protect_ids"} and candidate["op"] == "fit":
            return self.fit(candidate["repair_ids"], candidate["protect_ids"])
        if set(candidate) == {"op", "patch_id"} and candidate["op"] == "verify":
            return self.verify(candidate["patch_id"])
        raise ValueError("Forbidden or malformed task operation")

    def fit(self, repair_ids, protect_ids):
        repair = self._indices(repair_ids, allowed=self.regressions)
        protect = self._indices(protect_ids, allowed=self.protected, empty=True)
        if self.costs["fit_requests"] >= self.limit:
            raise ValueError("Fit request budget exhausted")
        self.costs["fit_requests"] += 1
        key = (tuple(repair), tuple(protect))
        if key in self.fit_cache:
            return {**self.fit_cache[key], "cache_hit": True}
        started = time.monotonic()
        self.costs["fits_executed"] += 1
        identifier = "p" + str(self.costs["fits_executed"])
        attempt = {"attempt_id": identifier, "repair_ids": repair, "protect_ids": protect, "status": "running"}
        self.attempts.append(attempt)
        try:
            config, raw = self.task["config"], self.raw
            x, y, w, b = raw["fit_features"], raw["fit_labels"].astype(np.int64), raw["weight"], raw["bias"]
            z = np.column_stack((x.astype(np.float64), np.ones(len(x))))
            old = np.r_[w[1].astype(np.float64) - w[0], float(b[1]) - float(b[0])]
            signed = (2 * y - 1)[:, None] * z
            m0 = signed @ old
            indices = protect + repair
            required = np.r_[np.maximum(config["tie_guard"], np.minimum(m0[protect], config["preservation_margin_cap"])),
                              np.full(len(repair), config["repair_margin"])]
            solver_start = time.monotonic()
            try:
                delta, dual, solver = hr.hildreth(signed[indices], required - m0[indices], **config["solver"])
            finally:
                self.costs["numerical_fit_seconds"] += time.monotonic() - solver_start
            self.costs["solver_coordinate_updates"] += solver["coordinate_updates"]
            new_w = (w.astype(np.float64) + np.outer([-.5, .5], delta[:-1])).astype(np.float32)
            new_b = (b.astype(np.float64) + np.array([-.5, .5]) * delta[-1]).astype(np.float32)
            score_start = time.monotonic()
            self.costs["head_examples_scored"] += len(x)
            values = hr.head_logits(x, new_w, new_b)
            score = self._score("fit", values)
            margin = (2 * y[indices] - 1) * (values[indices, 1].astype(np.float64) - values[indices, 0])
            residual = float(np.maximum(required - margin, 0).max())
            feasible = residual <= config["deployed_margin_tolerance"] and bool((values[indices].argmax(1) == y[indices]).all())
            norm = float(np.sqrt(np.sum((new_w.astype(np.float64) - w) ** 2) + np.sum((new_b.astype(np.float64) - b) ** 2)))
            self.costs["cached_score_seconds"] += time.monotonic() - score_start
            response = {"patch_id": identifier if feasible else None, "attempt_id": identifier,
                        "fit": score, "fit_loss_ids": [i for i in self.protected if values[i].argmax() != y[i]],
                        "recovered_ids": [i for i in self.regressions if values[i].argmax() == y[i]],
                        "solver": solver, "deployed_primal_residual": residual, "patch_norm": norm, "cache_hit": False}
            self.patches[identifier] = {"weight": new_w, "bias": new_b, "valid": feasible,
                                        "patch_norm": norm, "fit": score, "delta": delta, "dual": dual}
            self.fit_cache[key] = response
            attempt.update(status="feasible" if feasible else "unresolved", result=response)
            return response
        except Exception as error:
            attempt.update(status="failed", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            attempt["seconds"] = time.monotonic() - started
            self.costs["fit_handler_seconds_inclusive"] += attempt["seconds"]

    def verify(self, identifier):
        patch = self._patch(identifier)
        if self.costs["verify_requests"] >= self.limit:
            raise ValueError("Verification request budget exhausted")
        self.costs["verify_requests"] += 1
        if identifier in self.verify_cache:
            return {**self.verify_cache[identifier], "cache_hit": True}
        started = time.monotonic()
        self.costs["verifies_executed"] += 1
        self.costs["head_examples_scored"] += len(self.raw["verify_features"])
        try:
            values = hr.head_logits(self.raw["verify_features"], patch["weight"], patch["bias"])
            result = {"patch_id": identifier, "fit": patch["fit"], "verification": self._score("verify", values),
                      "patch_norm": patch["patch_norm"], "cache_hit": False}
        finally:
            self.costs["cached_score_seconds"] += time.monotonic() - started
        self.verify_cache[identifier] = result
        return result


def run(source, case, output, *, context=None):
    started = time.monotonic()
    case, output = Path(case), Path(output)
    task = InvestigationTask(case)
    output.mkdir(parents=True, exist_ok=False)
    (output / "program.py").write_text(source)
    write_json(output / "context.json", {} if context is None else context)
    protocol = {"case_directory": str(case.resolve()), "case_sha256": digest(case / "task.json"),
                "program_sha256": digest(output / "program.py"), "context_sha256": digest(output / "context.json"),
                "api_sha256": bytes_sha(TASK_API.encode()), "source_sha256": source_hashes(), "environment": environment(),
                "budgets": {"fits": task.limit, "verifies": task.limit, "calls": MAX_CALLS, "seconds": MAX_SECONDS},
                "shared_acquisition": task.task["shared_acquisition"], "interpretation": task.task["interpretation"]}
    write_json(output / "protocol.json", protocol)
    report = {"phase": "running", "protocol": protocol, "protocol_sha256": digest(output / "protocol.json"),
              "case_id": task.task["case_id"], "selected_id": None}
    write_json(output / "episode.json", report)
    try:
        result = run_strategy(source, task.handle, seconds=MAX_SECONDS, max_calls=MAX_CALLS)
        report["execution"] = result
        report["status"] = result["status"]
        if result["status"] == "ok":
            returned = result["candidate"]
            try:
                if not isinstance(returned, dict) or set(returned) != {"patch_id"}:
                    raise ValueError("Return exactly {'patch_id': ID}")
                selected = task._patch(returned["patch_id"])
                report["selected_id"] = returned["patch_id"]
                report["selected_sha256"] = hr.save_arrays(output / "selected.npz", {"weight": selected["weight"], "bias": selected["bias"]})
                report["selected_fit"] = selected["fit"]
            except (ValueError, TypeError) as error:
                report.update(status="invalid_submission", selection_error=str(error))
        if source_hashes() != protocol["source_sha256"] or digest(case / "task.json") != protocol["case_sha256"]:
            raise ValueError("Execution source or task changed during investigation")
        load_task(case)
        report["phase"] = "complete"
    except Exception as error:
        report.update(phase="failed", status="error", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        raw = {f"{identifier}/{key}": value for identifier, p in task.patches.items()
               for key, value in p.items() if isinstance(value, np.ndarray)}
        report.update(patches_sha256=hr.save_arrays(output / "patches.npz", raw),
                      patches={k: {key: value for key, value in p.items() if not isinstance(value, np.ndarray)}
                               for k, p in task.patches.items()}, attempts=task.attempts,
                      incremental_costs=task.costs, wall_seconds=time.monotonic() - started)
        write_json(output / "episode.json", report)
    return report


def load_episode(directory):
    directory = Path(directory)
    episode = read_json(directory / "episode.json")
    protocol = episode["protocol"]
    if (episode["phase"] != "complete" or episode["status"] != "ok"
            or protocol["source_sha256"] != source_hashes() or protocol["environment"] != environment()
            or protocol["api_sha256"] != bytes_sha(TASK_API.encode())):
        raise ValueError("Episode failed or execution source/dependencies changed")
    for filename, checksum in (("program.py", protocol["program_sha256"]), ("context.json", protocol["context_sha256"]),
                               ("protocol.json", episode["protocol_sha256"]), ("selected.npz", episode["selected_sha256"]),
                               ("patches.npz", episode["patches_sha256"])):
        if digest(directory / filename) != checksum:
            raise ValueError("Episode artifact changed: " + filename)
    if read_json(directory / "protocol.json") != protocol:
        raise ValueError("Episode protocol changed")
    identifier = episode["selected_id"]
    if episode["execution"]["candidate"] != {"patch_id": identifier} or not episode["patches"][identifier]["valid"]:
        raise ValueError("Host-selected or invalid patch")
    case = Path(protocol["case_directory"])
    if digest(case / "task.json") != protocol["case_sha256"]:
        raise ValueError("Task identity changed")
    task, data, raw = load_task(case)
    selected, patches = arrays(directory / "selected.npz"), arrays(directory / "patches.npz")
    for key in ("weight", "bias"):
        if not np.array_equal(selected[key], patches[f"{identifier}/{key}"]):
            raise ValueError("Selected patch differs from the policy's immutable patch")
        hr.finite_array(selected[key], shape=raw[key].shape)
    return episode, task, data, raw, selected


def check_episode(episode, output, *, device="cpu", replay_report=None):
    """Fresh target execution of exactly the selected patch; never fit or select."""
    started = time.monotonic()
    episode, output = Path(episode), Path(output)
    raw_path = output.with_suffix(".npz")
    if output.exists() or raw_path.exists():
        raise FileExistsError("Preserve previous check outputs")
    run_report, task, data, raw, selected = load_episode(episode)
    if device != task["device"] or digest(Path(task["data_directory"]) / "manifest.json") != task["manifest_sha256"]:
        raise ValueError("Target device or manifest differs from acquisition")
    previous = None
    if replay_report is None:
        registration = episode / "check-registration.json"
        if registration.exists():
            raise FileExistsError("CHECK already requested; use explicit replay")
        write_json(registration, {"episode_sha256": digest(episode / "episode.json"), "output": str(output.resolve())})
    else:
        previous = read_json(replay_report)
        receipt = read_json(episode / "check-receipt.json")
        if (receipt["report_sha256"] != digest(replay_report) or previous["phase"] != "complete"
                or previous["episode_sha256"] != digest(episode / "episode.json")
                or digest(previous["raw_file"]) != previous["raw_sha256"]):
            raise ValueError("Original check identity changed")
    report = {"phase": "registered", "stage": "replay" if previous else "check",
              "episode_sha256": digest(episode / "episode.json"), "selected_id": run_report["selected_id"],
              "source_sha256": source_hashes(), "environment": environment(), "device": device,
              "interpretation": task["interpretation"], "cost_phases": {}}
    write_json(output, report)
    pair, counter, observed = None, None, {}
    try:
        pair = TargetPair(task["data_directory"], device=device, healthy=task["healthy"])
        counter = hr.count_forwards(pair)
        if tensor_digest(pair.updated) != task["updated_state_sha256"]:
            raise ValueError("Target checkpoint identity changed")
        module = hr.head(pair)
        if (not np.array_equal(module.weight.detach().cpu().numpy(), raw["weight"])
                or not np.array_equal(module.bias.detach().cpu().numpy(), raw["bias"])):
            raise ValueError("Original head differs from feature acquisition")
        rows = load_partition(task["data_directory"], "check", pair.manifest)
        groups = {r["group"] for r in data["fit_rows"]} | set(data["verify_groups"])
        if groups & {r["group"] for r in rows}:
            raise ValueError("CHECK groups overlap discovery")
        inputs = pair.inputs(rows)
        labels = np.array([r["label"] for r in rows])
        w, b = selected["weight"], selected["bias"]
        before = hr.model_costs(pair)
        features, updated = hr.extract_features(pair, inputs)
        observed.update(features=features, updated_logits=updated, labels=labels)
        report["cost_phases"]["updated_features"] = hr.cost_difference(pair, before)
        report["original_head_reconstruction"] = hr.compare_logits(hr.head_logits(features, raw["weight"], raw["bias"]),
                                                                     updated, task["config"]["logit_tolerance"])
        before = hr.model_costs(pair)
        with pair.intervention({"kind": "weights", "alpha": 0}):
            reference = pair.ordinary(inputs).numpy()
        observed["reference_logits"] = reference
        report["cost_phases"]["reference_endpoint"] = hr.cost_difference(pair, before)
        before = hr.model_costs(pair)
        report["reset_verification"] = hr.verify_reset(pair, inputs[:8], w, b, task["config"]["logit_tolerance"])
        report["cost_phases"]["reset_controls"] = hr.cost_difference(pair, before)
        before = hr.model_costs(pair)
        with hr.head_patch(pair, w, b):
            proposed = pair.ordinary(inputs).numpy()
        observed["selected_logits"] = proposed
        report["cost_phases"]["selected_live"] = hr.cost_difference(pair, before)
        report["live_comparison"] = hr.compare_logits(proposed, hr.head_logits(features, w, b), task["config"]["logit_tolerance"])
        report.update(rows=[{k: v for k, v in row.items() if k != "text"} for row in rows], tokenization=pair.tokenization,
                      scores={"unchanged": hr.score(labels, reference, updated, updated, False),
                              "rollback": hr.score(labels, reference, updated, reference, not task["healthy"]),
                              "selected": hr.score(labels, reference, updated, proposed, run_report["selected_id"] != "unchanged")})
        if tensor_digest(pair.model.state_dict()) != task["updated_state_sha256"]:
            raise AssertionError("CHECK leaked target state")
        if previous:
            old = arrays(previous["raw_file"])
            if set(old) != set(observed) or any(old[k].shape != observed[k].shape for k in old):
                raise ValueError("Replay shape/identity mismatch")
            report["replay_exact"] = all(np.array_equal(old[k], observed[k]) for k in old)
            report["replay_logits"] = {k: hr.compare_logits(observed[k], old[k], task["config"]["logit_tolerance"])
                                       for k in ("reference_logits", "updated_logits", "selected_logits")}
            if report["scores"] != previous["scores"] or report["rows"] != previous["rows"]:
                raise AssertionError("Replay outcomes differ")
        if source_hashes() != report["source_sha256"]:
            raise ValueError("Execution source changed during CHECK")
        report["phase"] = "complete"
    except Exception as error:
        report.update(phase="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report.update(raw_file=str(raw_path.resolve()), raw_sha256=hr.save_arrays(raw_path, observed),
                      wall_seconds=time.monotonic() - started)
        if pair is not None:
            report["total_costs"] = hr.model_costs(pair)
        if counter is not None:
            counter.remove()
        write_json(output, report)
    if previous is None:
        write_json(episode / "check-receipt.json", {"report_sha256": digest(output), "raw_sha256": digest(raw_path)})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    export = subs.add_parser("export")
    export.add_argument("--head-study", required=True)
    export.add_argument("--source-archive", default="artifacts/weight-repair-source.zip")
    export.add_argument("--output", required=True)
    execute = subs.add_parser("run")
    execute.add_argument("--source", required=True)
    execute.add_argument("--case", required=True)
    execute.add_argument("--context")
    execute.add_argument("--output", required=True)
    for name in ("check", "replay"):
        command = subs.add_parser(name)
        command.add_argument("--episode", required=True)
        command.add_argument("--output", required=True)
        command.add_argument("--device", choices=("cpu", "mps"), default="cpu")
        if name == "replay":
            command.add_argument("--report", required=True)
    args = parser.parse_args()
    if args.command == "export":
        result = export_task(args.head_study, args.output, source_archive=args.source_archive)
    elif args.command == "run":
        result = run(Path(args.source).read_text(), args.case, args.output,
                     context=read_json(args.context) if args.context else None)
    else:
        result = check_episode(args.episode, args.output, device=args.device, replay_report=getattr(args, "report", None))
    print(json.dumps({k: result[k] for k in ("phase", "status", "case_id", "selected_id") if k in result}))


if __name__ == "__main__":
    main()
