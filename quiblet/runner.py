"""Discovery-only strategy execution; independent checking is a separate command."""

import hashlib
import importlib.metadata
import json
import resource
import time
from pathlib import Path

import torch

from .cases import digest, read_json, write_json
from .checking import score_case
from .sandbox import run_strategy
from .targets import open_target, is_unchanged, validate_candidate


def predictions(values, candidate=None):
    if candidate is not None and candidate["kind"] == "threshold":
        normalized = values.double()
        positive = normalized[:, 1] / normalized.sum(-1)
        return (positive > candidate["threshold"]).long().tolist()
    return values.argmax(-1).tolist()


def intervened(pair, candidate):
    return not is_unchanged(candidate, pair.blocks) and (not pair.healthy or candidate["kind"] in {"threshold", "ensemble", "gate"})


def environment():
    return {name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "numpy", "safetensors", "pillow", "torchvision")}


def source_hashes():
    return {str(p): digest(p) for directory in ("quiblet", "strategies")
            for p in sorted(Path(directory).glob("*.py"))}


def load_partition(directory, name, manifest):
    path = Path(directory) / f"{name}.json"
    if digest(path) != manifest["partition_sha256"][name]:
        raise ValueError("Partition changed after preparation")
    return read_json(path)


def score_rows(rows, reference, updated, candidate, *, intervened, intervention=None):
    labels = [row["label"] for row in rows]
    ref, new, pred = predictions(reference), predictions(updated), predictions(candidate, intervention)
    result = score_case(labels, ref, new, pred, intervened=intervened)
    result["by_round"] = {}
    for group in sorted({row["round"] for row in rows}):
        indices = [i for i, row in enumerate(rows) if row["round"] == group]
        result["by_round"][group] = score_case(
            *[[values[i] for i in indices] for values in (labels, ref, new, pred)],
            intervened=intervened)
    result["by_class"] = {}
    for label in sorted(set(labels)):
        indices = [i for i, value in enumerate(labels) if value == label]
        result["by_class"][str(label)] = score_case(
            *[[values[i] for i in indices] for values in (labels, ref, new, pred)], intervened=intervened)
    return result


def compare(directory, output, *, device="cpu", healthy=False, strategies=None):
    started = time.monotonic()
    output = Path(output)
    if output.exists():
        raise FileExistsError("Use a new output path; preserve previous comparisons")
    pair = open_target(directory, device=device, healthy=healthy)
    rows = load_partition(directory, "discovery", pair.manifest)
    inputs = pair.inputs(rows)
    reset = pair.verify_reset(inputs[:8])
    endpoints = tuple(pair.predict({"kind": "weights", "alpha": a}, inputs) for a in (0, 1))
    ref, new = endpoints
    setup_costs = pair.costs()
    report = {"case_id": pair.config["case_id"], "case_group": pair.config["case_group"],
              "healthy_no_update_control": healthy, "stage": "discovery",
              "manifest": pair.manifest, "environment": environment(), "source_sha256": source_hashes(),
              "reset_verification": reset, "setup_costs": setup_costs,
              "tokenization": pair.tokenization, "strategies": {},
              "discovery_endpoints": {"ids": [r["id"] for r in rows],
                                      "reference": ref.tolist(), "updated": new.tolist()}}
    write_json(output, report)  # Freeze inputs/method source identities before execution.
    names = strategies or pair.config["strategies"]
    for name in names:
        source = Path("strategies", name + ".py")
        if name not in pair.config["strategies"]:
            raise ValueError("Strategy not declared in the case config")
        trace = []
        costs_before = pair.costs()
        logical_examples = 0
        deadline = time.monotonic() + pair.execution["seconds_per_strategy"]
        cache = {}

        def indices_for(value):
            if value is None:
                return list(range(len(rows)))
            if (not isinstance(value, list) or not value or len(set(value)) != len(value)
                    or any(type(i) is not int or not 0 <= i < len(rows) for i in value)):
                raise ValueError("Invalid discovery example indices")
            return value

        def handler(method, args):
            nonlocal logical_examples
            if time.monotonic() >= deadline:
                raise TimeoutError("Investigation deadline reached")
            if method == "describe":
                return {"blocks": pair.blocks, "n_examples": len(rows),
                        "reference": score_case([r["label"] for r in rows], predictions(ref),
                                                predictions(new), predictions(ref)),
                        "updated": score_case([r["label"] for r in rows], predictions(ref),
                                              predictions(new), predictions(new), intervened=False),
                        "coefficient_bounds": [-2, 2], "label_names": pair.label_names,
                        "observation_page_size": pair.observation_page_size,
                        "note": "Only discovery examples are accessible. No checker feedback is returned."}
            indices = indices_for(args.get("indices"))
            if method == "examples":
                if len(indices) > 16:
                    raise ValueError("Request at most 16 discovery examples")
                return {"examples": [{**rows[i],
                                       **({"source_index": rows[i]["index"]} if "index" in rows[i] else {}),
                                       "index": i} for i in indices]}
            if method != "evaluate":
                raise ValueError("Unknown observation method")
            candidate = validate_candidate(args["candidate"], pair.blocks, len(pair.label_names))
            logical_examples += len(indices) * (2 if candidate["kind"] in {"ensemble", "gate"} else 1)
            if logical_examples > pair.execution["max_target_examples"]:
                raise ValueError("Target-example budget exceeded")
            begin = time.monotonic()
            before = pair.forward_examples
            selected_inputs = [inputs[i] for i in indices]
            selected_rows = [rows[i] for i in indices]
            selected_endpoints = tuple(x[indices] for x in endpoints)
            key = json.dumps([candidate, indices], sort_keys=True)
            cached = key in cache
            if cached:
                values = cache[key]
            elif candidate["kind"] == "weights" and not candidate["blocks"] and candidate["alpha"] in (0, 1):
                values = selected_endpoints[int(candidate["alpha"])]
                cached = True
            else:
                values = pair.predict(candidate, selected_inputs, endpoints=selected_endpoints, deadline=deadline)
            cache[key] = values
            score = score_case([r["label"] for r in selected_rows],
                               predictions(selected_endpoints[0]), predictions(selected_endpoints[1]),
                               predictions(values, candidate), intervened=intervened(pair, candidate))
            score["indices"] = indices
            score["predictions"] = predictions(values, candidate)
            score["observation_page_size"] = pair.observation_page_size
            if len(indices) <= pair.observation_page_size:
                score["probabilities"] = values.tolist()
                score["labels"] = [r["label"] for r in selected_rows]
                score["groups"] = [r["group"] for r in selected_rows]
                score["reference_predictions"] = predictions(selected_endpoints[0])
                score["updated_predictions"] = predictions(selected_endpoints[1])
                score["reference_confidence"] = selected_endpoints[0].max(-1).values.tolist()
                score["updated_confidence"] = selected_endpoints[1].max(-1).values.tolist()
            cost = {"seconds": time.monotonic() - begin, "cache_hit": cached,
                    "physical_forward_examples": pair.forward_examples - before,
                    "logical_deployment_examples": len(indices) * (2 if candidate["kind"] in {"ensemble", "gate"} else 1)}
            trace.append({"candidate": candidate, "indices": indices, "score": score, "cost": cost})
            return score

        print(f"Running {name} on {len(rows)} discovery examples", flush=True)
        result = run_strategy(source.read_text(), handler,
                              seconds=pair.execution["seconds_per_strategy"],
                              max_calls=pair.execution["max_calls"])
        if result["status"] == "ok":
            try:
                result["candidate"] = validate_candidate(result["candidate"], pair.blocks, len(pair.label_names))
            except ValueError as error:
                result.update(status="invalid_submission", candidate=None, error=str(error))
        # Record costs and failures without translating failure into successful abstention.
        after = pair.costs()
        method_costs = {key: after[key] - costs_before[key] for key in
                        ("forward_seconds", "intervention_seconds", "forward_examples", "padded_tokens")}
        method_costs["logical_deployment_examples"] = logical_examples
        result["calls"] = [{"method": c["method"], "args": c["args"]} for c in result["calls"]]
        report["strategies"][name] = {"program_sha256": digest(source), "execution": result,
                                      "costs": method_costs, "trace": trace}
        report["total_costs"] = pair.costs()
        report["wall_seconds"] = time.monotonic() - started
        report["peak_process_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        write_json(output, report)
        print(f"{name}: {result['status']}; submission={result['candidate']}; "
              f"{method_costs['forward_examples']} target examples", flush=True)
    return report


def check(directory, submission, output, *, device="cpu"):
    started = time.monotonic()
    output = Path(output)
    if output.exists():
        raise FileExistsError("Use a new check output path")
    chosen = read_json(submission)
    if source_hashes() != chosen["source_sha256"] or environment() != chosen["environment"]:
        raise ValueError("Execution/scoring source or dependencies changed after strategy selection")
    manifest = read_json(Path(directory) / "manifest.json")
    if chosen["manifest"] != manifest:
        raise ValueError("Submission and current artifact manifest differ")
    pair = open_target(directory, device=device, healthy=chosen["healthy_no_update_control"])
    rows = load_partition(directory, "check", manifest)
    discovery = load_partition(directory, "discovery", manifest)
    if {r["group"] for r in rows} & {r["group"] for r in discovery}:
        raise ValueError("Discovery/check groups overlap")
    inputs = pair.inputs(rows)
    endpoints = tuple(pair.predict({"kind": "weights", "alpha": a}, inputs) for a in (0, 1))
    report = {"stage": "independent-development-check", "submission_sha256": digest(submission),
              "case_id": chosen["case_id"], "case_group": chosen["case_group"],
              "healthy_no_update_control": pair.healthy, "environment": environment(),
              "source_sha256": source_hashes(), "rows": [{k: v for k, v in r.items() if k != "text"} for r in rows],
              "endpoints": [x.tolist() for x in endpoints], "strategies": {},
              "tokenization": pair.tokenization, "manifest": manifest,
              "interpretation": "Finite retained-component development population; no reserved final evaluation."}
    cache = {}
    for name, record in chosen["strategies"].items():
        execution = record["execution"]
        if execution["status"] != "ok":
            report["strategies"][name] = {"status": "failed_investigation", "reason": execution.get("error")}
            continue
        candidate = validate_candidate(execution["candidate"], pair.blocks, len(pair.label_names))
        key = json.dumps(candidate, sort_keys=True)
        before = pair.forward_examples
        if key in cache:
            values = cache[key]
        elif candidate["kind"] == "weights" and not candidate["blocks"] and candidate["alpha"] in (0, 1):
            values = endpoints[int(candidate["alpha"])]
        else:
            values = pair.predict(candidate, inputs, endpoints=endpoints)
        cache[key] = values
        score = score_rows(rows, *endpoints, values,
                           intervened=intervened(pair, candidate), intervention=candidate)
        report["strategies"][name] = {"status": "checked", "candidate": candidate, "score": score,
                                      "probabilities": values.tolist(),
                                      "predictions": predictions(values, candidate),
                                      "check_forward_examples": pair.forward_examples - before,
                                      "deployment_parameter_copies": 2 if candidate["kind"] in {"ensemble", "gate"} else 1}
        if candidate["kind"] == "gate":
            report["strategies"][name]["deployment_reference_fraction"] = float(
                (endpoints[1].max(-1).values.double() <= candidate["max_updated_confidence"]).double().mean())
        print(f"{name}: recovered={score['cohorts']['regression']['candidate_correct']}, "
              f"gain losses={score['gain_losses']}, stable losses={score['both_correct_losses']}, "
              f"observed Pareto={score['observed_pareto_improvement']}", flush=True)
    report["costs"] = pair.costs()
    report["wall_seconds"] = time.monotonic() - started
    write_json(output, report)
    return report


def replay(directory, checked, *, device="cpu", method="block_search"):
    """A fresh process replays the recorded operation against pinned checkpoints."""
    previous = read_json(checked)
    pair = open_target(directory, device=device, healthy=previous["healthy_no_update_control"])
    if (pair.manifest != previous["manifest"] or environment() != previous["environment"]
            or source_hashes() != previous["source_sha256"]):
        raise ValueError("Replay artifacts or dependency versions differ")
    rows = load_partition(directory, "check", pair.manifest)
    if [r["id"] for r in rows] != [r["id"] for r in previous["rows"]]:
        raise ValueError("Replay examples differ")
    record = previous["strategies"][method]
    if record["status"] != "checked":
        raise ValueError("Cannot replay an unchecked submission")
    values = pair.predict(record["candidate"], pair.inputs(rows))
    expected = torch.tensor(record["probabilities"], dtype=values.dtype)
    difference = (values - expected).abs().max().item()
    if difference > 1e-6 or predictions(values, record["candidate"]) != record["predictions"]:
        raise AssertionError(f"Replay mismatch: {difference}")
    return {"method": method, "max_abs_probability_error": difference, "same_predictions": True,
            "check_sha256": digest(checked), "costs": pair.costs()}
