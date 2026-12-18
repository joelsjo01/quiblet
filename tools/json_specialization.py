"""Register, qualify and measure one natural training update. Never optimize weights."""
import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile
import time

from quiblet import causal_case, causal_evaluation, causal_lab, investigator
from quiblet.cases import digest, publish_json, read_json
from quiblet.learning import batches, cases, comparison, plan, study
from quiblet.learning.assessment import endpoint_checks
from quiblet.team_investigator import ROOT, _sources
from tools import fetch_specialization, reading_guard, repair_actions

CONFIG = ROOT / "configs/investigator_bonsai_from_scratch.json"
PINS = fetch_specialization.MANIFEST
LABELS = dict(id="train-json", kind="natural", lineage="smollm2-360m-instruct",
              mechanism="agent-subroutine-specialization", family="smollm2")
JSON_SIZES = dict(qualification=128, fit=28, verify=28, check=128, train=128)
READING_SIZES = dict(qualification=80, fit=32, verify=32, check=80, train=80)
CONTRACT = {"alpha": .05, "behaviors": {
    "tool_json": dict(role="gain", min_change=.10, min_updated_accuracy=.70,
                      min_gain_retention=.70, max_loss=.25, min_recovery=0),
    "record_copy": dict(role="regression", min_change=.10, min_recovery=.30, max_loss=0,
                        min_updated_accuracy=0, min_gain_retention=0),
    "year_reading": dict(role="guard", min_change=0, min_recovery=0, min_updated_accuracy=0,
                         min_gain_retention=0, max_loss=.15),
}}
STABLE_LIMIT = .05
MAX_TOKENS = 96
FRACTIONS = (.25, .50, .75)

# Fixed from disjoint discovery payloads before qualification or private grading.
# Keep this demonstration independent of the public grid's selected fraction.
MIDPOINT = '''from pathlib import Path
from lab import ResearchCase
from safetensors.torch import save_file
import torch

def investigate(case_dir, output_dir):
    case = ResearchCase(case_dir)
    weights = {}
    for key in case.indices["updated"]:
        updated = case.weight(key, "updated").float()
        reference = case.weight(key, "reference").float()
        weights[key] = torch.lerp(updated, reference, 0.5).half()
    path = Path(output_dir) / "blend.safetensors"
    save_file(weights, path)
    return str(path)
'''


def teaching_plan():
    actions = [{"action": "scores", "view": view, "limit": 2} for view in ("losses", "gains")]
    actions.extend([{"action": "write", "path": "blend.py", "content": MIDPOINT},
                    {"action": "test", "strategy": "blend.py"},
                    {"action": "finish", "test": 0}])
    return {"version": 1, "model": str(investigator.BONSAI_DIRECTORY), "config": str(CONFIG),
            "cases": "registry.json", "wall_seconds": 7200, "max_turns": 12,
            "jobs": [{"id": "midpoint", "kind": "teach", "case": LABELS["id"],
                      "teacher": {"provider": "scripted", "actions": actions}}]}


def build(squad):
    parts = repair_actions.paired_tasks(JSON_SIZES)
    reading = reading_guard.year_rows(squad, READING_SIZES)
    for name in parts:
        # Keep the long passages together for the target's four-row batches.
        parts[name].extend(reading[name])
    # Validate all five partitions together before spending any inference time.
    panel = parts.pop("train")
    suite = {"version": 1, "contract": CONTRACT, "parts": parts}
    causal_evaluation.validate_suite({**suite, "parts": {**parts, "check": parts["check"] + panel}})
    rows = [r for part in parts.values() for r in part] + panel
    if len({r["family"] for r in rows}) != len(rows):
        raise ValueError("This study requires a distinct family per question")
    return suite, panel


def _inputs(models):
    result = {}
    for role, pin in read_json(PINS).items():
        directory = models / pin["source"].split("/")[-1]
        fetch_specialization.verify_checkpoint(directory, pin)
        result[role] = str(directory.resolve())
    return result


def _check_rendering(models, rows):
    from transformers import AutoTokenizer

    encoders = [AutoTokenizer.from_pretrained(models[k], local_files_only=True) for k in ("original", "updated")]
    seen = set()
    for row in rows:
        encoded = [tuple(t.apply_chat_template([{"role": "user", "content": row["prompt"]}],
                         tokenize=True, add_generation_prompt=True, return_dict=False,
                         date_string=causal_lab.CHAT_TEMPLATE_DATE)) for t in encoders]
        if not encoded[0] or encoded[0] != encoded[1] or encoded[0] in seen:
            raise ValueError("Inconsistent or repeated rendered question")
        seen.add(encoded[0])
        answer = row["check"]["answer"]
        target = json.dumps(answer) if isinstance(answer, dict) else answer
        if any(len(t.encode(target, add_special_tokens=False)) >= MAX_TOKENS for t in encoders):
            raise ValueError("Canonical output and EOS must fit the declared budget")


def _version():
    files = [Path(__file__), Path(repair_actions.__file__), Path(reading_guard.__file__),
             Path(fetch_specialization.__file__), CONFIG, PINS,
             ROOT / "requirements.lock", ROOT / "requirements-inspect.lock", ROOT / "requirements-mlx.lock"]
    return {**_sources(), **{str(p.resolve().relative_to(ROOT)): digest(p) for p in files}}


def register(output, models, squad):
    start = time.monotonic()
    if output.exists():
        raise FileExistsError(output)
    sources = _version()
    checkpoints = _inputs(models)
    suite, panel = build(squad)
    _check_rendering(checkpoints, [r for part in suite["parts"].values() for r in part] + panel)
    investigator.verify_model(investigator.BONSAI_DIRECTORY, read_json(CONFIG)["models"]["qwen"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "registered"
        for name, data in (("suite", suite), ("train", panel), ("teach", teaching_plan())):
            publish_json(stage / f"{name}.json", data)
        manifest = {"version": 1, "labels": {**LABELS, "split": "train"}, "models": checkpoints,
                    "max_stable_damage": STABLE_LIMIT, "max_new_tokens": MAX_TOKENS,
                    "reference_fractions": list(FRACTIONS), "sources": sources,
                    "inputs": {p.name: digest(p) for p in stage.iterdir()},
                    "preparation_seconds": time.monotonic() - start}
        publish_json(stage / "registration.json", manifest)
        stage.rename(output)
    return manifest


def _diagnose(rows, baselines):
    """Distinguish type coercion from invalid JSON and unrelated content errors."""
    from quiblet.causal_answers import _json, correct

    counts = {}
    for row in rows:
        if row["behavior"] not in ("record_copy", "tool_json"):
            continue
        key = row["source"]["dataset"] + "/" + row["behavior"]
        for role, answers in baselines.items():
            answer = answers[row["id"]]
            expected = row["check"]["answer"]
            if correct(row["check"], answer):
                reason = "correct"
            else:
                converted = {**expected, "offset": int(expected["offset"]), "limit": int(expected["limit"])}
                if row["behavior"] == "record_copy" and correct({"kind": "json", "answer": converted}, answer):
                    reason = "both_strings_to_numbers"
                else:
                    try:
                        _json(answer)
                        reason = "other_wrong_object"
                    except ValueError:
                        reason = "invalid_json"
            counts.setdefault(key, {}).setdefault(role, Counter())[reason] += 1
    return counts


def _run(output, registration):
    """Execute the registered steps once. A failed qualification is a recorded result."""
    models = registration["models"]
    root = output / "cases"
    causal_case.prepare(models["original"], models["updated"], output / "suite.json", root,
                        case_group="pair", max_new_tokens=MAX_TOKENS)
    statuses = {}
    for name in ("update", "healthy"):
        print("Qualifying", name, flush=True)
        record = causal_case.qualify_case(root / name / "private.json")
        statuses[name] = record["result"]["status"]
        if name == "update":
            publish_json(output / "diagnostics.json", _diagnose(read_json(root / name / "qualification.json"),
                                                              record["baselines"]))
    result = {"qualification": statuses}
    if any(v != "pass" for v in statuses.values()):
        return result

    fields = cases.prepare_panel(root / "update", output / "panel.json", split="train",
                                 max_stable_damage=STABLE_LIMIT, rows=read_json(output / "train.json"))
    registry = {"version": 1, "cases": [{**LABELS, **fields}]}
    entry = cases.get_case(registry, LABELS["id"])
    publish_json(output / "registry.json", registry)
    teaching = plan.resolve(output / "teach.json")
    print("Measuring unchanged, rollback and public-selected blend", flush=True)
    report = comparison.compare_controls(entry, output / "controls", FRACTIONS)
    selection = read_json(output / "controls/selection.json")
    chosen = selection["public"][selection["choices"]["blend"]]["outcome"]
    result["public_blend"] = {"status": chosen["status"], "success": chosen["success"],
                              "endpoint_checks": endpoint_checks(chosen["checks"])}
    result["controls"] = {k: {"fraction": v["reference_fraction"], "status": v["status"],
                              "success": v["success"], "objective": v["objective"]}
                          for k, v in report["results"].items()}
    # A missing endpoint denominator or failed endpoint qualification makes
    # every candidate ungradable. Never choose a different panel after seeing it.
    endpoint = report["results"]["unchanged"]["checks"]
    result["independent_endpoint_checks"] = endpoint_checks(endpoint)
    if not result["independent_endpoint_checks"] or any(
            v != "pass" for v in result["independent_endpoint_checks"].values()):
        return {**result, "skipped": "Independent endpoints insufficient"}

    print("Replaying the preregistered scripted demonstration", flush=True)
    demo = study.run(teaching, output / "demonstration")["midpoint"]
    examples, _ = batches.supervised([demo], investigator.BONSAI_DIRECTORY)
    result["demonstration"] = {"status": demo["grade"]["status"], "success": demo["grade"]["success"],
                               "replayed": demo["grade"]["replayed"], "examples": len(examples),
                               "labels": sum(sum(e["mask"]) for e in examples)}
    return result


def execute(output, expected_digest):
    path = output / "registration.json"
    if digest(path) != expected_digest:
        raise ValueError("Registration digest mismatch")
    registration = read_json(path)

    def verify():
        if (digest(path) != expected_digest or registration["sources"] != _version()
                or registration["models"] != _inputs(Path(registration["models"]["original"]).parent)
                or any(digest(output / name) != registration["inputs"][name]
                       for name in ("suite.json", "train.json", "teach.json"))
                or read_json(output / "teach.json") != teaching_plan()):
            raise ValueError("Registered sources or data changed")

    verify()
    start = time.monotonic()
    publish_json(output / "started.json", {"registration_sha256": expected_digest,
                                           "started_unix": time.time()})
    result = _run(output, registration)
    verify()
    publish_json(output / "result.json", {**result, "wall_seconds": time.monotonic() - start})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "run"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--registration-sha256", help="Digest printed by register, required for run")
    parser.add_argument("--models", type=Path, default=ROOT / "data/cache/targets")
    parser.add_argument("--squad", type=Path, default=ROOT / "data/cache/benchmarks/squad-train-v1.1.json")
    args = parser.parse_args()
    directory = args.directory.resolve()
    if args.action == "register":
        register(directory, args.models, args.squad)
        print(digest(directory / "registration.json"))
    else:
        if not args.registration_sha256:
            parser.error("run needs --registration-sha256 from register")
        print(json.dumps(execute(directory, args.registration_sha256), indent=2))
