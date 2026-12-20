"""One-shot qualification and control selection. Only training cases may produce demonstrations."""

import re
import subprocess
import time

from quiblet import investigator
from quiblet.cases import digest, publish_json, read_json
from quiblet.learning import batches, cases, comparison, plan, study
from quiblet.team_investigator import ROOT
from tools import blend_demo

PANELS = ("public", "independent")
STABLE_LIMIT = 0.05
FRACTIONS = (0.25, 0.50, 0.75)


def _validate(output, registration, split):
    labels = registration["labels"]
    if split not in ("train", "development") or set(labels) != cases.LABELS or labels["split"] != split:
        raise ValueError(f"Expected labels for a {split} case")
    limit = registration["max_stable_damage"]
    roles = {rule["role"] for rule in registration["contract"]["behaviors"].values()}
    if type(limit) not in (int, float) or not 0 <= limit <= 1 or not {"gain", "regression"} <= roles:
        raise ValueError("Expected a gain, a regression and a stable damage limit")
    _validate_panels(output, registration, split)
    fractions = registration["reference_fractions"]
    if split == "development":
        if "demonstrations" in registration or fractions != list(FRACTIONS):
            raise ValueError("Expected development controls without demonstrations")
        return
    if (
        not fractions
        or any(type(f) not in (int, float) or not 0 < f < 1 for f in fractions)
        or len(set(fractions)) != len(fractions)
    ):
        raise ValueError("Choose distinct interior reference fractions")
    # Only the predeclared offline replay may follow public selection.
    expected = {str(f): blend_demo.teaching_plan(labels["id"], f) for f in fractions}
    if registration["demonstrations"] != expected:
        raise ValueError("Expected one scripted blend per registered fraction")


def _validate_panels(output, registration, split):
    prompts = registration["prompts"]
    if set(prompts) != set(PANELS) or prompts["public"] == prompts["independent"]:
        raise ValueError("Expected distinct public and independent prompts")
    for hashes in (prompts, registration["inputs"], registration["sources"]):
        if not hashes or not all(
            isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h) for h in hashes.values()
        ):
            raise ValueError("Invalid input or source hashes")
    for name in PANELS:
        catalog = output / f"catalog-{name}"
        profile = read_json(catalog / "profile.json")
        if name == "public":
            if profile.get("discovery") is not True or "learning_split" in profile:
                raise ValueError("Expected a public discovery catalog")
        elif profile.get("learning_split") != split or profile.get("discovery"):
            raise ValueError(f"Expected a separate {split} catalog")
        files = [catalog / "profile.json"]
        for pack in profile["packs"].values():
            files.extend(catalog / pack["path"] / f for f in ("inputs.jsonl", "grading.py"))
        if any(registration["inputs"].get(str(p.relative_to(output))) != digest(p) for p in files):
            raise ValueError("Unregistered catalog input")


def measure(output, name):
    store = output / f"measure-{name}"
    store.mkdir()
    subprocess.run(
        [
            str(ROOT / ".venv-mlx/bin/python"),
            "-u",
            "-m",
            "quiblet",
            "screen",
            str(output / f"catalog-{name}"),
            str(store),
        ],
        cwd=ROOT,
        check=True,
    )
    (session,) = store.glob("*/screen")
    return session


def _registry(output, public, independent, registration):
    labels = registration["labels"]
    fields = cases.prepare_panel(
        public.parent / "cases/update",
        output / "panel.json",
        split=labels["split"],
        max_stable_damage=registration["max_stable_damage"],
        screen=independent,
        contract=registration["contract"],
    )
    return {"version": 1, "cases": [{**labels, **fields}]}


def registry(output, public, independent, registration):
    record = _registry(output, public, independent, registration)
    entry = cases.get_case(record, registration["labels"]["id"])
    publish_json(output / "registry.json", record)
    return entry


def _demonstrate(output, registration, results):
    selection = read_json(output / "controls/selection.json")
    chosen = selection["public"][selection["choices"]["blend"]]
    fraction = chosen["reference_fraction"]
    print("Replaying the public-selected blend with a scripted teacher", flush=True)
    publish_json(output / "teach.json", registration["demonstrations"][str(fraction)])
    demo = study.run(plan.resolve(output / "teach.json"), output / "demonstration")["blend"]
    if demo["grade"]["replayed"]:
        control = results["blend"]
        if any(demo["grade"][k] != control[k] for k in ("status", "success", "objective", "checks")):
            raise ValueError("Replayed demonstration disagrees with the frozen baseline")
    examples, _ = batches.supervised([demo], investigator.BONSAI_DIRECTORY)
    return {
        "reference_fraction": fraction,
        "status": demo["grade"]["status"],
        "success": demo["grade"]["success"],
        "replayed": demo["grade"]["replayed"],
        "examples": len(examples),
        "labels": sum(sum(e["mask"]) for e in examples),
    }


def _controls(output, registration, sessions, split):
    if split == "train":
        entry = registry(output, **sessions, registration=registration)
    else:
        record = _registry(output, **sessions, registration=registration)
        entry = cases.get_case(record, registration["labels"]["id"], split="development")
    report = comparison.compare_controls(entry, output / "controls", registration["reference_fractions"])
    if digest(output / "controls/selection.json") != report["selection_sha256"]:
        raise ValueError("Public selection changed")
    results = report["results"]
    summary = {
        k: {field: row[field] for field in ("reference_fraction", "status", "success", "objective")}
        for k, row in results.items()
    }
    if split == "train":
        return {"controls": summary, "demonstration": _demonstrate(output, registration, results)}, None
    if (
        report["split"] != "development"
        or report["case_id"] != registration["labels"]["id"]
        or set(results) != {"unchanged", "rollback", "blend"}
        or any(row["reward"] is not None for row in results.values())
    ):
        raise ValueError("Invalid development controls or unexpected training reward")
    return {"controls": summary}, record


def execute(output, expected, *, sources, inputs, qualify, split="train"):
    path = output / "registration.json"
    registration = read_json(path)

    def verify():
        if (
            digest(path) != expected
            or read_json(path) != registration
            or sources() != registration["sources"]
            or inputs(output) != registration["inputs"]
        ):
            raise ValueError("Registration, code or inputs changed")

    verify()
    _validate(output, registration, split)
    start = time.monotonic()
    publish_json(output / "started.json", {"registration_sha256": expected, "started_unix": time.time()})
    result, sessions = {}, {}
    pending = None
    for name in PANELS:
        sessions[name] = measure(output, name)
        outcome = qualify(sessions[name], registration["prompts"][name])
        publish_json(output / f"{name}-qualification.json", outcome)
        result[name] = outcome["status"]
        print(name, "qualification", result[name], flush=True)
        if result[name] != "pass":
            break
    else:
        if split == "development":
            verify()
        controls, pending = _controls(output, registration, sessions, split)
        result.update(controls)
    verify()
    if pending is not None:
        publish_json(output / "registry.json", pending)
    publish_json(output / "result.json", {**result, "wall_seconds": time.monotonic() - start})
    return result
