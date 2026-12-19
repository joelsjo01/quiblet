"""Qualify a development case and evaluate controls without creating teaching data."""
import re
import time

from quiblet.cases import digest, publish_json, read_json
from quiblet.learning import cases, comparison
from tools import catalog_study


def _validate(output, registration):
    labels = registration["labels"]
    if (set(labels) != cases.LABELS or labels["split"] != "development"
            or "demonstrations" in registration):
        raise ValueError("Expected a development case without demonstrations")
    limit = registration["max_stable_damage"]
    roles = {rule["role"] for rule in registration["contract"]["behaviors"].values()}
    if (type(limit) not in (int, float) or not 0 <= limit <= 1
            or not {"gain", "regression"} <= roles):
        raise ValueError("Expected a gain, a regression and a stable damage limit")
    if registration["reference_fractions"] != [.25, .50, .75]:
        raise ValueError("Expected the three fixed reference fractions")
    prompts = registration["prompts"]
    if set(prompts) != set(catalog_study.PANELS) or prompts["public"] == prompts["independent"]:
        raise ValueError("Expected distinct public and independent prompts")
    for hashes in (prompts, registration["inputs"], registration["sources"]):
        if not hashes or not all(isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h)
                                 for h in hashes.values()):
            raise ValueError("Invalid input or source hashes")
    for name in catalog_study.PANELS:
        catalog = output / f"catalog-{name}"
        profile = read_json(catalog / "profile.json")
        if name == "public":
            if profile.get("discovery") is not True or "learning_split" in profile:
                raise ValueError("Expected a public discovery catalog")
        elif profile.get("learning_split") != "development" or profile.get("discovery"):
            raise ValueError("Expected a separate development catalog")
        files = [catalog / "profile.json"]
        for pack in profile["packs"].values():
            files.extend(catalog / pack["path"] / f for f in ("inputs.jsonl", "grading.py"))
        if any(registration["inputs"].get(str(p.relative_to(output))) != digest(p) for p in files):
            raise ValueError("Unregistered catalog input")


def _controls(output, registration, sessions):
    labels = registration["labels"]
    fields = cases.prepare_panel(sessions["public"].parent / "cases/update", output / "panel.json",
                                 split="development", max_stable_damage=registration["max_stable_damage"],
                                 screen=sessions["independent"], contract=registration["contract"])
    registry = {"version": 1, "cases": [{**labels, **fields}]}
    entry = cases.get_case(registry, labels["id"], split="development")
    report = comparison.compare_controls(entry, output / "controls", registration["reference_fractions"])
    results = report["results"]
    if (report["split"] != "development" or report["case_id"] != labels["id"]
            or report["selection_sha256"] != digest(output / "controls/selection.json")
            or set(results) != {"unchanged", "rollback", "blend"}
            or any(row["reward"] is not None for row in results.values())):
        raise ValueError("Invalid development controls or unexpected training reward")
    summary = {k: {field: row[field] for field in ("reference_fraction", "status", "success", "objective")}
               for k, row in results.items()}
    return registry, summary


def execute(output, expected, *, sources, inputs, qualify):
    path = output / "registration.json"
    registration = read_json(path)

    def verify():
        if (digest(path) != expected or read_json(path) != registration
                or sources() != registration["sources"] or inputs(output) != registration["inputs"]):
            raise ValueError("Registration, code or inputs changed")

    verify()
    _validate(output, registration)
    start = time.monotonic()
    publish_json(output / "started.json", {"registration_sha256": expected, "started_unix": time.time()})
    result, sessions = {}, {}
    for name in catalog_study.PANELS:
        sessions[name] = catalog_study.measure(output, name)
        outcome = qualify(sessions[name], registration["prompts"][name])
        publish_json(output / f"{name}-qualification.json", outcome)
        result[name] = outcome["status"]
        print(name, "qualification", result[name], flush=True)
        if result[name] != "pass":
            break
    else:
        verify()
        registry, result["controls"] = _controls(output, registration, sessions)
    verify()
    if "controls" in result:
        publish_json(output / "registry.json", registry)
    publish_json(output / "result.json", {**result, "wall_seconds": time.monotonic() - start})
    return result
