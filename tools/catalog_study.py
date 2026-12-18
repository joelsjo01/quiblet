"""One-shot qualification, public control selection and scripted replay for training catalogs."""
import subprocess
import time

from quiblet import investigator
from quiblet.cases import digest, publish_json, read_json
from quiblet.learning import batches, cases, comparison, plan, study
from quiblet.team_investigator import ROOT
from tools import blend_demo


PANELS = ("public", "independent")


def _validate(registration):
    labels = registration["labels"]
    if set(labels) != cases.LABELS or labels["split"] != "train":
        raise ValueError("Expected labels for a training case")
    limit = registration["max_stable_damage"]
    contract = registration["contract"]
    if (type(limit) not in (int, float) or not 0 <= limit <= 1
            or not {"gain", "regression"} <= {r["role"] for r in contract["behaviors"].values()}):
        raise ValueError("Expected a gain, a regression and a stable damage limit")
    if set(registration["prompts"]) != set(PANELS):
        raise ValueError("Expected public and independent prompt hashes")
    fractions = registration["reference_fractions"]
    if (not fractions or any(type(f) not in (int, float) or not 0 < f < 1 for f in fractions)
            or len(set(fractions)) != len(fractions)):
        raise ValueError("Choose distinct interior reference fractions")
    # Only the predeclared offline replay may follow public selection.
    expected = {str(f): blend_demo.teaching_plan(labels["id"], f) for f in fractions}
    if registration["demonstrations"] != expected:
        raise ValueError("Expected one scripted blend per registered fraction")


def measure(output, name):
    store = output / f"measure-{name}"
    store.mkdir()
    subprocess.run([str(ROOT / ".venv-mlx/bin/python"), "-u", "-m", "quiblet", "screen",
                    str(output / f"catalog-{name}"), str(store)], cwd=ROOT, check=True)
    session, = store.glob("*/screen")
    return session


def registry(output, public, independent, registration):
    labels = registration["labels"]
    fields = cases.prepare_panel(public.parent / "cases/update", output / "panel.json", split=labels["split"],
                                 max_stable_damage=registration["max_stable_damage"], screen=independent,
                                 contract=registration["contract"])
    record = {"version": 1, "cases": [{**labels, **fields}]}
    entry = cases.get_case(record, labels["id"])
    publish_json(output / "registry.json", record)
    return entry


def _run(output, registration, qualify):
    result, sessions = {}, {}
    for name in PANELS:
        sessions[name] = measure(output, name)
        outcome = qualify(sessions[name], registration["prompts"][name])
        publish_json(output / f"{name}-qualification.json", outcome)
        result[name] = outcome["status"]
        print(name, "qualification", result[name], flush=True)
        if result[name] != "pass":
            return result

    entry = registry(output, **sessions, registration=registration)
    print("Both panels qualified. Comparing unchanged, rollback and blends.", flush=True)
    report = comparison.compare_controls(entry, output / "controls", registration["reference_fractions"])
    path = output / "controls/selection.json"
    if digest(path) != report["selection_sha256"]:
        raise ValueError("Public selection changed")
    selection = read_json(path)
    chosen = selection["public"][selection["choices"]["blend"]]
    fraction = chosen["reference_fraction"]
    result["controls"] = {k: {field: row[field] for field in ("reference_fraction", "status", "success", "objective")}
                          for k, row in report["results"].items()}
    print("Replaying the public-selected blend with a scripted teacher", flush=True)
    publish_json(output / "teach.json", registration["demonstrations"][str(fraction)])
    demo = study.run(plan.resolve(output / "teach.json"), output / "demonstration")["blend"]
    if demo["grade"]["replayed"]:
        control = report["results"]["blend"]
        if any(demo["grade"][k] != control[k] for k in ("status", "success", "objective", "checks")):
            raise ValueError("Replayed demonstration disagrees with the frozen baseline")
    examples, _ = batches.supervised([demo], investigator.BONSAI_DIRECTORY)
    result["demonstration"] = {"reference_fraction": fraction, "status": demo["grade"]["status"],
                               "success": demo["grade"]["success"], "replayed": demo["grade"]["replayed"],
                               "examples": len(examples), "labels": sum(sum(e["mask"]) for e in examples)}
    return result


def execute(output, expected, *, sources, inputs, qualify):
    path = output / "registration.json"
    registration = read_json(path)

    def verify():
        if (digest(path) != expected or read_json(path) != registration or sources() != registration["sources"]
                or inputs(output) != registration["inputs"]):
            raise ValueError("Registration, code or inputs changed")

    verify()
    _validate(registration)
    start = time.monotonic()
    publish_json(output / "started.json", {"registration_sha256": expected, "started_unix": time.time()})
    result = _run(output, registration, qualify)
    verify()
    publish_json(output / "result.json", {**result, "wall_seconds": time.monotonic() - start})
    return result
