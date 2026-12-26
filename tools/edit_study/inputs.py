"""Import immutable evidence from the supervised pilot without reopening its queue."""

import json
import subprocess
import sys
from pathlib import Path

from quiblet import investigator as gen, research_investigator as flow
from quiblet.cases import digest, read_json, verified_json
from quiblet.learning import assessment, cases, comparison, study
from quiblet.supervision import fingerprint
from quiblet.team_investigator import ROOT
from tools.edit_study.replay import verify_replay

COLLECTION = ROOT / "artifacts/diversity-20261220/collection"
PILOT = COLLECTION.parent / "supervised"

REGISTRATION = "f9d082e27872d7e25f0fe1a6cfba9c5ba8eae26b4bb69577d2ece1b981252163"
CONTROLS = {
    "train-extract": "f67a8aa472ec7a4082915dad25a82670230b67e1c21112f43a1833227f56dbb5",
    "train-carry": "df072dd2a39737556772ce6d1d88d9d5b109ca08e86da892a8f76ef1d66e3187",
    "train-action-router-360": "8a347fc97366af0eda76ec5db0e160428c8beff2ee414c2e8c6b2c4a2e89000c",
}
CASE_IDS = tuple(CONTROLS)


def _verify_score(case, panel, folder, patch_sha256, result):
    """Recompute a training score on its independent rows, for controls or investigators."""
    measurement = verified_json(folder / "measurement.json", result["measurement_sha256"])
    evidence = verified_json(folder / "evidence.json", result["evidence_sha256"])
    score = assessment.score_outcomes(
        evidence["rows"], panel["contract"], max_stable_damage=panel["max_stable_damage"]
    )
    for field in ("measurement_sha256", "evidence_sha256", "unchanged"):
        score[field] = result[field]
    if (
        measurement != dict(case=case, patch=str(folder / "patch.safetensors"), patch_sha256=patch_sha256)
        or read_json(folder / "score.json") != score
        or any(result[k] != v for k, v in score.items())
    ):
        raise ValueError("Independent score disagrees with the frozen intervention or evidence")


def _controls(case):
    root = Path(case["panel"]).parent / "controls"
    checksum = CONTROLS[case["id"]]
    report = verified_json(root / "controls.json", checksum)
    selection = verified_json(root / "selection.json", report["selection_sha256"])
    registration = read_json(root / "registration.json")
    qualification = cases.require_screen_qualification(case)
    if (
        report["case_id"] != case["id"]
        or report["split"] != "train"
        or registration["case"] != case
        or registration["source_sha256"] != digest(comparison.__file__)
        or registration["fractions"] != [0.25, 0.5, 0.75]
        or any(r["qualification_sha256"] != qualification for r in (registration, report, selection))
        or any(r["case_sha256"] != fingerprint(case) for r in (report, selection))
    ):
        raise ValueError("Control registration or public qualification changed")

    public = selection["public"]
    fractions = [0.0, 1.0, *registration["fractions"]]
    for i, (row, fraction) in enumerate(zip(public, fractions, strict=True)):
        evidence = verified_json(root / f"candidate-{i}/public.json", row["public_sha256"])
        if (
            row["index"] != i
            or row["reference_fraction"] != fraction
            or row["patch_sha256"] != evidence["patch"]["sha256"]
            or row["rank"] != list(comparison._rank(row["outcome"], fraction))
        ):
            raise ValueError("Public control or rank changed")
    best = max(public[2:], key=lambda row: row["rank"])
    choices = dict(unchanged=0, rollback=1, blend=best["index"])
    if selection["choices"] != choices:
        raise ValueError("Control selection disagrees with the public ranking")
    panel = verified_json(Path(case["panel"]), case["panel_sha256"])
    arms = {}
    for method, i in choices.items():
        result = report["results"][method]
        if result["reference_fraction"] != public[i]["reference_fraction"]:
            raise ValueError("Independent control differs from the public selection")
        _verify_score(case, panel, root / f"candidate-{i}", public[i]["patch_sha256"], result)
        arms[method] = {k: result[k] for k in ("reference_fraction", "success", "status", "objective")}
    return dict(
        controls_sha256=checksum,
        selection_sha256=report["selection_sha256"],
        qualification_sha256=qualification,
        public_candidates=[
            dict(
                reference_fraction=r["reference_fraction"],
                objective=r["outcome"]["objective"],
                success=r["outcome"]["success"],
            )
            for r in public
        ],
        arms=arms,
        wall_seconds=report["wall_seconds"],
    )


def _runtime():
    """Both local interpreters must match the versions reviewed with the collection."""
    versions = {}
    for python, lock in ((sys.executable, "requirements.lock"), (study.MLX, "requirements-mlx.lock")):
        required = dict(line.split("==") for line in (ROOT / lock).read_text().splitlines() if line)
        result = subprocess.check_output(
            [
                python,
                "-B",
                "-c",
                "import importlib.metadata as m,json,sys; print(json.dumps({k:m.version(k) for k in sys.argv[1:]}))",
                *required,
            ],
            cwd=ROOT,
            text=True,
        )
        actual = json.loads(result)
        if actual != required:
            changes = [k for k, v in required.items() if actual.get(k) != v]
            raise ValueError(f"{python} differs from {lock} at {changes}")
        versions[lock] = fingerprint(actual)
        if python == study.MLX:
            versions["worker"] = {name: actual[name] for name in ("mlx", "mlx-metal", "mlx-lm")}
    return versions


def inputs():
    """Verify the complete pilot split. Issue training cases and the three matched controls."""
    registration = verified_json(PILOT / "registration.json", REGISTRATION)
    plan = registration["plan"]
    config = plan["config"]
    if (
        config["learning_offline"] is not True
        or config["repair_assignment"] is not True
        or _runtime() != plan["paired"]["versions"]
    ):
        raise ValueError("Expected the supervised pilot's offline runtime")
    model = Path(plan["model"])
    gen.verify_model(model, config["models"]["qwen"])
    manifest = digest(model / "quiblet-manifest.json")
    if registration["base"] != dict(
        rank=plan["settings"]["rank"], sha256=manifest, base=manifest, adapter=None
    ):
        raise ValueError("Expected the frozen investigator from the supervised pilot")
    registry = cases.validate_plan(plan["cases"])
    train = {c["id"]: c for c in registry["cases"] if c["split"] == "train"}
    if CONTROLS.keys() - train.keys():
        raise ValueError("Missing training cases for the edit comparison")
    return dict(
        config=config,
        model=plan["model"],
        settings=plan["settings"],
        base=registration["base"],
        train=train,
        cases={name: train[name] for name in CASE_IDS},
        controls={name: _controls(train[name]) for name in CASE_IDS},
        provenance=dict(
            registration_sha256=REGISTRATION, worker_versions=plan["paired"]["versions"]["worker"]
        ),
    )


def verify_submission(case, output, session, grade):
    """Recheck frozen replay evidence and score independent rows under the original training contract."""
    selected = session["selection"]
    if grade["submitted"] != (selected is not None) or grade["submitted"] != (
        session["termination"] == "model_finish"
    ):
        raise ValueError("Only an explicit finish may submit a repair")
    if selected is not None:
        if flow.select_test(session["tests"], grade["test"]) != selected:
            raise ValueError("Submission differs from the selected snapshot")
        verify_replay(case, output, session, grade)
    if not grade["replayed"]:
        if grade["status"] != "failed" or grade["success"] or grade["reward"] != 0:
            raise ValueError("A successful repair requires independent replay")
        return
    if not selected or selected["patch_sha256"] != grade["patch_sha256"]:
        raise ValueError("Independent measurement requires the selected patch")
    panel = verified_json(Path(case["panel"]), case["panel_sha256"])
    _verify_score(case, panel, output, grade["patch_sha256"], grade)
