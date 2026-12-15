"""Grade an exploratory submission on held-out questions after freezing its choices."""

import argparse
import json
from pathlib import Path
import sys
import zipfile

from . import causal_evaluation, causal_lab, research_evaluation, research_investigator as flow
from .cases import digest, publish_json, read_json, write_json
from .causal_case import CASE_NAMES, load_private
from .research_case import validate_patch
from .supervision import ControlledInterrupt, ExecutionControl
from .team_audit import verify_session


def _case(directory):
    path = directory / "private.json"
    private, info = load_private(path)
    if Path(private["bundle"]).resolve() != directory / "bundle":
        raise ValueError("Case refers to a different public bundle")
    return {"directory": str(directory), "private_sha256": digest(path),
            "check_sha256": private["check_sha256"], "case_id": private["case_id"],
            "case_group": private["case_group"], "healthy": private["healthy"],
            "standalone_healthy": private.get("standalone_healthy", False),
            "bundle_files": {**info["files"], "case.json": private["bundle_sha256"]},
            "model_sha256": private["models"], "shared_acquisition": private["sources"],
            "starting_evidence": "public_fit_comparison" if "fit_summary" in info else "unmeasured"}


def _freeze(session, cases, output, control):
    session_path = session / "session.json"
    session_hash = digest(session_path)
    record = verify_session(session, control=control)
    if record.get("phase") not in ("finished", "stopped", "failed"):
        raise ValueError("Investigation must have ended before checking")
    with zipfile.ZipFile(session / "source.zip") as archive:
        config = json.loads(archive.read("config.json"))
    if record.get("study_kind") != "exploratory_improvement" or config.get("study_kind") != record["study_kind"]:
        raise ValueError("Expected a registered exploratory investigation")
    primary = _case(cases / "update")
    if (Path(record["case_directory"]).resolve() != cases / "update"
            or record["private_sha256"] != primary["private_sha256"]
            or record["bundle_files"] != primary["bundle_files"] or primary["healthy"]):
        raise ValueError("Primary case differs from the audited investigation")
    output.mkdir(parents=True, exist_ok=False)
    frozen = {"session_sha256": session_hash, "session": str(session), "study_kind": record["study_kind"],
              "config_sha256": record["config_sha256"], "source_archive_sha256": record["source_archive_sha256"],
              "termination": record.get("termination", record["phase"]), "cases": {"update": primary},
              "selections": {name: {"status": "not_submitted"} for name in CASE_NAMES}}
    if record["phase"] == "finished" and record.get("termination") == "model_finish":
        selected = flow.select_test(record["tests"], record["selection"]["test"])
        snapshot = output / "snapshot"
        if selected != record["selection"] or flow.snapshot(selected["snapshot"], snapshot) != selected["files"]:
            raise ValueError("Submitted strategy differs from the audited test")
        frozen.update(selected_test=selected["test"], strategy=selected["strategy"], files=selected["files"])
        for name in CASE_NAMES:
            (output / name).mkdir()
        frozen["selections"]["update"] = {"status": "selected", **research_evaluation._copy_patch(
            cases / "update" / "bundle", selected["patch"], output / "update" / "patch.safetensors",
            selected["patch_sha256"])}
        try:
            directory = output / "healthy"
            healthy = _case(cases / "healthy")
            frozen["cases"]["healthy"] = healthy
            research_evaluation._case_contract(frozen["cases"])
            if healthy["model_sha256"]["updated"] != healthy["model_sha256"]["reference"]:
                raise ValueError("Paired control requires identical checkpoints")
            research_evaluation._check_control(control)
            bundle = cases / "healthy" / "bundle"
            run = flow.run_strategy(snapshot, selected["strategy"], bundle, directory / "reuse",
                                    interpreter=record["execution_interpreter"], control=control)
            publish_json(directory / "reuse.json", run)
            if event := run.get("execution", {}).get("supervision"):
                raise ControlledInterrupt(event)
            if not run.get("patch"):
                raise ValueError(run.get("error") or "Control produced no patch")
            frozen["selections"]["healthy"] = {"status": "selected", **research_evaluation._copy_patch(
                bundle, run["patch"], directory / "patch.safetensors", run["patch_sha256"])}
        except ControlledInterrupt:
            raise
        except Exception as error:
            frozen["selections"]["healthy"] = {"status": "control_failed", "error": str(error)}
        if flow.tree_identity(snapshot) != selected["files"]:
            raise ValueError("Strategy snapshot changed during control execution")
    if digest(session_path) != session_hash:
        raise ValueError("Investigation changed during selection")
    publish_json(output / "freeze.json", frozen)
    return frozen


def _counts(rows, result, alpha):
    counts = {}
    for name, behavior in result["behaviors"].items():
        grouped = {}
        for row in rows:
            if row["behavior"] == name:
                values = grouped.setdefault(row["family"], dict.fromkeys(("reference", "updated", "proposed"), True))
                for endpoint in values:
                    values[endpoint] &= result["grades"][endpoint][row["id"]]
        def interval(first, second):
            before = [values[first] for values in grouped.values()]
            after = [values[second] for values in grouped.values()]
            return causal_evaluation._delta(before, after, alpha, 0)["interval"]
        items = behavior["items"]
        counts[name] = {"questions": items["n"], "reference_correct": items["reference_correct"],
                        "updated_correct": items["original_correct"], "patched_correct": items["correct"],
                        "update_gained": items["gains"], "update_lost": items["affected"],
                        "patch_gained": items["corrected_errors"], "patch_lost": items["losses"],
                        "lost_in_update_recovered": items["recovered"], "update_gains_lost": items["gain_losses"],
                        "family_accuracy_change": {"alpha": alpha, "unit": "all questions in a family correct",
                                                   "updated_minus_reference": interval("reference", "updated"),
                                                   "patched_minus_updated": interval("updated", "proposed")}}
    return counts


def _measure(output, name, stage, freeze_sha256):
    manifest = output / "freeze.json"
    if digest(manifest) != freeze_sha256:
        raise ValueError("Selection manifest changed")
    frozen = read_json(manifest)
    selection, source = frozen["selections"][name], frozen["cases"][name]
    if selection["status"] != "selected":
        raise ValueError("No selected patch")
    path = Path(source["directory"]) / "private.json"
    private, info = load_private(path)
    bundle = path.parent / "bundle"
    if (digest(path) != source["private_sha256"] or Path(private["bundle"]).resolve() != bundle
            or source["bundle_files"] != {**info["files"], "case.json": private["bundle_sha256"]}):
        raise ValueError("Frozen case identity changed")
    directory = output / name
    patch = flow.relative_file(directory, "patch.safetensors")
    identity = validate_patch(bundle, patch)
    if (str(patch) != selection["patch"] or identity != selection["validation"]
            or identity["sha256"] != selection["patch_sha256"]):
        raise ValueError("Frozen patch identity changed")
    case = causal_lab.ResearchCase(bundle)
    rows = read_json(path.with_name("check.json"))
    if {r["id"] for r in rows} & {r["id"] for r in case.fit + case.verify}:
        raise ValueError("CHECK includes public examples")
    scores, raw, receipts = causal_evaluation.measure(private, info, case, {"check": rows}, patch, identity,
                                                      audit_reset=True, replay=stage == "replay")
    if digest(patch) != identity["sha256"] or digest(path.with_name("check.json")) != source["check_sha256"]:
        raise ValueError("Frozen inputs changed during measurement")
    ids = [r["id"] for r in rows]
    evidence = {"ids": ids, "answers": raw, "grades": scores["check"]["grades"]}
    evidence_path = directory / f"{stage}-answers.json"
    publish_json(evidence_path, evidence)
    report = {"freeze_sha256": freeze_sha256, "patch_sha256": identity["sha256"], "abstained": identity["empty"],
              "check_sha256": source["check_sha256"], "answers_sha256": digest(evidence_path),
              "by_behavior": _counts(rows, scores["check"], private["contract"]["alpha"]),
              "inference": receipts["check"]}
    if stage == "replay":
        prior = read_json(directory / "check.json")
        report["replay_exact"] = all(report[k] == prior[k] for k in report if k != "inference") and (
            prior["answers_sha256"] == digest(directory / "check-answers.json"))
    publish_json(directory / f"{stage}.json", report)


def grade(session_dir, cases_root, output_dir, *, control=None):
    """Freeze both submissions before private evaluation. Return exploratory measurements."""
    session, cases, output = (Path(p).resolve() for p in (session_dir, cases_root, output_dir))
    control = control or ExecutionControl()
    frozen = _freeze(session, cases, output, control)
    checksum = digest(output / "freeze.json")
    summary = {"study_kind": frozen["study_kind"], "freeze_sha256": checksum, "termination": frozen["termination"],
               "interpretation": "Descriptive held-out measurements on this pair.", "cases": {}}
    for name, selection in frozen["selections"].items():
        row = summary["cases"][name] = {"status": selection["status"]}
        if "error" in selection:
            row["error"] = selection["error"]
        if selection["status"] != "selected":
            continue
        for stage in ("check", "replay"):
            report_path = output / name / f"{stage}.json"
            command = [sys.executable, "-m", "quiblet.exploratory_grading", str(output), name, stage, checksum]
            process = flow.controlled_process(command, report_path, control=control)
            if process.get("supervision"):
                row.update(status=f"{stage}_interrupted", supervision=process["supervision"])
                write_json(output / "summary.json", summary)
                raise ControlledInterrupt(process["supervision"])
            if process["status"] != "ok" or not report_path.is_file():
                row.update(status=f"{stage}_failed", log=str(report_path.with_suffix(".log")))
                break
            report = read_json(report_path)
            if stage == "check":
                row.update(status="checked", by_behavior=report["by_behavior"], abstained=report["abstained"],
                           patch_sha256=selection["patch_sha256"])
            else:
                row.update(status="measured" if report["replay_exact"] else "replay_mismatch",
                           replay_exact=report["replay_exact"])
            write_json(output / "summary.json", summary)
    write_json(output / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run a trusted measurement on an already frozen exploratory submission.")
    parser.add_argument("output", type=Path)
    parser.add_argument("case", choices=CASE_NAMES)
    parser.add_argument("stage", choices=("check", "replay"))
    parser.add_argument("freeze_sha256")
    args = parser.parse_args()
    _measure(args.output, args.case, args.stage, args.freeze_sha256)
