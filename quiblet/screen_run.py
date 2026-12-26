"""Investigate a publicly screened checkpoint pair and independently check a frozen submission."""

import argparse
import hashlib
import json
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

from . import checkpoint_screen as screen
from .cases import digest, publish_json, read_json
from .supervision import fingerprint as content_hash


def registered_screen(directory, *, complete, expected_endpoints=None, seen=None):
    directory = Path(directory).resolve()
    manifest = read_json(directory / "manifest.json")
    if "learning_split" in manifest["profile"]:
        raise ValueError("An independent learning panel cannot enter a screen investigation")
    if "protocol" in manifest:
        from .screen_selection import _frozen_inputs

        if not complete:
            raise ValueError("A development census cannot be a supplementary reserve")
        checked, rows = _frozen_inputs(directory)
        if checked != manifest:
            raise ValueError("Public census changed while registering the investigation")
    else:
        rows = read_json(directory / "rendered-inputs.json")
        if (
            manifest["profile"] != read_json(directory / "profile.json")
            or manifest["rendered_inputs_sha256"] != hashlib.sha256(json.dumps(rows).encode()).hexdigest()
            or manifest["runner_sha256"] != digest(Path(screen.__file__))
        ):
            raise ValueError("The screen inputs, settings or generation code changed")
        for pack, hashes in manifest["sources"].items():
            source = directory / manifest["profile"]["packs"][pack]["path"]
            if any(digest(source / name) != value for name, value in hashes.items()):
                raise ValueError("The registered screen packs changed")
    heldout = {r["id"] for r in rows if r["split"] == "heldout"}
    public = {r["family"] for r in rows if r["split"] == "development"}
    if (
        not heldout
        or len({r["id"] for r in rows}) != len(rows)
        or any(r["family"] in public for r in rows if r["id"] in heldout)
    ):
        raise ValueError("Reserved families overlap the development set or are missing")
    if seen is not None:
        # Legacy reserves must add new questions, even if a prompt was renamed.
        keys = {(field, row[field]) for row in rows for field in ("id", "family")}
        keys.update(("prompt", content_hash(row["tokens"])) for row in rows)
        if not seen.isdisjoint(keys):
            raise ValueError("Supplementary screen overlaps an earlier screen")
        seen.update(keys)
    fingerprint = {
        "directory": str(directory),
        "manifest_sha256": digest(directory / "manifest.json"),
        "heldout_count": len(heldout),
    }
    if "protocol" in manifest:
        # _frozen_inputs verified all public files against these hashes.
        endpoints = manifest["endpoints"]
        if expected_endpoints is not None and endpoints != expected_endpoints:
            raise ValueError("Baseline endpoints changed after case preparation")
        fingerprint["endpoint_sha256"] = {
            role: hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()
            for role, values in endpoints.items()
        }
    elif complete:
        status = read_json(directory / "status.json")
        if status["status"] != "finished" or status["scored"] != dict.fromkeys(
            ("original", "updated"), len(rows)
        ):
            raise ValueError("Both baseline endpoints must be complete")
        hashes = {}
        for role in ("original", "updated"):
            result = hashlib.sha256()
            for row in rows:
                path = screen.answerfile(directory, role, row)
                raw = path.read_bytes()
                saved = json.loads(raw)
                if (
                    any(saved[k] != row[k] for k in ("id", "task", "family", "split"))
                    or saved["role"] != role
                    or saved["grade"]["id"] != row["id"]
                    or saved["grade"]["task"] != row["task"]
                ):
                    raise ValueError("Endpoint answer does not match its registered question")
                file_hash = hashlib.sha256(raw)
                if expected_endpoints and file_hash.hexdigest() != expected_endpoints[role][row["id"]]:
                    raise ValueError("Baseline answer was modified after case preparation")
                result.update(file_hash.digest())
            hashes[role] = result.hexdigest()
        fingerprint["endpoint_sha256"] = hashes
    elif len(heldout) != len(rows):
        raise ValueError("Supplementary screens may contain only reserved families")
    return fingerprint, heldout


def register(case, reserves):
    from .causal_case import load_private

    private, info = load_private(case / "private.json")
    binding = private["screen"]
    seen = set() if reserves else None
    main, heldout = registered_screen(
        binding["directory"], complete=True, expected_endpoints=binding["endpoint_files_sha256"], seen=seen
    )
    if (
        Path(private["bundle"]).resolve() != case / "bundle"
        or private["healthy"]
        or "fit_summary" not in info
        or main["manifest_sha256"] != binding["manifest_sha256"]
        or heldout != set(binding["heldout_ids"])
        or heldout.intersection(set().union(*binding["public_ids"].values()))
    ):
        raise ValueError("Invalid public/held-out screen binding")
    entries = [main]
    manifest = read_json(Path(main["directory"]) / "manifest.json")
    if reserves and "protocol" in manifest:
        raise ValueError(
            "A development census cannot use legacy supplementary screens with different batching"
        )
    original_models = manifest["models"]
    for reserve in reserves:
        extra, _ = registered_screen(reserve, complete=False, seen=seen)
        if read_json(Path(extra["directory"]) / "manifest.json")["models"] != original_models or any(
            entry["directory"] == extra["directory"] for entry in entries
        ):
            raise ValueError("Supplementary screen needs distinct inputs and the same model pair")
        entries.append(extra)
    return {"private_sha256": digest(case / "private.json"), "screens": entries}


def freeze_selection(session, case, out, registration, control):
    from . import research_evaluation as evaluation, research_investigator as flow
    from .team_audit import verify_session

    sha = digest(session / "session.json")
    record = verify_session(session, control=control)
    if (
        record.get("phase") != "finished"
        or record.get("termination") != "model_finish"
        or record.get("study_kind") != "exploratory_improvement"
        or Path(record["case_directory"]).resolve() != case
        or record["private_sha256"] != registration["private_sha256"]
        or digest(case / "private.json") != registration["private_sha256"]
    ):
        raise ValueError("No matching completed screen investigation and submission")
    selected = flow.select_test(record["tests"], record["selection"]["test"])
    if selected != record["selection"]:
        raise ValueError("Submission differs from the tested strategy")
    out.mkdir()
    if flow.snapshot(selected["snapshot"], out / "snapshot") != selected["files"]:
        raise ValueError("Selected strategy source changed")
    frozen = {
        **registration,
        "case": str(case),
        "session_sha256": sha,
        "source_archive_sha256": record["source_archive_sha256"],
        "test": selected["test"],
        "files": selected["files"],
        "strategy": selected["strategy"],
        "execution_interpreter": record["execution_interpreter"],
        **evaluation._copy_patch(
            case / "bundle", selected["patch"], out / "patch.safetensors", selected["patch_sha256"]
        ),
    }
    if digest(session / "session.json") != sha:
        raise ValueError("Investigation changed during submission freeze")
    publish_json(out / "freeze.json", frozen)
    return frozen


def replay_strategy(out, frozen, control):
    from . import research_investigator as flow
    from .research_case import validate_patch
    from .supervision import ControlledInterrupt

    bundle = Path(frozen["case"]) / "bundle"
    replay = flow.run_strategy(
        out / "snapshot",
        frozen["strategy"],
        bundle,
        out / "replay",
        interpreter=frozen["execution_interpreter"],
        control=control,
    )
    publish_json(out / "replay.json", replay)
    if event := replay.get("execution", {}).get("supervision"):
        raise ControlledInterrupt(event)
    if not replay.get("patch"):
        return {"exact_weights": False, "reason": "The frozen program did not produce a patch on replay"}
    candidate = Path(replay["patch"])
    checked = validate_patch(bundle, candidate)
    names = frozen["validation"]["names"]
    same = checked["names"] == names and all(
        screen.tensor_digest(candidate, name) == screen.tensor_digest(Path(frozen["patch"]), name)
        for name in names
    )
    return {"exact_weights": same, "patch_sha256": checked["sha256"]}


def _reserved(directory, patch, out, held):
    """Measure and validate the three frozen arms on precisely the reserved families."""
    from .screen_protocol import validate_answer
    from .screen_report import grade_score
    from .screen_selection import measure_reserved

    packs = read_json(directory / "manifest.json")["profile"]["packs"]
    records = measure_reserved(directory, patch, out / "reserved")
    if set(records) != {"original", "updated", "repaired"} or any(
        set(arm) != held for arm in records.values()
    ):
        raise ValueError("Incomplete or unexpected reserved results")
    formats = {}
    for row in read_json(directory / "rendered-inputs.json"):
        if row["split"] != "heldout":
            continue
        for role, arm in records.items():
            answer = arm[row["id"]]
            validate_answer(answer, row, role, packs, graded=True)
            metric, _ = grade_score(row, answer, role)
            schema = (metric, "correct" in answer["grade"], "valid" in answer["grade"])
            if formats.setdefault(row["task"], schema) != schema:
                raise ValueError("Inconsistent metric or grading fields within a reserved task")
    return records["original"], records["updated"], records["repaired"]


def measure(out, index, freeze_sha):
    """Trusted worker. Generated code cannot see its inputs or modify the results."""
    if digest(out / "freeze.json") != freeze_sha:
        raise ValueError("Evaluation freeze changed")
    frozen = read_json(out / "freeze.json")
    registered = frozen["screens"][index]
    directory = Path(registered["directory"])
    current, held = registered_screen(directory, complete=index == 0)
    patch = Path(frozen["patch"])
    if registered != current or digest(patch) != frozen["patch_sha256"]:
        raise ValueError("Frozen evaluation inputs changed")
    if index == 0 and "protocol" in read_json(directory / "manifest.json"):
        before, updated, proposed = _reserved(directory, patch, out, held)
        generation = "reserved cohort measured after submission freeze"
    else:
        if index:
            # Supplementary endpoints were never measured during the investigation.
            screen.run(directory, None, False)
            current, held = registered_screen(directory, complete=True)
        before, updated = (screen.observed(directory, r) for r in ("original", "updated"))
        if frozen["validation"]["empty"]:
            proposed = updated
            generation = "identical weights; reused verified fine-tuned answers"
        else:
            from .screen_selection import measure_selection

            proposed = measure_selection(
                directory, patch, sorted(held), out / f"screen-{index}-cache", partition="heldout"
            )
            generation = "fresh target loaded with the frozen patch"
    if not held <= proposed.keys():
        raise ValueError("Incomplete reserved results")
    tasks = defaultdict(list)
    evidence = {}
    for item in sorted(held):
        records = {"original": before[item], "updated": updated[item], "submitted": proposed[item]}
        if any(
            r["id"] != item
            or r["split"] != "heldout"
            or r["family"] != before[item]["family"]
            or r["task"] != before[item]["task"]
            for r in records.values()
        ):
            raise ValueError("Reserved comparison used mismatched questions")
        tasks[before[item]["task"]].append(item)
        evidence[item] = {
            k: {key: v[key] for key in ("answer", "tokens", "finish", "grade")} for k, v in records.items()
        }
    scores = {}
    for task, ids in tasks.items():
        row = scores[task] = {
            "baseline": screen.comparison(before, updated, ids, True),
            "repair": screen.comparison(updated, proposed, ids, True),
        }
        if "correct" in before[ids[0]]["grade"]:
            gains = {i for i in ids if not before[i]["grade"]["correct"] and updated[i]["grade"]["correct"]}
            losses = {i for i in ids if before[i]["grade"]["correct"] and not updated[i]["grade"]["correct"]}
            row.update(
                update_losses=len(losses),
                recovered=sum(proposed[i]["grade"]["correct"] for i in losses),
                update_gains=len(gains),
                retained=sum(proposed[i]["grade"]["correct"] for i in gains),
            )
    if (
        digest(patch) != frozen["patch_sha256"]
        or digest(out / "freeze.json") != freeze_sha
        or digest(directory / "manifest.json") != registered["manifest_sha256"]
    ):
        raise ValueError("Frozen inputs changed during grading")
    evidence_path = out / f"screen-{index}-answers.json"
    publish_json(evidence_path, evidence)
    publish_json(
        out / f"screen-{index}.json",
        {
            "freeze_sha256": freeze_sha,
            **current,
            "partition": "heldout",
            "generation": generation,
            "answers_sha256": digest(evidence_path),
            "tasks": scores,
        },
    )


def grade(session, case, out, registration, control):
    from . import research_investigator as flow
    from .overnight import ROOT
    from .supervision import ControlledInterrupt

    frozen = freeze_selection(session, case, out, registration, control)
    sha = digest(out / "freeze.json")
    replay = replay_strategy(out, frozen, control)
    result = {
        "freeze_sha256": sha,
        "strategy_replay": replay,
        "unchanged": frozen["validation"]["empty"],
        "healthy_control": "separate experiment",
        "screens": [],
    }
    if not replay["exact_weights"]:
        publish_json(out / "summary.json", result)
        return result
    for index, entry in enumerate(frozen["screens"]):
        if index and frozen["validation"]["empty"]:
            result["screens"].append({"directory": entry["directory"], "status": "unchanged_weights"})
            continue
        path = out / f"screen-{index}.json"
        process = flow.controlled_process(
            [
                str(ROOT / ".venv-mlx/bin/python"),
                "-m",
                "quiblet.screen_run",
                "--measure",
                str(out),
                str(index),
                sha,
            ],
            path,
            control=control,
        )
        if event := process.get("supervision"):
            raise ControlledInterrupt(event)
        if process["status"] != "ok":
            raise RuntimeError(f"Reserved evaluation failed; see {process['log']}")
        result["screens"].append(
            {
                "directory": entry["directory"],
                "status": "measured",
                "report": str(path),
                "report_sha256": digest(path),
            }
        )
    publish_json(out / "summary.json", result)
    return result


def run(cases_root, output, reserves, *, repair_assignment=False):
    from . import investigator as gen
    from .overnight import COLD_CONFIG, COLD_MODEL, Progress, exclusive_run, stop_on_signal
    from .supervision import ControlledInterrupt, ExecutionControl
    from .team_investigator import run_team

    case = cases_root.resolve() / "update"
    output = output.resolve()
    with exclusive_run():
        settings = read_json(COLD_CONFIG)
        gen.verify_model(COLD_MODEL, settings["models"]["qwen"])
        registration = register(case, reserves)
        settings["study_kind"] = "exploratory_improvement"
        if repair_assignment:
            settings["repair_assignment"] = True
        evaluation_seconds = settings.pop("overnight")["evaluation_wall_seconds"]
        output.mkdir(parents=True, exist_ok=False)
        publish_json(output / "config.json", settings)
        record = {
            "study_kind": settings["study_kind"],
            "phase": "investigation",
            "paid_usd": 0,
            "investigation_wall_limit_seconds": settings["supervision"]["wall_seconds"],
            "evaluation_wall_limit_seconds": evaluation_seconds,
            **registration,
        }
        screen.save(output / "run.json", record)
        progress = Progress(output)
        progress.thread.start()
        try:
            with stop_on_signal(progress):
                progress.say("Starting a fresh solo Bonsai investigation of the two checkpoints.")
                session = run_team(
                    output / "config.json", COLD_MODEL, case, output / "session", exploratory=True
                )
                record.update(investigation_phase=session["phase"], termination=session.get("termination"))
                if session.get("selection") is None:
                    record["phase"] = "no_submission"
                else:
                    progress.phase = record["phase"] = "checking"
                    screen.save(output / "run.json", record)
                    progress.say(
                        "Auditing the submitted patch, replaying its program and checking reserved questions."
                    )
                    control = ExecutionControl(
                        stop_path=output / "EVALUATION_STOP",
                        deadline_unix_seconds=time.time() + evaluation_seconds,
                    )
                    result = grade(output / "session", case, output / "evaluation", registration, control)
                    record["phase"] = (
                        "graded" if result["strategy_replay"]["exact_weights"] else "replay_failed"
                    )
        except ControlledInterrupt as error:
            record.update(phase="interrupted", reason=error.evidence)
        except BaseException as error:
            record.update(phase="failed", error=str(error))
            (output / "error.txt").write_text(traceback.format_exc())
            raise
        finally:
            screen.save(output / "run.json", record)
            progress.say(record["phase"])
            progress.close()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--measure"]:
        measure(Path(sys.argv[2]).resolve(), int(sys.argv[3]), sys.argv[4])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("cases_root", type=Path)
        parser.add_argument("output", type=Path)
        parser.add_argument("--reserve-screen", type=Path, action="append", default=[])
        parser.add_argument(
            "--repair-assignment",
            action="store_true",
            help="Ask the investigator to find, test and submit a weight repair.",
        )
        args = parser.parse_args()
        run(args.cases_root, args.output, args.reserve_screen, repair_assignment=args.repair_assignment)
