"""Run an open investigation on the prepared tool-use pair that failed repair qualification."""

import argparse
from pathlib import Path
import traceback

from . import investigator as gen
from .causal_case import load_private
from .overnight import COLD_CONFIG, COLD_MODEL, Progress, exclusive_run, stop_on_signal
from .supervision import ExecutionControl
from .team_investigator import run_team


def run(cases_root, failed_receipt, output):
    from .exploratory_grading import grade

    root, receipt, output = (Path(p).resolve() for p in (cases_root, failed_receipt, output))
    with exclusive_run():
        settings = gen.read(COLD_CONFIG)
        gen.verify_model(COLD_MODEL, settings["models"]["qwen"])
        failed = gen.read(receipt)
        old_manifest = receipt.with_name("private.json")
        old = gen.read(old_manifest)
        update, info = load_private(root / "update/private.json")
        healthy, _ = load_private(root / "healthy/private.json")
        if (failed["result"]["status"] != "fail" or failed["private_sha256"] != gen.sha(old_manifest)
                or any(old[key] != update[key] for key in ("models", "qualification_sha256", "check_sha256", "contract"))
                or update["healthy"] or not healthy["healthy"]
                or set(info.get("fit_summary", {})) != {"parallel_calls", "tool_selection"}):
            raise ValueError("Expected the prepared public tool-use pair and its original failed qualification")
        output.mkdir(parents=True, exist_ok=False)
        settings["study_kind"] = "exploratory_improvement"
        settings["interpretation"] = "Open investigation of the updated model with the original for comparison."
        settings.pop("overnight")  # The independent grade runs after the investigation with its own stop file.
        gen.write(output / "config.json", settings)
        record = {"study_kind": settings["study_kind"], "phase": "investigation",
                  "goal": settings["interpretation"], "failed_qualification_sha256": gen.sha(receipt),
                  "case_manifests": {k: gen.sha(root / k / "private.json") for k in ("update", "healthy")},
                  "investigation_wall_limit_seconds": settings["supervision"]["wall_seconds"], "paid_usd": 0}
        gen.write(output / "run.json", record)
        progress = Progress(output)
        progress.thread.start()
        try:
            with stop_on_signal(progress):
                progress.say("Starting one solo Bonsai investigation. The 24-hour clock begins when its workspace is ready.")
                session = run_team(output / "config.json", COLD_MODEL, root / "update", output / "session",
                                   exploratory=True)
                record["investigation_phase"] = session["phase"]
                if session.get("selection") is None:
                    record["phase"] = "no_submission"
                    progress.say("Investigation ended without a submission.")
                else:
                    progress.phase = record["phase"] = "checking"
                    gen.write(output / "run.json", record)
                    progress.say("Checking the frozen submission on unseen questions and the healthy control.")
                    for name, digest in record["case_manifests"].items():
                        if gen.sha(root / name / "private.json") != digest:
                            raise ValueError("Registered case changed during investigation")
                    result = grade(output / "session", root, output / "evaluation",
                                   control=ExecutionControl(stop_path=output / "EVALUATION_STOP"))
                    statuses = {name: row["status"] for name, row in result["cases"].items()}
                    record["evaluation"] = statuses
                    record["phase"] = ("graded" if all(statuses.get(k) == "measured" for k in ("update", "healthy"))
                                       else "checking_incomplete")
        except BaseException as error:
            record.update(phase="failed", error=str(error))
            (output / "error.txt").write_text(traceback.format_exc())
            raise
        finally:
            gen.write(output / "run.json", record)
            progress.say(record["phase"])
            progress.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases_root", type=Path)
    parser.add_argument("failed_receipt", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.cases_root, args.failed_receipt, args.output)
