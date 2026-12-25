"""Check, run, safely resume or inspect the local matched edit study."""

import argparse
import json

from quiblet import investigator as gen
from quiblet.learning import status, study
from quiblet.supervision import fingerprint
from tools.edit_study import design, runner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="Validate the registered inputs without starting jobs")
    run = commands.add_parser("run", help="Start a new study or resume that exact registration")
    run.add_argument("--name", required=True, help="Local output suffix for artifacts/edit-study-NAME")
    for action in (check, run):
        action.add_argument(
            "--workspace",
            action="store_true",
            help="Compare workspaces on the saved query adapter without training",
        )
    inspect = commands.add_parser("status", help="Inspect a study without loading models")
    inspect.add_argument("--name", default="20261224", help="Study suffix (default 20261224)")
    args = parser.parse_args()
    if args.command == "run":
        print(runner.run(args.name, workspace=args.workspace)["successes"])
    elif args.command == "status":
        root = design.output(args.name)
        if not (root / "registration.json").is_file():
            parser.error(f"No registered study at {root}")
        report = status.status(root)
        folder = root / "jobs/fit/update"
        if folder.exists():
            report["cached_decisions"] = len(list(folder.glob("features-*.safetensors")))
        if (folder / "fit.json").exists():
            fit = gen.read(folder / "fit.json")
            totals = report["totals"]
            totals["update_worker_seconds"] = fit["worker_seconds"]
            totals["mlx_peak_bytes"] = max(totals.get("mlx_peak_bytes", 0), fit["mlx_peak_bytes"])
            report["updates"] = {arm: len(r["history"]) for arm, r in fit["runs"].items()}
        print(json.dumps(report, indent=2))
    else:
        with study.isolated_teacher_key():
            plan = design.workspace_plan() if args.workspace else design.preflight()
        print(json.dumps(dict(plan_sha256=fingerprint(plan), jobs=[j["id"] for j in plan["jobs"]]), indent=2))


if __name__ == "__main__":
    main()
