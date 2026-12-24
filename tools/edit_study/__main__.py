"""Check, run, safely resume or inspect the local matched edit study."""

import argparse
import json

from quiblet import investigator as gen
from quiblet.learning import status, study
from quiblet.supervision import fingerprint
from tools.edit_study import design, runner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "run", "status"))
    command = parser.parse_args().command
    if command == "run":
        print(runner.run()["successes"])
    elif command == "status":
        report = status.status(design.OUTPUT)
        folder = design.OUTPUT / "jobs/fit/update"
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
            plan = design.preflight()
        print(json.dumps(dict(plan_sha256=fingerprint(plan), jobs=[j["id"] for j in plan["jobs"]]), indent=2))


if __name__ == "__main__":
    main()
