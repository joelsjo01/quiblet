"""Check, run, resume or inspect the local corrective study."""

import argparse
import json

from quiblet.learning import status, study
from quiblet.supervision import fingerprint
from tools.corrective_sft import runner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "run", "status"))
    command = parser.parse_args().command
    if command == "run":
        runner.run()
        print(runner.OUTPUT / "report.json")
    elif command == "status":
        print(json.dumps(status.status(runner.OUTPUT), indent=2))
    else:
        with study.isolated_teacher_key():
            plan, clean = runner.preflight()
        print(
            json.dumps(
                dict(
                    plan_sha256=fingerprint(plan), original=len(clean), jobs=[j["id"] for j in plan["jobs"]]
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
