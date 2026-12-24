"""Check, run, safely resume or inspect the nine local Phase 1 investigations."""

import argparse
import json

from quiblet.learning import status, study
from quiblet.supervision import fingerprint
from tools.policy_screen import runner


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
            plan = runner.preflight()
        print(json.dumps(dict(plan_sha256=fingerprint(plan), jobs=plan["jobs"]), indent=2))


if __name__ == "__main__":
    main()
