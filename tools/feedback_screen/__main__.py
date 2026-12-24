"""Verify, start, resume or inspect the six local feedback trials."""

import argparse
import json

from quiblet.learning import status, study
from quiblet.supervision import fingerprint
from tools.feedback_screen import runner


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
            spec = runner.preflight()
        print(json.dumps(dict(plan_sha256=fingerprint(spec), jobs=spec["jobs"]), indent=2))


if __name__ == "__main__":
    main()
