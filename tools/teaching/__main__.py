"""Collect supervised decisions from controlled comparisons and real student prefixes."""

import argparse
import json

from quiblet.learning import journal, study
from quiblet.supervision import fingerprint
from tools.edit_study import design
from tools.teaching.runner import TeachingStudy, plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = design.output(args.name)
    with study.isolated_teacher_key():
        spec = plan()
        print(
            json.dumps(
                dict(plan_sha256=fingerprint(spec), jobs=len(spec["jobs"]), cases=len(spec["cases"]["cases"]))
            ),
            flush=True,
        )
        if args.check:
            return
        root.mkdir(mode=0o700, exist_ok=True)
        if not (root / "registration.json").exists():
            journal.check_initial_output(root, spec["config"])
        with journal.locked_output(root):
            if (root / "extensions.json").exists():
                raise ValueError("Unexpected collection extension")
            report = TeachingStudy(spec, root).execute()
        print(json.dumps({k: v for k, v in report["mixture"].items() if k != "review"}, indent=2))


if __name__ == "__main__":
    main()
