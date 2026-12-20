"""Check or execute the reviewed offline supervised pilot."""

import argparse
import json

from tools.paired_sft import pilot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "run"])
    args = parser.parse_args()
    if args.action == "check":
        spec, manifest, _ = pilot.preflight()
        print(
            json.dumps(
                dict(
                    plan_sha256=pilot.fingerprint(spec),
                    release_sha256=pilot.fingerprint(spec["paired"]["sources"]),
                    manifest_sha256=spec["paired"]["manifest"],
                    cases=manifest["training_cases"],
                    arms=manifest["arms"],
                    two_test_choices=len(spec["paired"]["choices"]),
                    queue=spec["jobs"],
                    controls=spec["paired"]["controls"],
                ),
                indent=2,
            )
        )
    else:
        pilot.run()
        print(pilot.OUTPUT / "report.json")


if __name__ == "__main__":
    main()
