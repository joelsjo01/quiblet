"""Validate, start or resume an offline-first Bonsai learning study."""

import argparse
import json
from pathlib import Path

from ..investigator import read, verify_model
from .plan import resolve
from .study import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    progress = sub.add_parser("status", help="Read recorded progress and costs without starting a worker")
    progress.add_argument("output", type=Path)
    check = sub.add_parser("check", help="Validate the plan, split assignments and job graph without running")
    start = sub.add_parser("run", help="Run or resume an unchanged, authorized study")
    for p in (start, check):
        p.add_argument("plan", type=Path)
    start.add_argument("output", type=Path)
    start.add_argument(
        "--append-jobs",
        action="store_true",
        help="Append jobs to a completed study without changing existing jobs or inputs",
    )
    start.add_argument(
        "--allow-paid-teacher",
        action="store_true",
        help="Authorize hosted training calls under the configured, verified remaining budgets",
    )
    start.add_argument(
        "--renew-teacher-terms",
        type=Path,
        help="Apply reviewed billing terms to unfinished hosted jobs in a registered study",
    )
    args = parser.parse_args()
    if args.action == "status":
        from .status import status

        print(json.dumps(status(args.output), indent=2))
        return
    plan = resolve(args.plan, resume=args.action == "run" and (args.output / "registration.json").exists())
    if args.action == "check":
        verify_model(plan["model"], plan["config"]["models"]["qwen"])
        print(f"Validated {len(plan['jobs'])} jobs. No teacher calls or model execution.")
        return
    renewal = read(args.renew_teacher_terms) if args.renew_teacher_terms else None
    run(plan, args.output, allow_hosted=args.allow_paid_teacher, extend=args.append_jobs, renewal=renewal)
    print(args.output / "study.json")


if __name__ == "__main__":
    main()
