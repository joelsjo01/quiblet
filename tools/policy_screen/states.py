"""Preserve private, continuation-ready training states without altering a scored attempt."""

import time

from quiblet import automatic_tests, investigator as gen
from quiblet.learning import branches
from quiblet.learning.rollout import Episode
from quiblet.supervision import fingerprint

# Space out examples of continued exploration. Reserve separate slots for late tests and fixes.
MILESTONES = (4, 12, 32, 64, 128, 256)
LIMITS = {"error": 2, "malformed": 1, "script": 1, "strategy": 4, "failed_test": 3, "valid_test": 3}


def _reasons(record, saved, scan):
    turns = record["turns"]
    row = turns[-1]
    reasons = ["progress"] if len(turns) in MILESTONES else []
    if not row["actions"]:
        reasons.append("malformed")
    elif row["actions"][0]["action"] == "test":
        reasons.append("valid_test" if row["observations"][0].get("valid") else "failed_test")
    elif any(
        o.get("type") == "action_error"
        or o.get("status") in ("execution_error", "memory_exceeded", "timeout")
        for o in row["observations"]
    ):
        reasons.append("error")
    if scan and row["python_sources"]:
        reasons.append("strategy" if scan["strategies"] else "script")
    return [r for r in reasons if r == "progress" or sum(r in item["reasons"] for item in saved) < LIMITS[r]]


def _index(folder):
    return [gen.read(p) for p in sorted(folder.glob("*/state.json"))]


def annotated(folder, record):
    """Reconstruct strategy milestones for reporting only, outside the student's conversation."""
    turns, previous = [], {}
    for row in record["turns"]:
        current = row["python_sources"]
        if previous != current:
            scan = gen.read(folder / "scans" / f"{row['turn']:03}.json")
            if scan != automatic_tests.scan(folder / "session", previous, current, recorded=scan):
                raise ValueError("Archived Python sources changed")
            row = dict(row, strategy_scan=scan)
        turns.append(row)
        previous = current
    return dict(record, turns=turns)


def verify(folder, record):
    """Check that the archived copies still match the exact scored prefixes."""
    saved = _index(folder)
    for item in saved:
        n = item["turns"]
        path = folder / f"{n:03}" / "session"
        if (
            not 0 < n <= len(record["turns"])
            or item["prefix_sha256"] != fingerprint(record["turns"][:n])
            or item["state_sha256"] != fingerprint(branches.mutable_state(path))
            or item["policy_sha256"] != record["learning"]["policy"]["sha256"]
            or item["case_sha256"] != record["learning"]["case_sha256"]
            or item["config_sha256"] != record["config_sha256"]
            or item["deadline"] != record["learning"]["deadline"]
            or item["prefix_seed"] != record["learning"]["arm_seed"]
            or item["remaining_turns"] != record["learning"]["max_turns"] - n
            or item["remaining"] <= 0
            or gen.read(path / "session.json")["branch_origin"]["session_sha256"] != item["origin_sha256"]
        ):
            raise ValueError("Changed training state or scored history")
    return saved


class CollectingEpisode(Episode):
    """The ordinary student loop plus host-only copies after the durable turn commit."""

    def after_turn(self):
        super().after_turn()
        record = self.record
        n = len(record["turns"])
        previous = record["turns"][-2]["python_sources"] if n > 1 else {}
        current = record["turns"][-1]["python_sources"]
        scan = None
        if previous != current:
            # Archive changed code passively. Never import it or generate a test call.
            scan = automatic_tests.scan(self.output, previous, current)
            scans = self.output.parent / "scans"
            scans.mkdir(exist_ok=True)
            gen.write(scans / f"{n - 1:03}.json", scan, replace=False)
        remaining = int(self.meta["wall_seconds"] - record["active_wall_seconds"])
        if (
            record["phase"] not in ("developing", "paused")
            or record["pending"]
            or record["interruptions"]
            or record["selection"] is not None
            or record["generations"][-1].get("finish_reason") != "stop"
            or remaining <= 0
        ):
            return
        if (
            self.meta["split"] != "train"
            or self.meta["actor"] != "student"
            or self.meta["start_turn"]
            or self.meta["assisted"]
            or self.meta["capture"]
            or record["research"]
        ):
            raise ValueError("Only fresh unaided training starts can supply states")
        started = time.monotonic()
        folder = self.output.parent / "states"
        reasons = _reasons(record, _index(folder), scan)
        if not reasons:
            return

        # Relocate receipts exactly once while the original workspace still exists.
        # The paused copy is separate from the scored run and carries its true historical cwd.
        target = folder / f"{n:03}"
        target.mkdir(parents=True)
        origin = dict(directory=str(self.output), turns=n, **branches.mutable_state(self.output))
        clone = target / "session"
        branches._copy_verified(origin, clone)
        receipt = dict(
            turns=n,
            reasons=reasons,
            origin_sha256=origin["session_sha256"],
            prefix_sha256=fingerprint(record["turns"]),
            state_sha256=fingerprint(branches.mutable_state(clone)),
            config_sha256=record["config_sha256"],
            policy_sha256=self.meta["policy"]["sha256"],
            case_sha256=self.meta["case_sha256"],
            remaining=remaining,
            remaining_turns=self.meta["max_turns"] - n,
            deadline=self.meta["deadline"],
            prefix_seed=self.meta["arm_seed"],
            copy_seconds=time.monotonic() - started,
        )
        gen.write(target / "state.json", receipt, replace=False)
