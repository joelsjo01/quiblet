"""Replay frozen investigator submissions without opening the reserved checker."""

import json
import zipfile
from pathlib import Path

from .cases import digest, read_json
from .learning import assessment, cases
from .supervision import fingerprint


def _admit(case):
    """Derive the evidence scope from the pinned case, never from an arm's prediction."""
    from . import causal_case

    if case.get("split") != "development":
        raise ValueError("Harness comparisons are development only")
    directory = Path(case["directory"])
    path = directory / "private.json"
    if not directory.is_absolute() or path.is_symlink() or digest(path) != case["private_sha256"]:
        raise ValueError("Harness case differs from registration")
    private = read_json(path)
    if Path(private["bundle"]).resolve() != directory.resolve() / "bundle":
        raise ValueError("Public bundle does not belong to this case")
    screen = "screen" in private
    if "panel" in case or "panel_sha256" in case:
        # A broken or mismatched independent panel must never fall back to a public replay.
        if screen:
            return "independent", cases.require_screen_qualification(case), True
        cases.load_panel(case)
        return "independent", causal_case.require_qualification(path), False
    if set(case) != cases.LABELS | {"directory", "private_sha256"}:
        raise ValueError("Expected registered development case metadata")
    if screen:
        rows = cases.public_screen_rows(case)
        return "public", fingerprint({"case": case, "public_rows": rows}), True
    if private["healthy"] is True:
        if private.get("standalone_healthy") is not True:
            raise ValueError("Use a qualified standalone healthy control")
        return "healthy", causal_case.require_qualification(path), False
    return "public", causal_case.require_qualification(path), False


def require_case(case):
    """Return the permitted assessment scope and any screen receipt for Episode.start."""
    scope, receipt, screen = _admit(case)
    return scope, receipt if screen else None


def validate_cohort(entries):
    """Check interactions between admitted cases, including those with no learning panel."""
    if not entries or any(c.get("split") != "development" for c in entries):
        raise ValueError("Harness comparisons are development only")
    registered = [c for c in entries if "panel" in c]
    if registered:
        cases.validate_plan({"version": 1, "cases": registered})
    if len(entries) == 1 or len(entries) == len(registered):
        return

    pairs, inputs = set(), []
    for entry in entries:
        path = Path(entry["directory"]) / "private.json"
        private = read_json(path)
        bundle = path.parent / "bundle/case.json"
        if digest(path) != entry["private_sha256"] or digest(bundle) != private["bundle_sha256"]:
            raise ValueError("Harness cohort changed during admission")
        files = read_json(bundle)["files"]
        weights = set()
        for role in ("reference", "updated"):
            shards = sorted(
                v for k, v in files.items() if Path(k).parent == Path(role) and k.endswith(".safetensors")
            )
            if not shards:
                raise ValueError("Missing checkpoint weights")
            weights.add(fingerprint(shards))
        pair = frozenset(weights)
        if pair in pairs:
            raise ValueError("Repeated checkpoint pair in harness cohort")
        pairs.add(pair)
        inputs.append((private, files["updated/tokenizer.json"], entry))

    # Only identities leave the host-side partition checks. Never open screen
    # answers or run the protected checker to establish disjointness.
    public, protected, independent = set(), set(), set()
    for private, tokenizer, entry in inputs:
        panel = cases.load_panel(entry) if "panel" in entry else None
        if "screen" in private:
            source = cases._screen_partitions(Path(private["screen"]["directory"]), tokenizer)
            public.update(source["development"])
            protected.update(source["heldout"])
            if panel:
                extra = cases._screen_partitions(Path(panel["screen"]), tokenizer)
                independent.update(extra["development"])
                protected.update(extra["heldout"])
        else:
            parts = cases._causal_parts(private, panel or {"rows": []})
            destinations = {
                "fit": public,
                "verify": public,
                "qualification": protected,
                "protected": protected,
                "check": independent,
            }
            for name, rows in parts.items():
                destinations[name].update(cases._question_keys(rows))
            for name, key in cases._rendered_keys(private, parts):
                destinations[name].add(key)
    if not public.isdisjoint(protected):
        raise ValueError("A protected question overlaps a public harness example")
    if not public.isdisjoint(independent) or not protected.isdisjoint(independent):
        raise ValueError("An independent panel overlaps another harness case")


def _require_frozen_start(session, record, scope):
    # The auditor checks every worker request, including ones whose generation
    # was interrupted before the worker could return its own policy receipt.
    meta = record.get("learning", {})
    policy = meta.get("policy") or {}
    if (
        meta.get("actor") != "student"
        or meta.get("capture") is not False
        or meta.get("start_turn") != 0
        or record.get("branch_origin")
        or record.get("study_kind")
        or policy.get("adapter") is not None
        or not record["model_manifest_sha256"]
        or policy.get("sha256") != record["model_manifest_sha256"]
    ):
        raise ValueError("Expected a fresh frozen investigator start")
    with zipfile.ZipFile(session.parent / "source.zip") as archive:
        config = json.loads(archive.read("config.json"))
    if config.get("learning_offline") is not True or (scope == "healthy" and config.get("repair_assignment")):
        raise ValueError("Harness runs must be offline and healthy assignments must be neutral")


def assess_attempt(session, case, output, *, control=None):
    """Verify one fresh, unaided development attempt. Public replay has no repair label."""
    if case.get("split") != "development":
        raise ValueError("Harness comparisons are development only")

    def evaluate(session, output, control, result):
        scope, receipt, screen = _admit(case)
        result.update(scope=scope, qualification_sha256=receipt, success=None if scope == "public" else False)
        record = assessment._audit_session(session, case, result, control, screen=screen)
        _require_frozen_start(session, record, scope)
        bundle = Path(case["directory"]) / "bundle"
        patch = assessment._replay_selection(record, bundle, output, control, result)
        if patch is None:
            return
        if scope == "independent":
            result.update(assessment._check_weights(case, patch, output, control))
        elif scope == "healthy":
            # An explicit empty submission demonstrates abstention. A stop or
            # a nonempty edit never earns that label, even for an identity edit.
            result.update(status="graded", abstained=result["empty_patch"], success=result["empty_patch"])
        else:
            result.update(status="replayed")

    return assessment._assess_attempt(
        session, case, output, control=control, assisted=False, evaluate=evaluate
    )
