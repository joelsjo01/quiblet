"""Audit completed public TactLM comparisons and print per-start evidence, without inference."""

import argparse
import json
from pathlib import Path

from quiblet import (
    continuity,
    harness,
    harness_diagnostics,
    harness_metrics,
    harness_plan,
    investigator as gen,
    research_investigator as flow,
    team_audit,
)
from quiblet.learning import assessment, journal
from quiblet.supervision import fingerprint


def _prefix(root, registration, identity, case):
    actions = registration["plan"].get("prefix")
    if not actions:
        return None
    meta = dict(harness._metadata(registration, case, 1), assisted=True, max_turns=len(actions))
    folder = root / "prefix"
    state = journal._committed(folder, fingerprint([identity, meta, actions]))["snapshot"]
    if harness_diagnostics.seal(folder / "session") != state:
        raise ValueError("Scripted start changed")
    return state


def _tests(record, session, prefix, initial, final):
    bundle = session / "case"
    sizes = {split: len(gen.read(bundle / (split + ".json"))) for split in ("fit", "verify")}
    for turn in record["turns"]:
        if not turn["actions"] or turn["actions"][0]["action"] != "test":
            continue
        obs = turn["observations"][0]
        if not obs.get("valid"):
            continue
        number = obs["test"]
        test = record["tests"][number]
        strategy, patch = test["strategy"], test["patch"]
        files = {k: v for k, v in test["files"].items() if k.endswith(".py")}
        source = test["files"][strategy]
        splits = {s: continuity._test_counts(obs["development"]["scores"][s]["totals"]) for s in sizes}
        yield {
            "test": number,
            "student_turn": turn["turn"] - prefix + 1 if turn["turn"] >= prefix else None,
            "strategy": strategy,
            "source_sha256": source,
            "python_tree_sha256": fingerprint(files),
            "same_source_as_prefix": initial.get(strategy) == source,
            "same_source_as_final": final.get(strategy) == source,
            "same_python_tree_as_prefix": files == initial,
            "same_python_tree_as_final": files == final,
            "patch_sha256": test["patch_sha256"],
            "nonempty": not test["validation"]["empty"],
            "weights_changed": not assessment._unchanged(bundle, patch),
            "test_seconds": test["wall_seconds"],
            "public_limit_per_split": test.get("public_limit_per_split"),
            "full": all(splits[s]["questions"] == sizes[s] for s in sizes),
            **splits,
        }


def _check_replay(grade, selection):
    """Verify the saved replay without executing the submitted Python."""
    from safetensors import safe_open

    from quiblet.checkpoint_screen import tensor_digest

    original = flow.relative_file(grade, "patch.safetensors")
    files = {k: v for k, v in selection["files"].items() if k.endswith(".py")}
    program = grade / "program"
    if (
        program.is_symlink()
        or selection["strategy"] not in files
        or flow.tree_identity(program) != files
        or gen.sha(original) != selection["patch_sha256"]
    ):
        raise ValueError("Selected program or frozen patch changed")
    with safe_open(original, framework="np") as tensors:
        names = sorted(tensors.keys())
    expected = {
        "test": selection["test"],
        "strategy": selection["strategy"],
        "files": files,
        "patch": str(original),
        "patch_sha256": selection["patch_sha256"],
        "validation": {
            "sha256": selection["patch_sha256"],
            "bytes": original.stat().st_size,
            "names": names,
            "empty": not names,
        },
    }
    if fingerprint(gen.read(flow.relative_file(grade, "freeze.json"))) != fingerprint(expected):
        raise ValueError("Freeze receipt differs from selected program or patch")

    replay = gen.read(flow.relative_file(grade, "replay.json"))
    receipt = team_audit._execution(grade, replay["execution"], grade / "replay/execution")
    submission = flow.relative_file(grade, "replay/work/_submission.json")
    patch = flow.relative_file(submission.parent, gen.read(submission)["patch"])
    if (
        receipt.get("status") != "ok"
        or receipt.get("returncode") != 0
        or not {"source_sha256", "bootstrap_sha256", "sandbox_profile_sha256", "stdout", "stderr"}
        <= receipt.keys()
        or receipt.get("network_allowed") is not False
        or receipt.get("fork_allowed") is not False
        or replay["patch"] != str(patch)
        or gen.sha(patch) != replay["patch_sha256"]
    ):
        raise ValueError("Replay execution or submitted patch changed")
    # Safetensors can serialize identical tensors in a different order.
    if replay["patch_sha256"] != selection["patch_sha256"]:
        with safe_open(original, framework="np") as a, safe_open(patch, framework="np") as b:
            if a.keys() != b.keys() or any(
                tensor_digest(original, k) != tensor_digest(patch, k) for k in a.keys()
            ):
                raise ValueError("Replay weights differ from selected tensors")


def _evidence(row, record, session):
    metrics = harness_metrics.trace_metrics(record)
    if metrics != row["metrics"]:
        raise ValueError("Recorded metrics disagree with committed turns")
    outcome, meta = row["outcome"], record["learning"]
    prefix = metrics["prefix_turns"]
    history = record["turns"]
    initial = history[prefix - 1]["python_sources"] if prefix else {}
    final = history[-1]["python_sources"] if history else {}
    tests = list(_tests(record, session, prefix, initial, final))
    selection = record["selection"]
    selected = None
    if selection is not None:
        chosen = next(t for t in tests if t["test"] == selection["test"])
        selected = {k: v for k, v in chosen.items() if k not in ("fit", "verify")}
    if (
        outcome["scope"] != "public"
        or outcome["success"] is not None
        or outcome["assisted"] != meta["assisted"]
        or outcome["submitted"] != bool(selection)
        or outcome["termination"] != record["termination"]
    ):
        raise ValueError("Outcome differs from the public session")
    if prefix:
        if outcome["status"] != "diagnostic" or outcome["replayed"]:
            raise ValueError("Unexpected credit on an assisted branch")
    else:
        grade = session.parent / "grade"
        if (
            gen.read(grade / "assessment.json") != outcome
            or outcome["session_sha256"] != gen.sha(session / "session.json")
            or selection
            and any(outcome[k] != selection[k] for k in ("test", "patch_sha256"))
        ):
            raise ValueError("Public assessment or selected version changed")
        if outcome["replayed"]:
            _check_replay(grade, selection)
    # Harness milestones use absolute zero-based turns. A later test cannot confirm
    # a source at an earlier cutoff until it actually ran successfully.
    first = {
        k: {"turn": v["turn"] - prefix + 1, "seconds": v["elapsed_seconds"]} if v else None
        for k, v in metrics["first"].items()
    }
    reached = {
        str(n): [k for k, hit in harness_metrics._within(metrics, n).items() if hit] for n in (6, 8, 12)
    }
    return {
        "arm": row["arm"],
        "seed": row["seed"],
        "assisted": meta["assisted"],
        "prefix_turns": prefix,
        "student_turns": metrics["turns"],
        "max_turns": meta["max_turns"],
        "first_student_prompt_sha256": history[prefix]["prompt_tokens_sha256"] if metrics["turns"] else None,
        "completed_decisions": sum(
            g.get("finish_reason") == "stop" and not g.get("supervision")
            for g in record["generations"][prefix:]
        ),
        "turns_with_calls": sum(bool(t["actions"]) for t in history[prefix:]),
        "termination": record["termination"],
        "deadline_reached": record["termination"] == "session_deadline",
        "wall_limit_seconds": meta["wall_seconds"],
        "elapsed_seconds": row["elapsed_seconds"],
        "assessment_seconds": outcome.get("assessment_seconds"),
        "first": first,
        "reached_by_student_turn": reached,
        "prefix_sources": initial,
        "final_sources": final,
        "student_valid_tests": [t["test"] for t in tests if t["student_turn"] is not None],
        "valid_tests": tests,
        "selected": selected,
        "replayed": outcome["replayed"],
        "status": outcome["status"],
        "reason": outcome.get("reason"),
        **{
            k: metrics[k]
            for k in (
                "test_calls",
                "action_errors",
                "malformed_turns",
                "failed_executions",
                "repeated_reads",
                "rebuilds",
                "investigation_seconds",
                "generation_seconds",
                "first_token_seconds",
                "interrupted_generations",
                "prompt_tokens",
                "cached_tokens",
                "output_tokens",
            )
        },
    }


def analyze(directory):
    root = Path(directory).resolve()
    registration = gen.read(root / "registration.json")
    progress = gen.read(root / "progress.json")
    identity, jobs, plan = fingerprint(registration), registration["schedule"], registration["plan"]
    if (
        progress["identity"] != identity
        or progress["phase"] != "complete"
        or progress["completed"] != len(jobs)
        or progress["total"] != len(jobs)
    ):
        raise ValueError("Expected a complete, unchanged registration")
    (case,) = plan["cases"]
    if plan["cases"] != harness_plan.opening_pilot(case["directory"])["cases"] or registration["scopes"] != {
        case["id"]: "public"
    }:
        raise ValueError("Expected only the public TactLM development case")
    if any(value != registration[key] for key, value in harness_plan.resolve(plan).items()):
        raise ValueError("Registered comparison inputs changed")
    prefix = _prefix(root, registration, identity, case)
    chain = fingerprint([identity, prefix])
    rows, starts = [], []
    for i, job in enumerate(jobs):
        folder = root / f"attempt-{i:03d}"
        session, arm = folder / "session", job["arm"]
        config = harness._config_file(root, arm)
        meta = harness._metadata(registration, case, job["seed"], prefix, arm=arm)
        row = journal._committed(folder, fingerprint([identity, job, meta]))
        if row["session"] != str(session) or gen.read(config) != registration["configs"][arm]:
            raise ValueError("Attempt location or configuration changed")
        record = team_audit.verify_session(session)
        harness._check_start(record, registration, job, meta, config)
        start = _evidence(row, record, session)
        workspace = session / "workspace"
        if (
            not workspace.is_dir()
            or workspace.is_symlink()
            or start["final_sources"]
            != {
                name: digest
                for name, digest in flow.tree_identity(workspace, skip_benchmark_cache=True).items()
                if name.endswith(".py")
            }
        ):
            raise ValueError("Final Python workspace changed")
        starts.append(start)
        rows.append(row)
        chain = fingerprint([chain, row])
    expected = {
        "identity": identity,
        "chain": chain,
        "attempts": rows,
        "comparisons": harness.summarize(registration, rows),
        "preparation_seconds": registration["preparation_seconds"],
        "prefix_seconds": prefix["elapsed_seconds"] if prefix else 0,
    }
    if progress["chain"] != chain or gen.read(root / "report.json") != expected:
        raise ValueError("Published report or progress chain differs from the journal")
    return {
        "directory": str(root),
        "identity": identity,
        "case": case["id"],
        "scope": "public",
        "preparation_seconds": expected["preparation_seconds"],
        "prefix_seconds": expected["prefix_seconds"],
        "starts": starts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparisons", nargs="+", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            {
                "interpretation": "Public development evidence only. Turns start at one after setup. "
                "Null test turns are scripted. Counts show observed and eligible questions. "
                "Replay checks reproducibility only.",
                "comparisons": [analyze(root) for root in args.comparisons],
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
