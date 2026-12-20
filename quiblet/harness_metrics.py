"""Descriptive measurements for a single frozen-investigator case.

The controller owns session integrity and the checker owns outcomes. A tool call,
public test or replay on its own cannot establish a selective repair.
"""

from collections import Counter
from math import isfinite

_EVENTS = (
    "python_source",
    "tested_source",
    "workspace_patch",
    "benchmark",
    "test",
    "valid_test",
    "unlimited_test",
    "measured_patch",
    "submission",
)


def _sources(files):
    return tuple(sorted((k, v) for k, v in files.items() if k.endswith(".py")))


def trace_metrics(record):
    """Project committed turns only. Resource totals include interrupted generations.

    Event times are end-of-turn observations. Older sessions lack these clocks,
    so preserve their turn indices without inventing timestamps from decode time.
    """
    prefix = record.get("learning", {}).get("start_turn", 0)
    history = record.get("turns", [])
    if type(prefix) is not int or not 0 <= prefix <= len(history):
        raise ValueError("Invalid continuation start")
    turns, generations = history[prefix:], record.get("generations", [])[prefix:]
    inherited = history[prefix - 1] if prefix else {}
    briefing = inherited.get("briefing")
    tests = record.get("tests", [])
    first = dict.fromkeys(_EVENTS)
    pages, patches, programs = set(), set(), set()
    snapshots = {}
    workers = []
    counts = Counter()
    repeated_seconds = 0.0
    confirmed = None
    for i, turn in enumerate(turns):

        def reached(name, when=turn):
            if first[name] is None or when["turn"] < first[name]["turn"]:
                first[name] = {"turn": when["turn"], "elapsed_seconds": when.get("elapsed_seconds")}

        if briefing is not None and turn.get("briefing") is not None and briefing != turn["briefing"]:
            counts["rebuilds"] += 1
        briefing = turn.get("briefing")
        files = turn.get("python_sources", {})
        if any(inherited.get("python_sources", {}).get(k) != v for k, v in files.items()):
            reached("python_source")
            snapshots.setdefault(_sources(files), turn)
        if any(c["after"] and c["call"] is not None for c in turn.get("patch_changes", ())):
            reached("workspace_patch")
        actions, observations = turn["actions"], turn["observations"]
        counts["actions"] += len(actions)
        if not actions:
            counts["malformed_turns"] += any(o.get("type") == "action_error" for o in observations)
            continue
        repeats = 0
        for action, obs in zip(actions, observations, strict=True):
            name = action["action"]
            if obs.get("status") == "not_executed":
                counts["skipped_calls"] += 1
                continue
            if name == "test":
                reached("test")
                counts["test_calls"] += 1
                if "test" in obs:
                    workers.append(tests[obs["test"]]["execution"])
            if obs.get("type") == "action_error":
                counts["action_errors"] += 1
            elif name == "read" and "text" in obs:
                key = (action["path"], obs["offset"], obs["sha256"], obs["text"])
                counts["read_pages"] += 1
                repeats += key in pages
                pages.add(key)
            elif name in ("run", "python", "terminal"):
                counts["executions"] += 1
                counts["failed_executions"] += obs["status"] != "ok"
                if "command" in obs:
                    workers.append(record["commands"][obs["command"]])
            elif name == "benchmark" and "result" in obs:
                reached("benchmark")
                reached("measured_patch")
                patches.add(obs["patch_sha256"])
                counts["benchmarks"] += 1
            elif name == "test" and obs.get("valid"):
                test = tests[obs["test"]]
                reached("valid_test")
                reached("measured_patch")
                counts["valid_tests"] += 1
                if test.get("public_limit_per_split") is None:
                    reached("unlimited_test")
                patches.add(test["patch_sha256"])
                sources = _sources(test["files"])
                programs.add((test["strategy"], sources))
                # Attribute only exact Python trees that later ran successfully.
                if sources in snapshots and snapshots[sources]["turn"] < turn["turn"]:
                    reached("tested_source", snapshots[sources])
                    if confirmed is None:
                        confirmed = turn["turn"]
            elif name == "finish" and obs.get("status") == "finished":
                reached("submission")
        counts["repeated_reads"] += repeats
        if repeats == len(actions):
            counts["repeated_read_turns"] += 1
            repeated_seconds += generations[i]["total_seconds"]

    first_tokens = [t["first_token_seconds"] for t in turns if "first_token_seconds" in t]
    keys = (
        "actions",
        "rebuilds",
        "malformed_turns",
        "skipped_calls",
        "action_errors",
        "read_pages",
        "repeated_reads",
        "repeated_read_turns",
        "executions",
        "failed_executions",
        "benchmarks",
        "test_calls",
        "valid_tests",
    )
    return {
        "turns": len(turns),
        "prefix_turns": prefix,
        "termination": record.get("termination"),
        "first": first,
        "first_source_confirmation_turn": confirmed,
        **{k: counts[k] for k in keys},
        "distinct_measured_patches": len(patches),
        "distinct_tested_programs": len(programs),
        "repeated_read_generation_seconds": repeated_seconds,
        "investigation_seconds": record.get("wall_seconds", 0),
        "generation_seconds": sum(g.get("total_seconds", 0) for g in generations),
        "first_token_observations": len(first_tokens),
        "first_token_seconds": sum(first_tokens),
        "cache_restore_seconds": sum(
            (g.get("prefix_cache") or {}).get("load_seconds", 0) for g in generations
        ),
        "cache_save_seconds": sum((g.get("prefix_cache") or {}).get("save_seconds", 0) for g in generations),
        "reported_load_seconds": sum(g.get("load_seconds", 0) for g in generations),
        "reported_generation_seconds": sum(g.get("generation_seconds", 0) for g in generations),
        "prompt_tokens": sum(g.get("prompt_tokens", 0) for g in generations),
        "cached_tokens": sum((g.get("prefix_cache") or {}).get("cached_tokens", 0) for g in generations),
        "output_tokens": sum(
            g.get("recorded_generation_tokens", g.get("generation_tokens", 0)) for g in generations
        ),
        "interrupted_generations": sum(g.get("status") == "error" for g in generations),
        "peak_mlx_bytes": max((g.get("mlx_peak_bytes") or 0 for g in generations), default=0),
        "peak_worker_rss_bytes": max((w.get("peak_rss_bytes_observed") or 0 for w in workers), default=0),
    }


def _validate(rows, names, seeds, ceilings):
    if (
        names[0] == names[1]
        or not seeds
        or len(set(seeds)) != len(seeds)
        or any(type(s) is not int for s in seeds)
    ):
        raise ValueError("Supply two distinct arms and unique integer seeds")
    if ceilings is not None and (
        set(ceilings) != set(names) or any(type(n) is not int or n < 1 for n in ceilings.values())
    ):
        raise ValueError("Expected registered decision ceilings for both arms")
    index = {}
    scopes, assistance = set(), set()
    identities = {}
    for row in rows:
        arm, seed, outcome = row["arm"], row["seed"], row["outcome"]
        if type(seed) is not int or (arm, seed) in index:
            raise ValueError("Invalid or duplicate matched start")
        index[arm, seed] = row
        scope, status, success = outcome["scope"], outcome["status"], outcome["success"]
        assisted = row.get("assisted", outcome.get("assisted", False))
        if type(assisted) is not bool or outcome.get("assisted", assisted) is not assisted:
            raise ValueError("Inconsistent assistance")
        allowed = {"failed", "inconclusive", "infra_error", "replayed" if scope == "public" else "graded"}
        if assisted:
            if scope != "public" or success is not None or outcome.get("replayed") is not False:
                raise ValueError("Assisted diagnostics require public scope without replay or credit")
            allowed = {"diagnostic", "infra_error"}
        elif row["metrics"]["prefix_turns"]:
            raise ValueError("Unaided starts must have no prefix")
        if (
            scope not in ("public", "independent", "healthy")
            or status not in allowed
            or (success is not None and type(success) is not bool)
            or (success and status != "graded")
            or (status == "graded" and success is None)
            or (
                status in ("graded", "replayed")
                and not (outcome.get("submitted") and outcome.get("replayed"))
            )
            or outcome.get("arm_seed", seed) != seed
            or not isfinite(row["elapsed_seconds"])
            or row["elapsed_seconds"] < 0
        ):
            raise ValueError("Inconsistent harness outcome, seed or cost")
        scopes.add(scope)
        assistance.add(assisted)
        for key in (
            "case_id",
            "case_sha256",
            "panel_sha256",
            "model_sha256",
            "policy_sha256",
            "sources_sha256",
            "max_turns",
            "wall_seconds",
        ):
            value = outcome.get(key, row.get(key))
            if key == "max_turns" and ceilings is not None:
                if (
                    assisted
                    or arm not in ceilings
                    or type(value) is not int
                    or value != ceilings[arm]
                    or row["metrics"]["turns"] > value
                ):
                    raise ValueError("Attempt differs from registered decision ceiling")
                continue
            # A null turn ceiling means time-only. It must match across arms.
            if (value is not None or key == "max_turns") and identities.setdefault(key, value) != value:
                raise ValueError(f"Unmatched {key}")
    if index.keys() != {(name, seed) for name in names for seed in seeds}:
        raise ValueError("Unmatched case/seed coverage")
    if len(scopes) != 1 or len(assistance) != 1:
        raise ValueError("Keep assessment scopes and assistance levels separate")
    return index, scopes.pop(), assistance.pop()


def _summary(rows, public):
    outcomes = [r["outcome"] for r in rows]
    metrics = [r["metrics"] for r in rows]
    keys = (
        "turns",
        "rebuilds",
        "read_pages",
        "repeated_reads",
        "repeated_read_turns",
        "repeated_read_generation_seconds",
        "action_errors",
        "failed_executions",
        "valid_tests",
        "benchmarks",
        "generation_seconds",
        "first_token_observations",
        "first_token_seconds",
        "cache_restore_seconds",
        "cache_save_seconds",
        "reported_load_seconds",
        "reported_generation_seconds",
        "interrupted_generations",
        "prompt_tokens",
        "cached_tokens",
        "output_tokens",
        "investigation_seconds",
    )
    report = {
        "attempts": len(rows),
        "statuses": dict(Counter(o["status"] for o in outcomes)),
        "terminations": dict(Counter(m["termination"] or "unknown" for m in metrics)),
        "reached": {k: sum(m["first"][k] is not None for m in metrics) for k in _EVENTS},
        "replayed": sum(o.get("replayed", False) for o in outcomes),
        "elapsed_seconds": sum(r["elapsed_seconds"] for r in rows),
        "assessment_seconds": sum(o.get("assessment_seconds", 0) for o in outcomes),
        "totals": {k: sum(m[k] for m in metrics) for k in keys},
    }
    if not public:
        verified = sum(o["success"] is True for o in outcomes)
        report.update(successes=verified, success_rate=verified / len(rows))
    return report


def _within(metrics, common):
    """Censor retrospective credit as well as late milestones at the matched turn."""
    cutoff = metrics["prefix_turns"] + common
    result = {k: event is not None and event["turn"] < cutoff for k, event in metrics["first"].items()}
    confirmation = metrics["first_source_confirmation_turn"]
    result["tested_source"] = confirmation is not None and confirmation < cutoff
    return result


def paired_report(rows, *, baseline, challenger, seeds, ceilings=None):
    """Summarize exactly one preassigned case. Deltas are challenger minus baseline.

    A missing milestone is a failure to reach it, never a zero-second completion.
    No statistical independence is assumed between starts on the same case.
    """
    names = (baseline, challenger)
    index, scope, assisted = _validate(rows, names, seeds, ceilings)
    arms = {name: _summary([index[name, seed] for seed in seeds], scope == "public") for name in names}
    pairs = []
    for seed in seeds:
        a, b = (index[name, seed] for name in names)
        left, right = a["metrics"]["first"], b["metrics"]["first"]
        prefix = a["metrics"]["prefix_turns"]
        contaminated = "infra_error" in (a["outcome"]["status"], b["outcome"]["status"])
        if prefix != b["metrics"]["prefix_turns"] and not contaminated:
            raise ValueError("Unmatched diagnostic prefix length")
        common = min(a["metrics"]["turns"], b["metrics"]["turns"])
        earlier, later = (_within(row["metrics"], common) for row in (a, b))
        pair = {
            "seed": seed,
            "elapsed_seconds_delta": b["elapsed_seconds"] - a["elapsed_seconds"],
            "prefix_turns": prefix,
            "common_turns": common,
            "common_reached_delta": {k: int(later[k]) - int(earlier[k]) for k in _EVENTS},
            "reached_delta": {k: int(right[k] is not None) - int(left[k] is not None) for k in _EVENTS},
            "seconds_delta": {
                k: right[k]["elapsed_seconds"] - left[k]["elapsed_seconds"]
                if all(m[k] and m[k]["elapsed_seconds"] is not None for m in (left, right))
                else None
                for k in _EVENTS
            },
            "replayed_delta": int(b["outcome"].get("replayed", False))
            - int(a["outcome"].get("replayed", False)),
        }
        if scope != "public":
            pair["success_delta"] = int(b["outcome"]["success"] is True) - int(
                a["outcome"]["success"] is True
            )
        pairs.append(pair)
    return {
        **({"decision_ceilings": ceilings} if ceilings is not None else {}),
        "scope": scope,
        "assisted": assisted,
        "baseline": baseline,
        "challenger": challenger,
        "arms": arms,
        "pairs": pairs,
        "infra_error": any("infra_error" in a["statuses"] for a in arms.values()),
        "interpretation": (
            "Descriptive paired attempts on one case. All assigned starts count. "
            "Timing differences require both arms to reach the event. "
            "Public replay alone cannot verify a repair."
        ),
    }
