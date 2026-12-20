import json

import pytest

from quiblet.harness_metrics import paired_report, trace_metrics


def _session(*steps):
    return {
        "turns": [
            {
                "turn": i,
                "elapsed_seconds": 10 * (i + 1),
                "actions": [a for a, _ in calls],
                "observations": [o for _, o in calls],
            }
            for i, calls in enumerate(steps)
        ],
        "generations": [
            {
                "total_seconds": 5,
                "generation_tokens": 2,
                "prompt_tokens": 20,
                "prefix_cache": {"cached_tokens": 7},
            }
            for _ in steps
        ],
        "wall_seconds": 10 * len(steps),
    }


def test_read_repeats_match_content_identity_and_position_including_mixed_turns():
    read = {"action": "read", "path": "case:fit.json"}
    page = {"text": "same text", "offset": 0, "sha256": "a"}
    first = read, page
    fail = {"action": "python"}, {"status": "memory_exceeded"}
    run = _session(
        [first],
        [(read, dict(page, offset=10)), (read, dict(page, sha256="b"))],
        [(dict(read, path="case:verify.json"), page)],
        [first, fail],
        [first, first],
        [],
    )
    run["turns"][-1]["observations"] = [{"type": "action_error", "executed_calls": 0}]
    run["generations"].append({"status": "error", "total_seconds": 4, "generation_tokens": 1})
    result = trace_metrics(run)
    assert result["read_pages"] == 7 and result["repeated_reads"] == 3
    assert result["repeated_read_turns"] == 1 and result["repeated_read_generation_seconds"] == 5
    assert result["failed_executions"] == result["malformed_turns"] == 1
    assert result["generation_seconds"] == 34 and result["interrupted_generations"] == 1
    assert result["cached_tokens"] == 42 and result["prompt_tokens"] == 120 and result["output_tokens"] == 13


def test_milestones_distinguish_rejected_tests_measurements_and_committed_selection():
    valid = {
        "strategy": "repair.py",
        "files": {"repair.py": "a", "helper.py": "b"},
        "patch_sha256": "p",
        "execution": {"status": "ok"},
        "valid": True,
    }
    test = {"action": "test", "strategy": "repair.py"}
    run = _session(
        [({"action": "python"}, {"status": "ok"})],
        [(test, {"type": "action_error"})],
        [({"action": "benchmark"}, {"result": 2, "patch_sha256": "p"})],
        [(dict(test, limit=1), {"test": 0, "valid": True})],
        [(test, {"test": 1, "valid": True})],
        [({"action": "finish"}, {"type": "action_error"})],
        [({"action": "finish"}, {"status": "finished", "selected_test": 1})],
    )
    run["turns"][0]["python_sources"] = {"repair.py": "a"}
    run["turns"][1]["python_sources"] = valid["files"]
    run["turns"][0]["patch_changes"] = [{"after": "unattributed", "call": None}, {"after": None, "call": 0}]
    run["turns"][1]["patch_changes"] = [{"after": "p", "call": 0}]
    run["tests"] = [dict(valid, public_limit_per_split=1), valid]
    metrics = trace_metrics(run)
    first = metrics["first"]
    assert first["python_source"] == {"turn": 0, "elapsed_seconds": 10}
    assert first["tested_source"] == {"turn": 1, "elapsed_seconds": 20}
    assert first["workspace_patch"]["turn"] == first["test"]["turn"] == 1
    assert first["measured_patch"]["turn"] == first["benchmark"]["turn"] == 2
    assert first["valid_test"]["turn"] == 3 and first["unlimited_test"]["turn"] == 4
    assert first["submission"]["turn"] == 6 and metrics["action_errors"] == 2
    assert metrics["test_calls"] == 3 and metrics["valid_tests"] == 2
    assert metrics["distinct_measured_patches"] == metrics["distinct_tested_programs"] == 1
    run["tests"][1] = dict(valid, files={"repair.py": "a", "helper.py": "new"})
    assert trace_metrics(run)["distinct_tested_programs"] == 2


def _attempt(arm, seed, *, scope="public", submission=False):
    run = _session([({"action": "finish"}, {"status": "finished", "selected_test": 0})]) if submission else {}
    run["termination"] = "model_finish" if submission else "session_deadline"
    status = ("replayed" if scope == "public" else "graded") if submission else "failed"
    outcome = {
        "scope": scope,
        "status": status,
        "success": None if scope == "public" else submission,
        "replayed": submission,
        "submitted": submission,
        "case_sha256": "case",
        "arm_seed": seed,
    }
    return {
        "arm": arm,
        "seed": seed,
        "metrics": trace_metrics(run),
        "outcome": outcome,
        "elapsed_seconds": 60 if submission else 120,
    }


def _compare(rows, seeds=(1,)):
    return paired_report(rows, baseline="current", challenger="opening", seeds=seeds)


def test_public_replay_is_never_an_independent_success_or_zero_second_comparison():
    rows = [_attempt("opening", 1, submission=True), _attempt("current", 1)]
    report = _compare(rows)
    assert "success_rate" not in report["arms"]["opening"]
    assert report["arms"]["opening"]["replayed"] == 1
    assert report["arms"]["current"]["terminations"] == {"session_deadline": 1}
    assert report["pairs"][0]["seconds_delta"]["submission"] is None
    assert report["pairs"][0]["reached_delta"]["submission"] == 1
    assert report["pairs"][0]["elapsed_seconds_delta"] == -60
    assert json.loads(json.dumps(report)) == report
    rows[0]["outcome"]["success"] = True
    with pytest.raises(ValueError):
        _compare(rows)


def test_common_turn_cutoff_censors_late_evidence_for_an_early_source():
    rows = [_attempt(name, 1) for name in ("current", "opening")]
    run = _session(
        [({"action": "write"}, {"status": "saved"})], [({"action": "test"}, {"test": 0, "valid": True})]
    )
    files = {"repair.py": "a"}
    run["turns"][0]["python_sources"] = files
    run["tests"] = [{"strategy": "repair.py", "files": files, "patch_sha256": "p", "execution": {}}]
    rows[0]["metrics"] = trace_metrics(_session([]))
    rows[1]["metrics"] = trace_metrics(run)
    pair = _compare(rows)["pairs"][0]
    assert pair["common_turns"] == 1
    assert pair["common_reached_delta"]["python_source"] == pair["reached_delta"]["tested_source"] == 1
    assert pair["common_reached_delta"]["tested_source"] == 0


@pytest.mark.parametrize("scope", ["independent", "healthy"])
def test_failed_attempts_stay_in_denominator_and_grades_cannot_be_assisted(scope):
    rows = [
        _attempt(arm, seed, scope=scope, submission=(seed == 2 and arm == "opening"))
        for arm in ("current", "opening")
        for seed in (2, 1)
    ]
    rows[0]["outcome"]["status"] = "infra_error"
    report = _compare(rows, [1, 2])
    assert not report["assisted"] and report["infra_error"]
    assert report["arms"]["opening"]["success_rate"] == 0.5
    assert report["arms"]["current"]["elapsed_seconds"] == 240
    assert [p["success_delta"] for p in report["pairs"]] == [0, 1]
    rows[0]["assisted"] = True
    with pytest.raises(ValueError, match="Assisted"):
        _compare(rows, [1, 2])


def test_assisted_starts_exclude_prefix_costs_and_milestones_but_keep_test_indices():
    test = {"action": "test", "strategy": "repair.py"}
    run = _session(
        [(test, {"test": 0, "valid": True})],
        [(test, {"test": 1, "valid": True})],
        [({"action": "finish"}, {"status": "finished", "selected_test": 0})],
    )
    files = {"repair.py": "inherited"}
    run["tests"] = [
        {
            "strategy": "repair.py",
            "files": files,
            "patch_sha256": str(i),
            "execution": {"peak_rss_bytes_observed": 50 - i},
        }
        for i in range(2)
    ]
    run["learning"] = {"start_turn": 1}
    for i, t in enumerate(run["turns"]):
        t.update(python_sources=files, briefing=i // 2, elapsed_seconds=i * 10)
        run["generations"][i].update(load_seconds=1, generation_seconds=3)
    m = trace_metrics(run)
    assert (m["prefix_turns"], m["turns"], m["rebuilds"]) == (1, 2, 1)
    assert m["reported_load_seconds"] == 2 and m["reported_generation_seconds"] == 6
    assert m["generation_seconds"] == 10 and m["output_tokens"] == 4 and m["peak_worker_rss_bytes"] == 49
    assert m["first"]["python_source"] is None and m["first"]["tested_source"] is None
    assert m["first"]["valid_test"]["turn"] == 1 and m["valid_tests"] == 1
    rows = [_attempt(name, 1) for name in ("current", "opening")]
    for row in rows:
        row["outcome"].update(status="diagnostic", assisted=True)
    rows[1]["outcome"]["submitted"] = True
    rows[1]["metrics"] = m
    rows[0]["metrics"] = trace_metrics(dict(run, turns=run["turns"][:2], generations=run["generations"][:2]))
    report = _compare(rows)
    pair = report["pairs"][0]
    assert report["assisted"] and "success_delta" not in pair
    assert pair["common_turns"] == 1 and pair["reached_delta"]["submission"] == 1
    assert pair["common_reached_delta"]["submission"] == 0
    assert pair["seconds_delta"]["valid_test"] == 0
    for row in rows:
        row["outcome"].update(replayed=True)
    with pytest.raises(ValueError, match="Assisted"):
        _compare(rows)


def test_mixed_cases_budgets_and_incomplete_pairs_are_rejected():
    rows = [_attempt("current", 1), _attempt("opening", 1)]
    for bad in (rows[:1], rows + rows, [rows[0], _attempt("opening", 1, scope="independent")]):
        with pytest.raises(ValueError):
            _compare(bad)
    rows[0]["outcome"]["wall_seconds"] = 20
    for key, value in (("case_sha256", "other"), ("wall_seconds", 10), ("arm_seed", 2)):
        with pytest.raises(ValueError):
            _compare([rows[0], dict(rows[1], outcome={**rows[1]["outcome"], key: value})])
