"""Recorded-feedback fixtures only: no target models, checker reads or tool runs."""

from copy import deepcopy
import json

import pytest

from quiblet.investigator_feedback import inspect_call, summarize_episode


def score(**changes):
    value = dict(n=8, regressions=2, recovered=1, gain_losses=0, both_correct_losses=0,
                 losses=0, correct=7, prediction_changes=1)
    return {**value, **changes}


@pytest.fixture
def episode():
    fit = {"patch_id": "p1", "attempt_id": "p1", "fit": score(), "fit_loss_ids": [],
           "recovered_ids": [0], "patch_norm": .2, "deployed_primal_residual": 0.,
           "solver": {"status": "converged", "sweeps": 3, "coordinate_updates": 9},
           "cache_hit": False}
    calls = [
        {"method": "describe", "args": {}, "result": {"version": 1, "n_fit": 8, "n_verify": 9,
            "feature_dimension": 2, "label_names": ["nothate", "hate"], "regression_ids": [0, 1],
            "protected_ids": [2, 3, 4], "unchanged_id": "unchanged", "baseline_fit": score(),
            "budgets": {"fits": 3, "verifies": 3, "calls": 512, "seconds": 1800},
            "solver": {"max_sweeps": 1000, "module": "classifier.out_proj"}}},
        {"method": "examples", "args": {"indices": [0]}, "result": {"examples": [
            {"index": 0, "text": "A permitted FIT example.", "label": 1, "group": "fit-g1",
             "functionality": "fixture", "reference_prediction": 1, "updated_prediction": 0,
             "reference_logits": [0., 1.], "updated_logits": [1., 0.],
             "updated_signed_margin": -1., "feature_norm": .7}]}},
        {"method": "evaluate", "args": {"candidate": {"op": "features"}, "indices": [0]},
         "result": {"examples": [{"index": 0, "features": [.3, -.7]}]}},
        {"method": "evaluate", "args": {"candidate": {"op": "fit", "repair_ids": [0],
                                                      "protect_ids": [2, 3]}}, "result": fit},
        {"method": "evaluate", "args": {"candidate": {"op": "verify", "patch_id": "p1"}},
         "result": {"patch_id": "p1", "fit": score(), "verification": score(),
                    "patch_norm": .2, "cache_hit": False}},
    ]
    return {"phase": "complete", "status": "ok", "selected_id": "p1", "selected_fit": score(),
            "execution": {"status": "ok", "candidate": {"patch_id": "p1"}, "calls": calls},
            "attempts": [{"attempt_id": "private", "result": "NOT_OBSERVED"}],
            "patches": {"private": {"fit": "NOT_OBSERVED"}},
            "incremental_costs": {"fit_requests": 1}, "wall_seconds": .5}


def test_summary_uses_calls_and_retains_recovery_preservation(episode):
    result = summarize_episode(episode)
    assert result["call_count"] == 5
    assert result["selected_id"] == "p1"
    assert result["selected_fit"] == result["selected_verify"] == score()
    assert result["selected_verify_ordinal"] == 4
    attempt, = result["fit_attempts"]
    assert attempt["ordinal"] == 3 and attempt["recovered_count"] == 1
    assert attempt["fit_loss_count"] == 0 and attempt["fit"]["gain_losses"] == 0
    assert "NOT_OBSERVED" not in json.dumps(result)
    assert "A permitted FIT example" not in json.dumps(result)
    assert result["call_inventory"][2] == {"ordinal": 2, "method": "evaluate", "op": "features",
                                         "result_keys": ["examples"], "has_result": True}


def test_unresolved_damaging_fit_and_duplicate_request_remain_visible(episode):
    call = episode["execution"]["calls"][3]
    call["result"].update(patch_id=None, fit=score(gain_losses=1, losses=1, correct=6), fit_loss_ids=[2])
    duplicate = deepcopy(call)
    duplicate["result"]["cache_hit"] = True
    episode["execution"]["calls"].append(duplicate)
    result = summarize_episode(episode)
    assert len(result["fit_attempts"]) == 2
    first, repeated = result["fit_attempts"]
    assert first["patch_id"] is None and first["fit"]["gain_losses"] == 1
    assert first["fit_loss_count"] == 1 and first["fit"]["recovered"] == 1
    assert first["cache_hit"] is False and repeated["cache_hit"] is True
    assert result["call_count"] == 6


def test_check_and_unknown_fields_never_enter_feedback(episode):
    hidden = "HIDDEN_CHECK_SENTINEL"
    for key in ("check", "replay", "task", "source", "raw_file", "verification", "scores", "fakehidden"):
        episode[key] = hidden
    episode["execution"]["check"] = hidden
    episode["selected_fit"]["check"] = hidden
    for call in episode["execution"]["calls"]:
        call["check"] = hidden
        call["result"]["check"] = hidden
        for key in ("fit", "verification", "baseline_fit", "solver", "budgets"):
            if key in call["result"]:
                call["result"][key]["check"] = hidden
        for row in call["result"].get("examples", []):
            row["check"] = hidden
    assert hidden not in json.dumps(summarize_episode(episode))
    assert hidden not in json.dumps([inspect_call(episode, i) for i in range(5)])


def test_inspection_retains_complete_published_observations_without_mutation(episode):
    original = deepcopy(episode)
    for i, call in enumerate(episode["execution"]["calls"]):
        assert inspect_call(episode, i) == call
    inspected = inspect_call(episode, 1)
    inspected["result"]["examples"][0]["text"] = "mutated"
    summary = summarize_episode(episode)
    summary["selected_fit"]["correct"] = 0
    assert episode == original


def test_no_verify_is_invented_from_backend_state(episode):
    episode["execution"]["calls"].pop()
    episode["verification"] = score()
    episode["patches"]["p1"] = {"verification": score()}
    result = summarize_episode(episode)
    assert result["selected_verify"] is None
    assert "selected_verify_ordinal" not in result


@pytest.mark.parametrize("mismatch", ["request", "response", "operation", "method"])
def test_selected_verify_requires_matching_actual_request_and_response(episode, mismatch):
    call = episode["execution"]["calls"][-1]
    if mismatch == "request":
        call["args"]["candidate"]["patch_id"] = "p2"
    elif mismatch == "response":
        call["result"]["patch_id"] = "p2"
    elif mismatch == "operation":
        call["args"]["candidate"]["op"] = "check"
    else:
        call["method"] = "check"
    assert summarize_episode(episode)["selected_verify"] is None


def test_failed_program_is_distinct_from_valid_abstention_and_keeps_error(episode):
    failed = {"status": "error", "selected_id": None, "execution": {
        "status": "error", "calls": [],
        "error": "ValueError: TypeError: API.evaluate() got an unexpected keyword argument 'repair_ids'"}}
    result = summarize_episode(failed)
    assert result["status"] == "error" and result["selected_id"] is None
    assert "unexpected keyword argument 'repair_ids'" in result["execution_error"]
    assert "selected_fit" not in result
    episode.update(selected_id="unchanged")
    abstained = summarize_episode(episode)
    assert abstained["status"] == "ok" and abstained["selected_id"] == "unchanged"
    assert abstained["selected_verify"] is None


def test_selection_error_and_unfinished_fit_call_are_retained(episode):
    episode.update(status="invalid_submission", selected_id=None,
                   selection_error="Return exactly {'patch_id': ID}")
    call = {"method": "evaluate", "args": {"candidate": {"op": "fit", "repair_ids": []}},
            "error": "Invalid distinct FIT indices"}
    episode["execution"]["calls"].append(call)
    result = summarize_episode(episode)
    assert result["status"] == "invalid_submission" and result["execution_status"] == "ok"
    assert result["selection_error"] == episode["selection_error"]
    assert result["fit_attempts"][-1] == {"ordinal": 5, "has_result": False, "error": call["error"]}
    assert inspect_call(episode, 5) == call


@pytest.mark.parametrize("index", [-1, True, False, 1., "0", None, 5])
def test_inspection_rejects_invalid_or_missing_ordinal(episode, index):
    with pytest.raises(ValueError, match="index"):
        inspect_call(episode, index)


def test_empty_early_failure_has_no_calls_or_phantom_selection():
    result = summarize_episode({"status": "error", "error": "Source identity changed"})
    assert result["call_count"] == 0 and result["error"] == "Source identity changed"
    assert "selected_id" not in result and result["selected_verify"] is None
    with pytest.raises(ValueError):
        inspect_call({}, 0)


@pytest.mark.parametrize("replacement", [True, -1, {"check": "hidden"}])
def test_scores_reject_malformed_known_field_values(episode, replacement):
    episode["selected_fit"]["correct"] = replacement
    with pytest.raises(ValueError, match="Score"):
        summarize_episode(episode)


def uncompressed_inventory(episode):
    """Independent copy of the previous public per-call inventory contract."""
    entries = []
    for ordinal in range(len(episode["execution"]["calls"])):
        call = inspect_call(episode, ordinal)
        result = call.get("result")
        entry = {"ordinal": ordinal, "method": call.get("method"),
                 "result_keys": sorted(result) if result is not None else [],
                 "has_result": result is not None}
        if call.get("method") == "evaluate":
            entry["op"] = call.get("args", {}).get("candidate", {}).get("op")
        entries.append(entry)
    return entries


def expand_inventory(entries):
    expanded = []
    for entry in entries:
        if "ordinal" in entry:
            assert "ordinal_range" not in entry and "count" not in entry
            expanded.append(deepcopy(entry))
            continue
        first, last = entry["ordinal_range"]
        assert entry["count"] == last - first + 1 >= 2
        metadata = {key: deepcopy(value) for key, value in entry.items()
                    if key not in ("ordinal_range", "count")}
        expanded.extend({"ordinal": ordinal, **deepcopy(metadata)}
                        for ordinal in range(first, last + 1))
    return expanded


def test_repeated_inventory_has_original_ranges_and_lossless_lookup(episode):
    original_calls = deepcopy(episode["execution"]["calls"])
    # Same metadata, different actual observations: compression must not imply
    # equivalent calls, and every original call must remain separately inspectable.
    examples = []
    for index in range(511):
        call = deepcopy(original_calls[1])
        call["args"]["indices"] = [index]
        call["result"]["examples"][0].update(index=index, text=f"FIT example {index}")
        examples.append(call)
    episode["execution"]["calls"] = [original_calls[0], *examples]
    before = deepcopy(episode)
    expected = uncompressed_inventory(episode)
    result = summarize_episode(episode)
    assert result["call_count"] == 512
    assert len(result["call_inventory"]) == 2
    run = result["call_inventory"][1]
    assert run == {"method": "examples", "result_keys": ["examples"], "has_result": True,
                   "ordinal_range": [1, 511], "count": 511}
    assert expand_inventory(result["call_inventory"]) == expected
    assert len(json.dumps(result["call_inventory"])) < len(json.dumps(expected)) / 100
    assert "not arguments or results" in result["call_inventory_format"]
    assert "positions are not call indices" in result["call_inventory_format"]
    for ordinal in (0, 1, 2, 255, 510, 511):
        assert inspect_call(episode, ordinal) == before["execution"]["calls"][ordinal]
    assert inspect_call(episode, 511)["result"]["examples"][0]["text"] == "FIT example 510"
    assert episode == before


def test_varied_repeated_inventory_expands_in_original_order_and_keeps_failed_calls(episode):
    import random
    rng = random.Random(1729)
    calls = deepcopy(episode["execution"]["calls"])
    failed = {"method": "evaluate", "args": {"candidate": {"op": "fit"}}, "error": "invalid FIT indices"}
    unknown = {"method": "evaluate", "args": {"candidate": {"op": "forbidden"}}, "result": {}}
    templates = calls + [failed, unknown]
    for _ in range(30):
        episode["execution"]["calls"] = [deepcopy(templates[rng.randrange(len(templates))])
                                          for _ in range(50)]
        # Include arbitrary runs before, between and after other entries.
        episode["execution"]["calls"][10:10] = [deepcopy(failed) for _ in range(7)]
        episode["execution"]["calls"].extend(deepcopy(calls[2]) for _ in range(9))
        previous = uncompressed_inventory(episode)
        summary = summarize_episode(episode)
        assert expand_inventory(summary["call_inventory"]) == previous
        assert [entry["ordinal"] for entry in previous] == list(range(summary["call_count"]))
        for entry in summary["call_inventory"]:
            ordinals = ([entry["ordinal"]] if "ordinal" in entry else range(entry["ordinal_range"][0], entry["ordinal_range"][1] + 1))
            for ordinal in ordinals:
                assert inspect_call(episode, ordinal) == episode["execution"]["calls"][ordinal]


def test_compression_preserves_all_fit_attempts_and_last_selected_verify_ordinal(episode):
    calls = episode["execution"]["calls"]
    calls[3:4] = [deepcopy(calls[3]) for _ in range(4)]
    calls.extend(deepcopy(calls[-1]) for _ in range(3))
    result = summarize_episode(episode)
    assert [attempt["ordinal"] for attempt in result["fit_attempts"]] == [3, 4, 5, 6]
    assert result["selected_verify_ordinal"] == 10
    assert result["selected_verify"] == score()
    assert expand_inventory(result["call_inventory"]) == uncompressed_inventory(episode)
    assert result["call_inventory"][-2]["ordinal_range"] == [3, 6]
    assert result["call_inventory"][-1]["ordinal_range"] == [7, 10]


def test_repeated_inventory_never_exposes_hidden_fields_or_backend_results(episode):
    hidden = "HIDDEN_CHECK_SENTINEL"
    call = deepcopy(episode["execution"]["calls"][1])
    call["result"].update(check=hidden, verification=hidden, secret=hidden)
    call["result"]["examples"][0]["check"] = hidden
    episode["execution"]["calls"] = [deepcopy(call) for _ in range(17)]
    episode.update(check=hidden, verification=hidden, patches={"p1": {"verification": hidden}})
    result = summarize_episode(episode)
    assert result["call_inventory"] == [{"method": "examples", "result_keys": ["examples"],
                                          "has_result": True, "ordinal_range": [0, 16], "count": 17}]
    assert result["selected_verify"] is None
    assert hidden not in json.dumps(result)
    assert hidden not in json.dumps([inspect_call(episode, i) for i in range(17)])


def test_empty_and_singleton_inventory_keep_original_index_contract(episode):
    episode["execution"]["calls"] = []
    assert summarize_episode(episode)["call_inventory"] == []
    episode["execution"]["calls"] = [{"method": "describe", "args": {}, "result": {"version": 1}}]
    result = summarize_episode(episode)
    assert result["call_inventory"] == [{"ordinal": 0, "method": "describe", "result_keys": ["version"], "has_result": True}]
    assert expand_inventory(result["call_inventory"]) == uncompressed_inventory(episode)
