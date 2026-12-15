import copy
import hashlib
import json

import pytest

from quiblet import team_memory as memory


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def encode(messages):
    return list(canonical(messages))


def exchange(name, content):
    return {"id": name, "messages": [
        {"role": "assistant", "content": "Inspect the evidence.", "tool_calls": [
            {"id": name, "type": "function", "function": {"name": "read", "arguments": {"id": name}}}]},
        {"role": "tool", "tool_call_id": name, "content": content}]}


def test_artifacts_preserve_exact_content_and_bind_metadata(tmp_path):
    store = memory.ArtifactStore(tmp_path / "public")
    value = {"z": 2, "a": "café"}
    reference = store.publish(value, kind="result", producer="host", description="Public execution")
    value["z"] = 3
    assert reference["sha256"] == hashlib.sha256(canonical({"z": 2, "a": "café"})).hexdigest()
    assert reference["bytes"] == len(canonical({"z": 2, "a": "café"}))
    assert json.loads(store.read(reference["id"])["content"]) == {"z": 2, "a": "café"}
    assert store.publish({"a": "café", "z": 2}, kind="result", producer="host", description="Public execution") == reference
    other = store.publish({"a": "café", "z": 2}, kind="result", producer="lead", description="Public execution")
    assert other["id"] != reference["id"] and other["sha256"] == reference["sha256"]
    reference["description"] = "Unverified replacement"
    with pytest.raises(ValueError, match="metadata mismatch"):
        store.validate_refs([reference])


@pytest.mark.parametrize("mutate", [
    lambda data: data.update(content="fabricated result"),
    lambda data: data["artifact"].update(producer="independent_checker"),
    lambda data: data["artifact"].update(bytes=0),
])
def test_tampered_artifact_fails_read_and_reference_validation(tmp_path, mutate):
    store = memory.ArtifactStore(tmp_path / "public")
    reference = store.publish("observed", kind="result", producer="host", description="Evidence")
    path = store.root / (reference["id"] + ".json")
    data = json.loads(path.read_text())
    mutate(data)
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="integrity"):
        store.read(reference["id"])
    with pytest.raises(ValueError, match="integrity"):
        store.validate_refs([reference])


def test_symlink_cannot_turn_an_artifact_into_a_private_file(tmp_path):
    store = memory.ArtifactStore(tmp_path / "public")
    private = tmp_path / "private.json"
    private.write_text("PRIVATE_SENTINEL")
    artifact_id = "art_" + "a" * 64
    (store.root / (artifact_id + ".json")).symlink_to(private)
    with pytest.raises(ValueError, match="unavailable"):
        store.read(artifact_id)


def test_paging_and_search_are_bounded_deterministic_and_unicode_safe(tmp_path):
    store = memory.ArtifactStore(tmp_path / "public")
    references = [store.publish(f"café {index}", kind="result", producer="host", description=f"Experiment {index}")
                  for index in range(5)]
    first = store.index(offset=0, limit=2)
    second = store.index(offset=first["next_offset"], limit=2)
    last = store.index(offset=second["next_offset"], limit=2)
    assert first["total"] == 5 and last["next_offset"] is None
    assert [row["id"] for row in first["artifacts"] + second["artifacts"] + last["artifacts"]] == sorted(row["id"] for row in references)
    assert store.index("CAFÉ 3")["artifacts"] == [references[3]]
    assert store.index("Experiment 2")["artifacts"] == [references[2]]
    page = store.read(references[0]["id"], length=4)
    assert page["content"] == "café" and page["next_offset"] == 4 and not page["complete"]
    assert store.read(references[0]["id"], offset=page["next_offset"])["content"] == " 0"
    long = store.publish("β" * 17000, kind="result", producer="host", description="Long result")
    first = store.read(long["id"], length=20000)
    assert first["content"] == "β" * 16000 and first["next_offset"] == 16000
    assert store.read(long["id"], first["next_offset"])["content"] == "β" * 1000
    with pytest.raises(ValueError):
        store.index(limit=101)


def test_oversized_tool_page_preserves_latest_evidence_and_exact_retrieval():
    pinned = [{"role": "user", "content": "Investigate"}]
    ref = "art_" + "a" * 64
    page = {"text": "first" + "x" * 5000 + "last", "evidence_artifact": {"id": ref}, "status": "ok"}
    units = [exchange("large", json.dumps(page)), exchange("small", "recent result")]
    for history in (units[:1], units):
        messages, receipt = memory.project_context(pinned, history, encode=encode,
                                                   max_prompt_tokens=2500, compact_workspace=True)
        assert receipt["retained_exchange_ids"] == [u["id"] for u in history]
        seen = json.loads(messages[2]["content"])
        assert seen["excerpt_start"].startswith("first") and seen["excerpt_end"].endswith("last")
        assert seen["status"] == "ok" and seen["retrieve_full_observation"] == ref
        if len(history) == 2:
            assert messages[-1]["content"] == "recent result"
        assert json.loads(history[0]["messages"][1]["content"]) == page
    messages, _ = memory.project_context(pinned, units, encode=encode, max_prompt_tokens=10000, compact_workspace=True)
    assert messages[2]["content"] == units[0]["messages"][1]["content"]


def test_projection_retains_complete_recent_exchanges_and_does_not_mutate():
    pinned = [{"role": "system", "content": "Pinned outcome contract"}, {"role": "user", "content": "Explicit task"}]
    units = [exchange("old", "OLDER_OBSERVATION"), exchange("recent", "NEW_OBSERVATION")]
    originals = copy.deepcopy((pinned, units))
    expected = pinned + units[-1]["messages"]
    messages, receipt = memory.project_context(pinned, units, encode=encode, max_prompt_tokens=len(encode(expected)))
    assert messages == expected
    assert receipt["omitted_exchange_ids"] == ["old"]
    assert receipt["retained_exchange_ids"] == ["recent"]
    assert receipt["projected_prompt_tokens"] == len(encode(expected))
    assert receipt["full_prompt_tokens"] == len(encode(pinned + units[0]["messages"] + units[1]["messages"]))
    assert receipt["prompt_tokens_sha256"] == hashlib.sha256(canonical(encode(expected))).hexdigest()
    messages[-1]["content"] = "Caller mutation"
    assert (pinned, units) == originals


def test_long_recall_and_research_pages_retain_text_and_paging_coordinates():
    pinned = [{"role": "user", "content": "Investigate"}]
    ref = "art_" + "b" * 64
    text = "first" + "α" * 5000 + "last"
    result = {"content": text, "offset": 100, "next_offset": 5109, "evidence_artifact": {"id": ref}}
    source = {"title": "Experiment", "url": "https://example.org/method", "text": text, "next_offset": 5009}
    research = {"untrusted_source_material": {"status": "ok", "sources": [source]}, "evidence_artifact": {"id": ref}}
    for observation in (result, research):
        unit = exchange("turn", json.dumps(observation))
        messages, receipt = memory.project_context(pinned, [unit], encode=encode,
                                                   max_prompt_tokens=4400, compact_workspace=True)
        seen = json.loads(messages[-1]["content"])
        assert receipt["retained_exchange_ids"] == ["turn"] and seen["retrieve_full_observation"] == ref
        page = seen if observation is result else seen["untrusted_source_material"]["sources"][0]
        assert page["excerpt_start"] == text[:600] and page["excerpt_end"] == text[-600:]
        assert page["next_offset"] == (5109 if observation is result else 5009)


def test_oversized_latest_test_keeps_measured_outcome_and_immutable_exchange(tmp_path):
    pinned = [{"role": "user", "content": "Investigate"}]
    store = memory.ArtifactStore(tmp_path)
    totals = {"recovered": 4, "previously_correct_lost_by_patch": 1}
    detail = {"valid": True, "test": 3, "development": {"scores": {"verify": {
        "totals": totals, "changed_ids": {"newly_correct": ["question-" + str(i) for i in range(500)]}}}}}
    evidence = store.publish(detail, kind="observation", producer="lead", description="Candidate result")
    unit = exchange("test-call", json.dumps({**detail, "evidence_artifact": evidence}))
    unit["messages"][-1]["name"] = unit["messages"][0]["tool_calls"][0]["function"]["name"] = "test"
    archive = store.publish(unit["messages"], kind="exchange", producer="lead", description="Test of candidate")
    unit["id"] = archive["id"]
    messages, receipt = memory.project_context(pinned, [unit], encode=encode,
                                               max_prompt_tokens=1200, compact_workspace=True)
    archived = json.loads(messages[-1]["content"])
    assert receipt["archived_exchange_id"] == archived["recall_exchange"] == archive["id"]
    assert archived["results"] == [{"tool": "test", "tool_call_id": "test-call", "valid": True,
                                     "test": 3, "recall_observation": evidence["id"], "scores": {"verify": totals}}]
    assert json.loads(store.read(evidence["id"])["content"]) == detail


def test_append_keeps_old_tool_output_identical_until_rebuild_and_protects_latest():
    pinned = [{"role": "user", "content": "Investigate the result."}]
    ref = "art_" + "a" * 64
    old = exchange("old", json.dumps({"text": "X" * 3000, "evidence_artifact": {"id": ref}}))
    new = exchange("new", "Y" * 900)
    latest = exchange("latest", "Z" * 950)
    latest["messages"][0]["reasoning_content"] = "private scratch work"
    history = [old, new, latest]
    saved = copy.deepcopy(history)
    original = pinned + old["messages"] + new["messages"]
    hard = len(encode(original))
    # Even a large last result gets to use the full hard cap.
    forms, (messages, receipt) = memory.rebuild_context(pinned, [old], encode=encode,
                                                         max_prompt_tokens=hard, rebuild_prompt_tokens=2000)
    assert forms == ["full"] and messages == pinned + old["messages"]
    appended, receipt = memory.segment_projection(pinned, history[:2], 0, forms, encode=encode,
                                                  max_prompt_tokens=hard)
    assert appended == original and appended[:len(messages)] == messages
    assert memory.segment_projection(pinned, history, 0, forms, encode=encode, max_prompt_tokens=hard) is None
    forms, (rebuilt, receipt) = memory.rebuild_context(pinned, history, encode=encode,
                                                       max_prompt_tokens=hard, rebuild_prompt_tokens=3000)
    assert receipt["omitted_exchange_ids"] == ["old"] and receipt["retained_exchange_ids"] == ["new", "latest"]
    assert rebuilt[-1]["content"] == latest["messages"][-1]["content"]
    assert "private scratch work" not in str(rebuilt)
    assert receipt["messages_sha256"] == hashlib.sha256(canonical(rebuilt)).hexdigest()
    assert receipt["projected_prompt_tokens"] < hard
    assert history == saved


def test_rebuild_reuses_archived_page_with_recall_and_preserves_evidence_across_new_turn(tmp_path):
    store = memory.ArtifactStore(tmp_path / "store")
    pinned = [{"role": "user", "content": "Investigate"}]
    full_text = "first record" + "Q" * 5000 + "critical middle finding" + "Z" * 5000 + "last record"
    evidence = store.publish(full_text, kind="observation", producer="lead", description="Original measurement")
    old = exchange("old", json.dumps({"text": full_text, "evidence_artifact": evidence}))
    recent = exchange("recent", "short result")
    history = [old, recent]
    forms, (messages, receipt) = memory.rebuild_context(pinned, history, encode=encode,
                                                         max_prompt_tokens=4600, rebuild_prompt_tokens=3000)
    assert forms == ["excerpt", "full"] and receipt["omitted_exchange_ids"] == []
    abridged = json.loads(messages[2]["content"])
    assert abridged["excerpt_end"].endswith("last record")
    assert store.read(abridged["retrieve_full_observation"])["content"] == full_text
    continued, _ = memory.segment_projection(pinned, history + [exchange("next", "another result")], 0, forms,
                                             encode=encode, max_prompt_tokens=4600)
    assert continued[:len(messages)] == messages


def test_rebuild_keeps_latest_receipt_when_raw_action_exceeds_hard_cap():
    pinned = [{"role": "user", "content": "Investigate"}]
    huge = exchange("archived", "important error")
    huge["messages"][0]["tool_calls"][0]["function"]["arguments"] = {"code": "a" * 12000}
    huge["messages"][-1]["content"] = json.dumps({"error": "bad shape", "evidence_artifact": {"id": "e"}})
    forms, (messages, receipt) = memory.rebuild_context(pinned, [huge], encode=encode,
                                                        max_prompt_tokens=950, rebuild_prompt_tokens=600)
    assert forms == ["receipt"] and receipt["retained_exchange_ids"] == ["archived"]
    archived = json.loads(messages[-1]["content"])
    assert archived["recall_exchange"] == "archived" and archived["results"][0]["error_excerpt"] == "bad shape"
    later, _ = memory.segment_projection(pinned, [huge, exchange("later", "try again")], 0, forms,
                                         encode=encode, max_prompt_tokens=950)
    assert later[:len(messages)] == messages


def test_context_rebuild_honors_device_memory_boundary():
    pinned = [{"role": "user", "content": "Investigate"}]
    boundary = {"id": "boundary", "messages": [
        {"role": "assistant", "content": ""},
        {"role": "user", "content": json.dumps({"type": "generation_not_executed", "memory_boundary": True})}]}
    history = [exchange("old", "pre-interruption"), boundary, exchange("new", "post-interruption")]
    assert memory.segment_projection(pinned, history, 0, [], encode=encode, max_prompt_tokens=10000) is None
    forms, (messages, receipt) = memory.rebuild_context(pinned, history, encode=encode, max_prompt_tokens=10000,
                                                        rebuild_prompt_tokens=7000)
    assert receipt["omitted_exchange_ids"] == ["old"] and forms == ["full", "full"]
    assert messages == pinned + boundary["messages"] + history[-1]["messages"]
