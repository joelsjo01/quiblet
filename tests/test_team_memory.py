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
