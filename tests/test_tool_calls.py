"""What the target sees and how public and private scoring interpret its reply."""

import json
from types import SimpleNamespace

import pytest
import torch
from transformers import AutoTokenizer

from quiblet import benchmark, causal_answers, causal_evaluation, causal_lab
from quiblet_fixtures.checkpoints import released_checkpoint, suite_data

TOOL = {
    "type": "function",
    "function": {
        "name": "lookup",
        "description": "Find a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": False,
        },
    },
}
PARIS = {"name": "lookup", "parameters": {"city": "Paris; France"}}
TOKYO = {"name": "lookup", "parameters": {"city": "Tokyo"}}


def test_render_tools_per_question_and_bind_cache_to_them(tmp_path):
    tokenizer = AutoTokenizer.from_pretrained(released_checkpoint(tmp_path / "target", updated=False))
    tokenizer.chat_template = "{{ messages[0].content }} {{ date_string }} {% for tool in tools or [] %}{{ tool.function.name }}{% endfor %}"
    tool = {**TOOL, "function": {**TOOL["function"], "name": "gain"}}
    questions = [{"id": "a", "prompt": "regression", "tools": [tool]}, {"id": "b", "prompt": "regression"}]
    captured = []

    def generate(input_ids, **kwargs):
        captured.extend(input_ids.tolist())
        return torch.cat([input_ids, torch.zeros((2, 1), dtype=torch.long)], dim=1)

    case = object.__new__(causal_lab.ResearchCase)
    case.tokenizer = tokenizer
    case.model = SimpleNamespace(generate=generate)
    case.info = {"execution": {"batch_size": 2, "max_new_tokens": 1, "chat_template_date": "1"}}
    case.predict(questions)
    assert captured[0] == tokenizer("regression 1 gain", add_special_tokens=False).input_ids
    assert captured[1] == tokenizer("regression 1", add_special_tokens=False).input_ids + [
        tokenizer.pad_token_id
    ]

    def predict(rows):
        return [str(bool(row.get("tools"))) for row in rows]

    first, receipt = causal_evaluation._predictions(tmp_path, "same weights", questions, predict)
    second, changed = causal_evaluation._predictions(
        tmp_path, "same weights", [{**r, "tools": []} for r in questions], predict
    )
    assert first["a"] == "True" and second["a"] == "False" and changed["key"] != receipt["key"]


def test_parallel_call_contract_preserves_multiplicity_types_and_full_reply():
    expected = {"kind": "tool_calls", "calls": [PARIS, TOKYO, TOKYO]}
    reordered = [TOKYO, PARIS, TOKYO]
    for reply in (
        json.dumps(reordered),
        "; ".join(map(json.dumps, reordered)),
        ", ".join(map(json.dumps, reordered)),
    ):
        assert causal_answers.correct(expected, reply)
    for reply in (
        json.dumps([PARIS, TOKYO]),
        json.dumps([PARIS, PARIS, TOKYO]),
        json.dumps(reordered) + " extra",
        json.dumps([*reordered, {"name": "other", "parameters": {}}]),
    ):
        assert not causal_answers.correct(expected, reply)
    one = {"kind": "tool_calls", "calls": [{"name": "toggle", "parameters": {"value": True}}]}
    assert not causal_answers.correct(one, '{"name":"toggle","parameters":{"value":1}}')
    empty = {"kind": "tool_calls", "calls": []}
    assert causal_answers.correct(empty, " [] ")
    assert all(not causal_answers.correct(empty, text) for text in ("", " [", "{}", "not useful", "[];"))


def test_reject_impossible_labels_or_nonlocal_schema_references():
    suite = suite_data()
    row = suite["parts"]["fit"][0]
    row.update(tools=[TOOL], check={"kind": "tool_calls", "calls": [PARIS]})
    causal_evaluation.validate_suite(suite)
    for bad in ({"name": "missing", "parameters": {}}, {"name": "lookup", "parameters": {"city": 4}}):
        row["check"]["calls"] = [bad]
        with pytest.raises(ValueError, match="offered function"):
            causal_evaluation.validate_suite(suite)
    for ref in ("#/missing", "https://example.org/schema", "file:///tmp/schema"):
        with pytest.raises(ValueError, match=r"schema reference|local fragments"):
            causal_answers.validate(
                {"kind": "json_schema", "schema": {"properties": {"item": {"$ref": ref}}}}
            )


@pytest.mark.skipif(not benchmark.INSPECT_PYTHON.is_file(), reason="Uses the independent Inspect environment")
def test_public_and_inspect_grades_match():
    schema = {
        "type": "object",
        "properties": {"values": {"type": "array", "items": {"$ref": "#/$defs/n"}}},
        "required": ["values"],
        "additionalProperties": False,
        "$defs": {"n": {"type": "integer", "minimum": 1}},
    }
    rows = [
        {
            "id": "parallel",
            "behavior": "tools",
            "family": "a",
            "prompt": "Look up both cities.",
            "tools": [TOOL],
            "check": {"kind": "tool_calls", "calls": [PARIS, TOKYO]},
        },
        {
            "id": "irrelevant",
            "behavior": "tools",
            "family": "b",
            "prompt": "Return [] unless a tool applies.",
            "tools": [TOOL],
            "check": {"kind": "tool_calls", "calls": []},
        },
        {
            "id": "schema",
            "behavior": "json",
            "family": "c",
            "prompt": "Return a list of positive integers in values.",
            "check": {"kind": "json_schema", "schema": schema},
        },
    ]
    reference = [json.dumps(PARIS), '{"name": ', '{"values":[true]}']
    updated = [json.dumps([TOKYO, PARIS]), "[]", '{"values":[1.0,3,8]}']
    grades = benchmark.grade_causal(
        rows,
        {
            name: dict(zip((row["id"] for row in rows), answers, strict=True))
            for name, answers in (("reference", reference), ("updated", updated))
        },
        compare_endpoints=True,
    )["grades"]
    for name, answers in (("reference", reference), ("updated", updated)):
        flags = causal_lab.ResearchCase.score(None, rows, answers)
        assert flags == [name == "updated"] * 3
        assert flags == [grades[name][row["id"]] for row in rows]
