"""Reproduce the history review on tiny, synthetic training data."""

import json
from pathlib import Path

import pytest

from quiblet.cases import digest
from tools import collection_history as history


@pytest.mark.parametrize(
    "task, expected, answer, mark",
    [
        ("stock", {"count": 3}, '{"count":"3"}', "type_only"),
        ("stock", {"count": 3}, '{"name":"item"}', "count_absent"),
        ("literal", {"date": "May", "id": 1}, '{"date":"June","id":1}', "date_field_only"),
        ("bool", {"id": "3", "paid": False}, '{"id":"3"}{"paid":"false"}', "two_objects_quoted_boolean"),
        ("math", {"equation": [1, "+", 2], "result": 3}, "1 + 2 = 3.", "final_period"),
        (
            "nested",
            {"status": 1, "address": {"name": "A", "zone": 2}},
            '{"status":1,"address":"A","zone":2}',
            "flattened",
        ),
        ("fields", {"sku": 2}, '```json\n{"sku":2}\n```', "first_fence_correct"),
        ("plain", "71", "71.", "sole_number_correct"),
        ("sum", 18, "27", "valid_wrong_number"),
    ],
)
def test_failure_markers_are_descriptive_and_can_overlap(task, expected, answer, mark):
    wrong = {"answer": answer, "finish": "length", "grade": {"valid": True, "correct": False}}
    counts = history._markers({"task": task, "expected": expected}, wrong)
    assert counts["n"] == counts["capped"] == counts[mark] == 1
    assert not wrong["grade"]["correct"]


@pytest.mark.parametrize(
    "answer", ['{"count":"4"}', '{"count":"3","x":0}', '{"count":2,"count":"3"}', '{"count":"3"', "NaN"]
)
def test_do_not_diagnose_unrelated_changes_as_type_only(answer):
    wrong = {"answer": answer, "finish": "stop", "grade": {"valid": False, "correct": False}}
    assert not history._markers({"task": "stock", "expected": {"count": 3}}, wrong)["type_only"]


def test_endpoint_diagnostics_depend_on_direction_and_declared_behavior():
    correct = {"answer": "5", "finish": "stop", "grade": {"correct": True, "valid": True}}
    wrong = {"answer": "4", "finish": "stop", "grade": {"correct": False, "valid": True}}

    def q(task, text):
        return dict(task=task, prompt=text, expected=5)

    public = {"a": (q("sum", "input 123"), correct, wrong)}
    independent = {
        "b": (q("sum", "input   4"), correct, wrong),
        "c": (q("sum", "another template"), wrong, correct),
        "d": (q("guard", "input 5"), correct, wrong),
        "e": (q("diff", "input 5"), wrong, correct),
    }
    counts = history._evidence(public, independent, {"sum": "regression", "guard": "guard", "diff": "gain"})
    assert counts["template_overlap"] == 0.25
    assert counts["loss_diagnostics"] == counts["gain_diagnostics"] == {"n": 1, "valid_wrong_number": 1}
    assert counts["diagnostics_by_task"]["guard"] == {}


def test_only_measured_development_outputs_regraded_and_capped_replies_never_pass(tmp_path):
    def write(path, obj):
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(obj))
        return digest(path)

    example = {"id": "x", "split": "development"}
    write(tmp_path / "rendered-inputs.json", [example, {"id": "other", "split": "heldout"}])
    pins = {
        "grading.py": digest(Path(history.grade_expansion.__file__)),
        "inputs.jsonl": write(tmp_path / "pack/inputs.jsonl", dict(example, task="reply", expected="yes")),
    }
    endpoints = {}
    manifest = dict(
        profile={"packs": {"repair": {"path": "pack", "require_stop": True}}},
        sources={"repair": pins},
        endpoints=endpoints,
    )
    for role, finish in (("original", "stop"), ("updated", "length")):
        path = history.screen.answerfile(tmp_path, role, example)
        record = dict(
            role=role,
            split="development",
            finish=finish,
            answer="yes",
            grade=dict(task="reply", id="x", valid=True, correct=finish == "stop"),
        )
        endpoints[role] = {"x": write(path, record)}
    checksum = write(tmp_path / "manifest.json", manifest)
    measured = history._screen(tmp_path, checksum)
    assert list(measured) == ["x"]
    assert measured["x"][1]["grade"]["correct"] and not measured["x"][2]["grade"]["correct"]
    record["grade"]["correct"] = True
    endpoints["updated"]["x"] = write(path, record)
    with pytest.raises(ValueError, match="Changed historical file"):
        history._screen(tmp_path, checksum)
    with pytest.raises(ValueError, match="Endpoint grade changed"):
        history._screen(tmp_path, write(tmp_path / "manifest.json", manifest))
