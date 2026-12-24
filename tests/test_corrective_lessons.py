"""Check teacher action history without reading model files or running inference."""

import ast
import sys
from types import SimpleNamespace

import pytest

from quiblet.learning.teacher import make_teacher, native_answer
from quiblet.research_investigator import parse_native_calls
from quiblet.workspace_tools import team_tools
from tools.corrective_sft.lessons import lessons


def test_native_actions_preserve_program_snapshots_and_exclusions(tmp_path):
    tools = team_tools(config={"learning_offline": True})
    seen = set()
    for row in lessons():
        assert row["id"] not in seen
        seen.add(row["id"])
        actions = row["actions"]
        make_teacher({"provider": "scripted", "actions": actions}, tmp_path / "unused")
        files, tests = {}, []
        for i, action in enumerate(actions):
            _, parsed = parse_native_calls(native_answer(action, tools), tools=tools)
            (call,) = parsed
            kind = call["action"]
            if kind == "write":
                files[call["path"]] = call["content"]
            elif kind == "edit":
                source = files[call["path"]]
                assert source.count(call["old"]) == 1
                files[call["path"]] = source.replace(call["old"], call["new"])
            elif kind == "python":
                compile(call["code"], "probe.py", "exec")
            elif kind == "test":
                source = files[call["strategy"]]
                assert any(
                    isinstance(node, ast.FunctionDef) and node.name == "investigate"
                    for node in ast.parse(source).body
                )
                tests.append((i, source))
            elif kind == "finish":
                assert i == len(actions) - 1
                selected, _ = tests[call["test"]]
                assert selected not in row["exclude"]
        assert kind == "finish"
        if row["id"] == "keep-earlier":
            assert call["test"] == 0 and tests[0][1] != files["method.py"]
            assert row["exclude"] == [2, 3]
        if row["id"] == "convert-probe":
            assert row["exclude"] == [0]
    assert "keep-earlier" in seen


def test_broken_draft_is_context_only_and_the_edit_repairs_it(monkeypatch, tmp_path):
    import torch
    from safetensors.torch import load_file

    row = next(item for item in lessons() if item["id"] == "fix-import")
    write, test, edit, retest, finish = row["actions"]
    assert row["exclude"] == [0, 1]
    assert test == retest and finish["test"] == 1
    fake = SimpleNamespace(
        indices={"updated": ["x"]},
        weight=lambda key, role: torch.tensor([2.0 if role == "updated" else 6.0]),
    )
    monkeypatch.setitem(sys.modules, "lab", SimpleNamespace(ResearchCase=lambda _: fake))
    ns = {}
    exec(write["content"], ns)
    with pytest.raises(NameError, match="torch"):
        ns["investigate"](".", str(tmp_path))
    exec(write["content"].replace(edit["old"], edit["new"]), ns)
    path = ns["investigate"](".", str(tmp_path))
    assert load_file(path)["x"].item() == 4.0
