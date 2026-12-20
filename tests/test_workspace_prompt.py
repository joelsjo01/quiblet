"""Verify the workspace instructions against the public tools and checkpoint API."""

import sys
from types import SimpleNamespace

import pytest

from quiblet.cases import QUALIFIED_CAUSAL_CHECKPOINTS, write_json
from quiblet.team_investigator import team_tools
from quiblet.team_prompts import system_prompt, task_message


@pytest.mark.parametrize("guided", (True, False))
def test_workspace_preserves_assignment_evidence_and_tools(tmp_path, guided):
    summary = {"reading": dict(questions=9, reference_correct=4, updated_correct=5, gained=2, lost=1)}
    write_json(
        tmp_path / "case.json",
        dict(interface=QUALIFIED_CAUSAL_CHECKPOINTS, screen_benchmark=True, fit_summary=summary),
    )
    control = dict(learning_offline=True, learning_max_turns=8, repair_assignment=guided)
    candidate = dict(control, team={"opening": "workspace"})
    assert system_prompt(candidate) == system_prompt(control)
    assert team_tools(config=candidate) == team_tools(config=control)
    original = task_message(tmp_path, tmp_path, config=control)["content"]
    text = task_message(tmp_path, tmp_path, config=candidate)["content"]
    assert text.startswith(original.split("The read-only case")[0])
    assert ("returns an empty patch" in text) == ("call stop" in text) == (not guided)
    assert "reading | 9 | 4 | 5 | 2 | 1" in text and 'scores(view="losses")' in text
    assert "at most 8 assistant turns" in text and "turns_left" in text
    assert 'test(strategy="method.py") alone' in text and "finish(test=N) alone" in text
    assert "no test number" in text and "can still require full generation" in text
    assert "case.benchmark" not in text and "case.score(" not in text
    assert "unseen questions" not in text and "starts empty" not in text
    assert "copies only .py files" in text and "External research is disabled" in text


def test_workspace_blind_start_without_turn_cap(tmp_path):
    write_json(tmp_path / "case.json", {"interface": QUALIFIED_CAUSAL_CHECKPOINTS})
    config = dict(team={"opening": "workspace"}, repair_assignment=True)
    text = task_message(tmp_path, tmp_path, config=config)["content"]
    assert "blind start" in text and "saved answers" not in text and "losses" not in text
    assert 'case.benchmark("fit")' in text and "turns_left" not in text
    assert "copies only .py files" not in text and "External research is disabled" not in text


def test_workspace_example_reads_both_indexed_checkpoints(tmp_path, monkeypatch, capsys):
    import torch
    from safetensors.torch import save_file

    from quiblet import causal_lab

    write_json(tmp_path / "case.json", {"interface": QUALIFIED_CAUSAL_CHECKPOINTS})
    for split in ("fit", "verify"):
        write_json(tmp_path / f"{split}.json", [])
    for role in ("reference", "updated"):
        directory = tmp_path / role
        directory.mkdir()
        write_json(
            directory / "model.safetensors.index.json", {"weight_map": {"weight": "shard.safetensors"}}
        )
        save_file({"weight": torch.zeros(2, 3)}, directory / "shard.safetensors")
    monkeypatch.setitem(sys.modules, "lab", causal_lab)
    monkeypatch.setattr(
        causal_lab.AutoTokenizer, "from_pretrained", lambda *a, **k: SimpleNamespace(eos_token="end")
    )
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    config = dict(team={"opening": "workspace"})
    text = task_message(tmp_path, tmp_path, config=config)["content"]
    example = text.split("```python\n")[1].split("```")[0]
    exec(example, {"CASE_DIR": tmp_path})
    assert capsys.readouterr().out.splitlines() == ["weight torch.Size([2, 3]) torch.Size([2, 3])"]
