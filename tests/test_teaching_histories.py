"""Prefixes must survive the real protocol and leave model weights untouched."""

from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace

import pytest

from quiblet.continuity import edit_history
from quiblet.learning.teacher import make_teacher
from quiblet.public_scores import score_view
from quiblet.supervision import CycleDetector
from quiblet.workspace_tools import team_tools
from tools.teaching_histories import history


def test_fresh_maskable_histories_fit_native_workspace(tmp_path):
    tools = team_tools(config=dict(edit_study=True, edit_probe=True, edit_tests=6, learning_offline=True))
    for profile, length in (("short", 3), ("medium", 9), ("late", 25)):
        actions = history(profile)
        assert len(actions) == length and 32 - length >= 7
        assert {a["action"] for a in actions} <= {"python", "scores", "search"}
        make_teacher(dict(provider="scripted", actions=actions), tmp_path / "unused", tools=tools)
        actions[0].clear()
        assert history(profile) == history("late")[:length]
    with pytest.raises(ValueError, match="Unknown teaching history"):
        history("unknown")


def test_public_probes_run_in_isolation_and_retrieval_finds_evidence():
    import torch
    from torch import nn

    model = nn.Module()
    model.model = nn.Module()
    model.model.layers = nn.ModuleList(nn.Linear(4, 4) for _ in range(3))
    model.model.norm = nn.LayerNorm(4)
    model.embed = nn.Embedding(8, 4)
    model.get_input_embeddings = model.get_output_embeddings = lambda: model.embed
    original = {name: p.detach().clone() for name, p in model.named_parameters()}

    def weight(name, role):
        assert role == "reference"
        return torch.zeros_like(original[name])

    rows = [
        dict(
            id=str(i),
            behavior="choice",
            prompt="question",
            check=dict(kind="exact"),
            reference_correct=bool(i % 2),
            updated_correct=not i % 2,
            reference_answer="first",
            updated_answer="second",
        )
        for i in range(12)
    ]
    case = SimpleNamespace(
        weight=weight,
        fit=rows,
        verify=rows,
        baseline=lambda _: dict(examples=rows),
        tokenizer=SimpleNamespace(encode=lambda text, **_: list(text.encode())),
    )
    turns = []
    detector = CycleDetector(min_repeats=2)
    for i, action in enumerate(history("late")):
        args = dict(action)
        tool = args.pop("action")
        if tool == "python":
            with torch.no_grad(), redirect_stdout(StringIO()) as stdout:
                exec(action["code"], dict(model=model, case=case, torch=torch))
            assert stdout.getvalue().strip()
            obs = dict(status="ok", stdout=stdout.getvalue())
        elif tool == "scores":
            obs = score_view(rows, **args)
            assert obs["examples"]
        else:
            obs = edit_history(turns, action["query"], 0)
            assert obs["matches"]
        assert detector.observe([action], [obs], {}) is None
        turns.append(
            dict(turn=i, actions=[action], observations=[dict(obs, evidence_artifact=dict(id=str(i)))])
        )
    assert all(torch.equal(original[name], p) for name, p in model.named_parameters())
