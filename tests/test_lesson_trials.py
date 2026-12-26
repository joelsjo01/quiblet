"""Integrity checks for the two arithmetic repairs and the student lead-ins."""

import pytest

from tools import lesson_trials as trials
from tools.edit_study import data


def test_openings_label_the_verified_test_and_finish_only():
    for job in trials.precision_jobs():
        actions = data.lesson_actions(job["teacher"])
        assert [a["action"] for a in actions] == ["test", "finish"]
        assert job["labels"] == [0, 1] and job["exclude"] == [2]
        assert actions[1]["test"] == 0
        assert "case.verify" not in actions[0]["code"]
        compile(actions[0]["code"], "<repair>", "exec")

    job = trials.lesson("train-a", "new", "pass", [{"action": "scores", "view": "summary"}], origin="source")
    assert job["labels"] == [1] and job["exclude"] == [0, 2, 3]


def test_history_identity_ignores_clock_and_future_actions():
    info = dict(case="train-a", history=["first", "test"])
    other = dict(info, history=["first", "another"], opening="another-session")
    assert trials.history_key(info, 1) == trials.history_key(other, 1)
    assert trials.history_key(info, 2) != trials.history_key(other, 2)
    assert trials.history_key(info, 1) != trials.history_key(dict(info, case="train-b"), 1)
    with pytest.raises(ValueError):
        trials.history_key(info, 3)


def test_archive_reconstruction_allows_reordering_but_rejects_relabeling():
    from tools.lesson_pool import _check_archive

    a = dict(assessment="a", turn=0, prompt=[3], tokens=[4], mask=[1], weight=0.1)
    b = dict(a, turn=1, prompt=[5])
    _check_archive([b, dict(a, weight=0.2)], [a, b])
    with pytest.raises(ValueError, match="changed"):
        _check_archive([dict(a, mask=[0]), b], [a, b])
    with pytest.raises(ValueError, match="repeated"):
        _check_archive([a, a], [a, b])


def test_order_pair_reveals_both_task_breakdowns_before_selection():
    from tools.early_lessons import detailed_choices

    left, right = detailed_choices("banking", "margin", "distill")
    actions = [data.lesson_actions(j["teacher"]) for j in (left, right)]
    assert actions[0][:2] == actions[1][:2][::-1]
    for i, job in enumerate((left, right)):
        assert job["labels"] == [4] and job["pair"] == "details"
        assert actions[i][2:4] == [
            dict(action="scores", view="summary", test=n, split="verify", limit=8) for n in (0, 1)
        ]
        assert actions[i][4]["test"] == i


def test_reweighting_keeps_case_and_action_totals_and_exact_reversals():
    from tools.lesson_pool import prioritize

    a, b = (dict(patch=i) for i in [1, 2])
    review = {
        "x": dict(
            scenario="order-0", paired="y", opening="open", history=["a", "b"], selected=0, tests=[a, b]
        ),
        "y": dict(
            scenario="order-1", paired="x", opening="open", history=["b", "a"], selected=1, tests=[b, a]
        ),
    }
    inputs = [
        dict(
            job=k,
            case="c",
            action="finish",
            scenario=info["scenario"],
            choice_fraction=1 / 25,
            outperformed=False,
            turn=2,
            weight=w,
        )
        for (k, info), w in zip(review.items(), [0.01, 0.02], strict=True)
    ]
    inputs.extend(
        dict(
            job=str(i),
            case="c",
            turn=i + 1,
            action="test",
            outperformed=i == 0,
            weight=0.02,
            scenario="correction" if i == 1 else "switch",
        )
        for i in range(3)
    )
    weighted = prioritize(inputs, review)
    assert [r["weight"] for r in weighted] == pytest.approx([0.015, 0.015, 0.01, 0.03, 0.02])
    assert inputs[0]["weight"] == 0.01
    with_opening = [*inputs, dict(inputs[-1], turn=0, weight=0.01, outperformed=True)]
    assert [r["weight"] for r in prioritize(with_opening, review)] == pytest.approx(
        [0.015, 0.015, 0.01, 0.03, 0.02, 0.01]
    )
    with pytest.raises(ValueError, match="reversal"):
        prioritize(inputs[1:], review)
    review["y"]["tests"] = [a, b]
    with pytest.raises(ValueError, match="evidence"):
        prioritize(inputs, review)


def test_projection_restores_reference_on_sampled_inputs_and_removes_hooks():
    from types import SimpleNamespace

    import torch

    from tools.precision_edits import PROJECTION

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Linear(3, 3, bias=False, dtype=torch.float16)])

        def forward(self, ids, use_cache):
            return self.layers[0](torch.nn.functional.one_hot(ids, 3).half())

    def grade(i):
        return dict(
            id=i, behavior="x", reference_correct=True, updated_correct=False, reference_answer="answer"
        )

    tok = SimpleNamespace(apply_chat_template=lambda *a, **kw: [0], encode=lambda *a, **kw: [1])
    case = SimpleNamespace(
        tokenizer=tok,
        fit=[dict(id=i, prompt="prompt") for i in range(8)],
        baseline=lambda split: dict(examples=list(map(grade, range(8)))),
        weight=lambda name, source: torch.zeros(3, 3, dtype=torch.float16),
    )
    model = torch.nn.Module()
    model.model = Tiny()
    layer = model.model.layers[0]
    with torch.no_grad():
        layer.weight.copy_(torch.eye(3))
        exec(PROJECTION, dict(torch=torch, case=case, model=model))
    expected = torch.diag(torch.tensor([0.001 / 1.001, 0.001 / 1.001, 1.0]))
    torch.testing.assert_close(layer.weight.float(), expected, atol=1e-6, rtol=0)
    assert not layer._forward_pre_hooks
