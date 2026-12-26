"""Regression checks for the isolated repair comparison."""

from types import SimpleNamespace

import pytest

from tools import repair_candidates as candidates, repair_followup as followup
from tools.edit_study import data


def test_failed_proposals_and_student_turns_never_get_labels():
    queue = candidates.jobs()
    assert len({job["id"] for job in queue}) == len(queue)
    for job in queue:
        actions = data.lesson_actions(job["teacher"])
        tests = [a for a in actions if a["action"] == "test"]
        prior = 5 if "prefix" in job else 0
        assert prior + len(tests) == len(job["methods"]) <= 6
        assert [t["code"] for t in tests] == [candidates.PROGRAMS[m] for m in job["methods"][prior:]]
        assert set(job["labels"]).isdisjoint(job["exclude"])
        if actions[-1]["action"] == "stop":
            assert job["labels"] == [len(actions) - 1] and len(tests) == 6
            continue
        selected = actions[-1]["test"]
        assert selected >= prior
        assert not job["methods"][selected].startswith(("blend-", "calibrated", "depth"))
        for index in job["labels"][:-1]:
            assert actions[index] == tests[selected - prior]
        for test in tests:
            compile(test["code"], "candidate.py", "exec")
    [carry] = [j for j in queue if "prefix" in j]
    assert carry["prefix"] == followup.PREFIX
    assert carry["labels"] == [0, 1]
    assert carry["teacher"]["actions"][1] == dict(action="finish", test=5)


def test_quarantine_on_prompt_collision_and_incomplete_pairs():
    def row(prompt):
        return dict(prompt=[prompt])

    review = {
        key: dict(
            scenario=scenario, case=key[0], pair="pair" if scenario != "switch" else None, status="admitted"
        )
        for key, scenario in (
            ("x0", "order-0"),
            ("x1", "order-1"),
            ("a", "switch"),
            ("b", "switch"),
            ("c", "switch"),
            ("y", "reconsider"),
        )
    }
    proposals = {key: [row(value)] for key, value in zip(review, [1, 2, 3, 3, 4, 5], strict=True)}
    followup._exclude_duplicates(proposals, review, [row(1)])
    assert proposals == {"c": [row(4)]}
    assert review["x0"]["status"] == review["a"]["status"] == review["b"]["status"] == "duplicate_prompt"
    assert review["x1"]["status"] == review["y"]["status"] == "unmatched_comparison"


def test_reject_parent_output_or_modified_exports(tmp_path, monkeypatch):
    monkeypatch.setattr(followup, "PARENT", tmp_path)
    with pytest.raises(ValueError, match="isolated"):
        followup.Followup(None, tmp_path)
    (tmp_path / "registration.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        followup._verify_parent()


def test_direction_filter_matches_explicit_svd():
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(7)
    weights = {
        str(i): torch.randn(shape, generator=generator, dtype=torch.float16)
        for i, shape in enumerate([(12, 5), (5, 12), (7, 7), (4,), (3, 2, 1), (3, 5)])
    }
    refs = {k: torch.randn(v.shape, generator=generator, dtype=v.dtype) for k, v in weights.items()}
    refs["5"] = weights["5"].clone()
    originals = {k: v.clone() for k, v in weights.items()}
    scope = dict(
        model=SimpleNamespace(named_parameters=weights.items),
        case=SimpleNamespace(weight=lambda k, mode: refs[k]),
        torch=torch,
    )
    exec(candidates.PROGRAMS["spectral"], scope)
    for k, w in weights.items():
        if w.ndim != 2 or k == "5":
            assert torch.equal(w, originals[k])
            continue
        d = originals[k].double() - refs[k]
        u, s, vh = torch.linalg.svd(d, full_matrices=False)
        scale = s.square().mean()
        expected = refs[k] + (u * (s * scale / (scale + s.square()))) @ vh
        torch.testing.assert_close(w.float(), expected.float(), atol=0.002, rtol=0.001)
