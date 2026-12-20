"""Use real public scoring and selection with small mock strategy and measurement workers."""

import hashlib
import json
from pathlib import Path

import pytest

from quiblet.cases import digest, read_json, write_json
from quiblet.learning.teacher import make_teacher
from quiblet.supervision import fingerprint
from tools import diverse_selection as selection


def _rows(recovered):
    results = []
    for role, before, after in (("loss", True, False), ("gain", False, True), ("guard", True, True)):
        for i in range(64):
            key = f"{role}-{i}"
            results.append(
                dict(
                    id=key,
                    family=key,
                    behavior=role,
                    reference=before,
                    updated=after,
                    proposed=after or i < recovered,
                )
            )
    return results


@pytest.fixture
def trial(tmp_path, monkeypatch):
    root = tmp_path / "input"
    controls = tmp_path / "controls"
    output = tmp_path / "candidate"
    private = dict(healthy=False, bundle=str(root / "bundle"), screen={"public_ids": {}})
    write_json(root / "private.json", private)
    rules = {
        key: dict(
            role=role,
            min_change=0.1 if key != "guard" else 0,
            min_recovery=0.3,
            min_gain_retention=0.7,
            max_loss=0 if key == "loss" else 0.15,
            min_updated_accuracy=0.7 if key != "loss" else 0,
        )
        for key, role in (("loss", "regression"), ("gain", "gain"), ("guard", "guard"))
    }
    limits = dict(contract=dict(alpha=0.05, behaviors=rules), max_stable_damage=0.05)
    panel = tmp_path / "rules.json"
    write_json(
        panel,
        dict(
            private_sha256=digest(root / "private.json"),
            **limits,
            split="train",
            screen="never open this independent screen",
        ),
    )
    entry = dict(
        id="train-secret-case-name",
        split="train",
        directory=str(root),
        private_sha256=digest(root / "private.json"),
        panel=str(panel),
        panel_sha256=digest(panel),
    )
    config = dict(
        case=entry,
        qualification_sha256="q",
        fractions=[0.25, 0.50, 0.75],
        source_sha256=digest(selection.comparison.__file__),
    )
    write_json(controls / "registration.json", config)
    (controls / "controls.json").write_text("Private results must never be opened.")
    monkeypatch.setattr(selection.causal_case, "load_private", lambda p: (read_json(p), {}))
    monkeypatch.setattr(selection.causal_lab, "ResearchCase", lambda path: object())

    def run(*, alternatives, first=True, blend=40, other=64, fault=None):
        baseline = []
        recovery = {}
        for i, fraction in enumerate((0.0, 1.0, 0.25, 0.5, 0.75)):
            name = "blend_" + str(fraction).replace(".", "_")
            recovery[name] = blend if fraction == 0.5 or fault == "flat" else 0
            outcome = selection.score_outcomes(_rows(recovery[name]), **limits)
            path = controls / f"candidate-{i}/public.json"
            write_json(path, {"index": i})
            rank = list(selection.comparison._rank(outcome, fraction))
            baseline.append(
                dict(
                    index=i,
                    reference_fraction=fraction,
                    rank=rank,
                    outcome=outcome,
                    public_sha256=digest(path),
                    patch_sha256=hashlib.sha256(name.encode()).hexdigest(),
                )
            )
        idx = max(baseline[2:], key=lambda b: b["rank"])["index"]
        if fault == "rank":
            baseline[idx]["rank"][1] = -1
        write_json(
            controls / "selection.json",
            dict(
                public=baseline,
                case_sha256=fingerprint(entry),
                qualification_sha256="q",
                choices={"blend": idx},
            ),
        )

        def strategy(source, name, bundle, folder, **kwargs):
            assert bundle == private["bundle"] and list(source.iterdir()) == [source / name]
            compile((source / name).read_text(), name, "exec")
            if fault == "invalid" and name == "contrast.py":
                return dict(execution=dict(status="execution_error"), patch=None)
            folder.mkdir()
            path = folder / "patch.safetensors"
            path.write_text("changed" if fault == "patch" else Path(name).stem)
            return dict(execution=dict(status="ok"), patch=str(path), patch_sha256=digest(path))

        def measure(metadata, public_rules, pair, patch, path, endpoint, control):
            assert metadata == private and public_rules == limits
            name = patch.read_text()
            write_json(path, {"name": name})
            return _rows(2 if fault == "replay" else recovery.get(name, other))

        monkeypatch.setattr(selection.flow, "run_strategy", strategy)
        monkeypatch.setattr(selection.comparison, "_public", measure)
        actions = selection.select(entry, controls, output, dict(first=first, alternatives=alternatives))
        return actions, read_json(output / "choice.json")

    return run


@pytest.mark.parametrize("first", [True, False])
def test_rank_once_and_present_both_orders(trial, tmp_path, first):
    actions, choice = trial(alternatives=["depth", "columns"], first=first)
    make_teacher(dict(provider="scripted", actions=actions), tmp_path)
    assert len(actions) <= 8
    assert choice["selected"] == actions[-2]["test"] == (0 if first else 1)
    assert choice["method"] == "depth"
    assert choice["patch_sha256"] == choice["tests"][choice["selected"]]["patch_sha256"]
    assert [a["strategy"] for a in actions if a["action"] == "test"] == [
        t["strategy"] for t in choice["tests"]
    ]
    assert {t["method"] for t in choice["tests"]} == {"depth", "blend"}
    assert choice["actions_sha256"] == fingerprint(actions)
    assert not list((tmp_path / "candidate").rglob("*.safetensors"))
    assert all(v not in json.dumps(actions) for v in ("train-secret-case-name", "reward", "case_sha256"))


def test_equal_scores_use_a_lower_scoring_blend_for_contrast(trial):
    _, choice = trial(alternatives=["sparse", "attention"], other=40)
    assert [t["reference_fraction"] for t in choice["tests"]] == [0.5, 0.25]


def test_no_teaching_if_every_public_outcome_ties(trial):
    actions, choice = trial(alternatives=["contrast", "depth"], other=40, fault="flat")
    assert actions is None and not choice["tests"]


def test_distinct_earlier_blend_for_invalid_alternative(trial):
    actions, choice = trial(alternatives=["contrast"], fault="invalid", first=False)
    assert choice["candidates"][-1]["status"] == "invalid"
    assert [t["reference_fraction"] for t in choice["tests"]] == [0.25, 0.50]
    assert len({a["path"] for a in actions if a["action"] == "write"}) == 2


def test_no_success_retains_all_public_failures(trial):
    actions, choice = trial(alternatives=["attention"], blend=0, other=0)
    assert actions is None and not choice["tests"] and choice["patch_sha256"] is None
    assert len(choice["candidates"]) == 4


@pytest.mark.parametrize("fault", ["patch", "rank", "replay"])
def test_no_selection_after_control_change(trial, tmp_path, fault):
    with pytest.raises(ValueError):
        trial(alternatives=["sparse"], fault=fault)
    assert not (tmp_path / "candidate/choice.json").exists()


@pytest.mark.parametrize("methods", [["../other"], ["sparse", "sparse"]])
def test_only_registered_alternatives(trial, methods):
    with pytest.raises(ValueError, match="reviewed"):
        trial(alternatives=methods)
