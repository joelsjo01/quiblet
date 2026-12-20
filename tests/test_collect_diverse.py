import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from quiblet.cases import digest, publish_json, read_json
from tools import collect_diverse as queue, diversity_catalog as catalog, semantic_tasks


def recipe():
    return dict(
        slug="evidence-judge-135",
        source="existing",
        tasks=["invoice-id", "closed", "record"],
        alternatives=["spectral", "margin"],
        first=False,
        seed=300,
        content="format",
        phenomenon="Booleans",
    )


def test_plans_require_distinct_inputs_and_reviewed_methods():
    r = recipe()
    base = {"cases": []}
    queue.check_plan([r], base)
    for change in (
        dict(first=1),
        dict(tasks=["x", "y", "x"]),
        dict(seed=True),
        dict(content="excellent"),
        dict(alternatives=["margin", "margin"]),
        dict(alternatives=["residual"]),
        dict(alternatives=["custom"]),
    ):
        with pytest.raises(ValueError):
            queue.check_plan([dict(r, **change)], base)
    with pytest.raises(ValueError):
        queue.check_plan([r, r], base)


def test_discovery_disjoint_from_full_prefrozen_catalog():
    r = recipe()
    data = catalog.panels(r)
    prompts = {
        catalog.normalized(semantic_tasks.example(r["slug"], t, i)[0])
        for t in r["tasks"]
        for i in [*range(24), *range(456, 504)]
    }
    for panel in data.values():
        assert len(panel) == 648
        for row in panel:
            value = catalog.normalized(row["prompt"])
            assert value not in prompts
            prompts.add(value)
    assert len(prompts) == 504 * 3
    assert catalog.normalized(" a  b ç") == catalog.normalized(" A B c\u0327")


@pytest.mark.parametrize("task", ["more", "times", "less", "subtract", "total", "case-number"])
def test_distinct_numeric_questions(task):
    examples = [semantic_tasks.example("evidence-judge-360", task, i) for i in range(504)]
    assert len({q for q, _ in examples}) == 504
    if task != "case-number":
        assert len({tuple(a["equation"]) for _, a in examples}) == 504


def test_controls_keep_only_regenerable_patches_in_scratch(tmp_path):
    source = tmp_path / "scratch"
    folder = source / "candidate-0"
    folder.mkdir(parents=True)
    (folder / "patch.safetensors").write_bytes(b"example")
    publish_json(folder / "public.json", {"measurement": 42})
    publish_json(source / "selection.json", {"public": []})
    publish_json(source / "controls.json", {"selection_sha256": digest(source / "selection.json")})
    out = tmp_path / "staged"
    queue._controls_copy(source, out)
    assert (folder / "patch.safetensors").exists()
    assert not (out / "candidate-0/patch.safetensors").exists()
    assert read_json(out / "candidate-0/public.json") == {"measurement": 42}


def test_started_never_gets_a_retry(tmp_path, monkeypatch):
    reg = {"recipe": recipe()}
    monkeypatch.setattr(queue.expansion_cases, "verify", lambda *a: reg)
    monkeypatch.setattr(queue, "_trial", lambda *a: pytest.fail("unexpected retry"))
    publish_json(tmp_path / "started.json", {"registration": "pin", "started_unix": 0.0})
    with pytest.raises(ValueError, match="started"):
        queue._result(tmp_path, recipe(), "changed", {})
    result = queue._result(tmp_path, recipe(), "pin", {})
    assert result["status"] == "interrupted" and queue._result(tmp_path, recipe(), "pin", {}) == result
    start = tmp_path / "started.json"
    start.rename(tmp_path / "saved.json")
    with pytest.raises(ValueError, match="without a recorded start"):
        queue._result(tmp_path, recipe(), "pin", {})
    (tmp_path / "saved.json").rename(start)
    path = tmp_path / "teaching/matched"
    path.mkdir(parents=True)
    publish_json(path / "summary.json", {})
    with pytest.raises(ValueError, match="Contradictory"):
        queue._result(tmp_path, recipe(), "pin", {})


def strategy(monkeypatch, method):
    src = Path(queue.__file__).parent / "diversity_programs" / (method + ".py")
    spec = importlib.util.spec_from_file_location(method, src)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "lab", SimpleNamespace(ResearchCase=None))
    spec.loader.exec_module(module)
    return module


def test_spectral_low_rank_and_noise(monkeypatch):
    program = strategy(monkeypatch, "spectral")
    values = torch.diag(torch.tensor([20.0, 1.0, 1.0, 1.0]))
    assert torch.allclose(program.filter_update(values), torch.diag(torch.tensor([20.0, 0.0, 0.0, 0.0])))
    assert not program.filter_update(torch.zeros(5, 3)).any()


def test_margin_raises_logit_against_rivals_including_self(monkeypatch):
    program = strategy(monkeypatch, "margin")
    head = SimpleNamespace(weight=torch.eye(3))
    norm = SimpleNamespace(weight=torch.ones(3))
    h = torch.tensor([[0.0, 2.0, 1.0]])
    out = program.shift(head, norm, h, torch.tensor([[1, 2, 0]]), torch.tensor([0]), 1.0)
    assert (h + out).argmax().item() == 0
    assert torch.isfinite(out).all()
    assert not program.shift(head, norm, h, torch.tensor([[0]]), torch.tensor([0]), 1.0).any()
