"""The submitted script sees only ordinary public tensors."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file

from tools import constructed_sources


def test_find_closed_cycles_only(monkeypatch, tmp_path):
    script = Path(constructed_sources.__file__).parent / "diversity_programs/rows.py"
    spec = importlib.util.spec_from_file_location("repair", script)
    repair = importlib.util.module_from_spec(spec)
    embed = "model.embed_tokens.weight"
    reference = torch.eye(64, dtype=torch.float16)
    updated = reference.clone()
    updated[[6, 44, 47]] = updated[[44, 47, 6]]
    updated[17] = reference[15]  # open chain
    updated[29, 7] = 0.125  # an unrelated change
    old = updated.clone()
    case = SimpleNamespace(
        indices={"updated": {embed: 0}},
        weight=lambda key, role="updated": updated if role == "updated" else reference,
    )
    monkeypatch.setitem(sys.modules, "lab", SimpleNamespace(ResearchCase=lambda _: case))
    spec.loader.exec_module(repair)
    path = repair.investigate(None, tmp_path)
    patch = load_file(path)
    expected = updated.clone()
    expected[[6, 44, 47]] = reference[[6, 44, 47]]
    assert list(patch) == [embed] and torch.equal(patch[embed], expected)
    assert torch.equal(updated, old)
    assert repair._restore(reference, reference) is None
    assert repair._restore(reference, expected) is None
    # A duplicate target position is evidence against an unambiguous exchange.
    updated[31] = reference[47]
    assert repair._restore(reference, updated) is None
