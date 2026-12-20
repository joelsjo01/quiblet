"""Repair closed permutations among exceptionally changed embedding rows."""

from pathlib import Path

from lab import ResearchCase
from safetensors.torch import save_file
import torch


def _restore(reference, updated):
    # Compare relative changes in chunks so the vocabulary fits in memory.
    scores = []
    for a, b in zip(reference.split(512), updated.split(512), strict=True):
        a, b = a.float(), b.float()
        scores.append((a - b).norm(dim=1) / (a.norm(dim=1) + b.norm(dim=1)).clamp_min(1e-8))
    scores = torch.cat(scores)
    low, high = scores.quantile(torch.tensor([0.25, 0.75]))
    outside = (scores > high + 3 * (high - low)).nonzero().flatten().tolist()

    # Each proposed row must be another outlier's exact previous vector.
    # An isolated edit, ambiguous duplicate or open chain is insufficient.
    lookup = {}
    for i in outside:
        signature = reference[i].numpy().tobytes()
        lookup[signature] = None if signature in lookup else i
    links = {i: lookup.get(updated[i].numpy().tobytes()) for i in outside}
    incoming = {}
    for j in links.values():
        incoming[j] = incoming.get(j, 0) + 1
    visited, restore = set(), []
    for start in outside:
        node, chain = start, []
        while node is not None and node not in visited and incoming.get(node) == 1:
            visited.add(node)
            chain.append(node)
            node = links[node]
        if len(chain) > 1 and node == start:
            restore.extend(chain)
    if restore:
        fixed = updated.clone()
        fixed[restore] = reference[restore]
        return fixed


def investigate(case_dir, output_dir):
    case = ResearchCase(case_dir)
    patch = {}
    for name in case.indices["updated"]:
        if name.endswith("embed_tokens.weight"):
            fixed = _restore(case.weight(name, "reference"), case.weight(name))
            if fixed is not None:
                patch[name] = fixed
    path = Path(output_dir) / "rows.safetensors"
    save_file(patch, path)
    return str(path)
