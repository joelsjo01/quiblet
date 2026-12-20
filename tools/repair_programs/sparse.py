"""Preserve unusually large specialist changes within each tensor."""
from pathlib import Path

from lab import ResearchCase
from safetensors.torch import save_file
import torch


def investigate(case_dir, output_dir):
    case = ResearchCase(case_dir)
    patch = {}
    for key in case.indices["updated"]:
        original = case.weight(key, "reference")
        updated = case.weight(key)
        change = (updated.float() - original.float()).abs()
        scale = change.square().mean().sqrt()
        patch[key] = torch.where(change > 2 * scale, updated, original)
    path = Path(output_dir) / "sparse.safetensors"
    save_file(patch, path)
    return str(path)
