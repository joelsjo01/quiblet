"""Keep the most changed input channels of each linear map as a group."""
from pathlib import Path

from lab import ResearchCase
from safetensors.torch import save_file
import torch


def investigate(case_dir, output_dir):
    case = ResearchCase(case_dir)
    patch = {}
    for key in case.indices["updated"]:
        updated = case.weight(key)
        if updated.ndim != 2 or "embed_tokens" in key or "lm_head" in key:
            continue
        reference = case.weight(key, "reference")
        energy = (updated.float() - reference.float()).square().sum(0)
        if not energy.any():
            continue
        # A tie at the median keeps the whole tied group together.
        mask = energy >= energy.median()
        patch[key] = torch.where(mask, updated, reference)
    if not patch:
        raise ValueError("No changed linear maps")
    path = Path(output_dir) / "columns.safetensors"
    save_file(patch, path)
    return str(path)
