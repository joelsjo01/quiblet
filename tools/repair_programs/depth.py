"""Preserve early specialization while restoring more of the final layers."""
from pathlib import Path
import re

from lab import ResearchCase
from safetensors.torch import save_file
import torch


def investigate(case_dir, output_dir):
    case = ResearchCase(case_dir)
    layers = {}
    for key in case.indices["updated"]:
        match = re.search(r"(?:^|\.)layers\.(\d+)\.", key)
        if match:
            layers[key] = int(match[1])
    last = max(layers.values())
    if not last or set(layers.values()) != set(range(last + 1)):
        raise ValueError("Expected contiguous decoder blocks")
    weights = {}
    for key, index in layers.items():
        updated = case.weight(key).float()
        reference = case.weight(key, "reference").float()
        weights[key] = torch.lerp(updated, reference, 0.2 + 0.7 * index / last).half()
    path = Path(output_dir) / "depth.safetensors"
    save_file(weights, path)
    return str(path)
