"""Keep specialist attention, transplant the rest from the parent."""
from pathlib import Path

from lab import ResearchCase
from safetensors.torch import save_file


def investigate(case_dir, output_dir):
    case = ResearchCase(case_dir)
    patch = {}
    for key in case.indices["updated"]:
        if ".self_attn." not in key:
            patch[key] = case.weight(key, "reference")
    if not 0 < len(patch) < len(case.indices["updated"]):
        raise ValueError("Expected distinct attention and non-attention weights")
    path = Path(output_dir) / "attention.safetensors"
    save_file(patch, path)
    return str(path)
