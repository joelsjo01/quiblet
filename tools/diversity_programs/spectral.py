"""Hard-threshold the singular values of updates to decoder projections."""

from pathlib import Path

from lab import ResearchCase
from safetensors.torch import save_file
import torch


def filter_update(delta):
    # Gavish and Donoho, arXiv:1305.5870 eq. (5), unknown noise scale.
    u, s, vh = torch.linalg.svd(delta, full_matrices=False)
    b = min(delta.shape) / max(delta.shape)
    cutoff = (0.56 * b**3 - 0.95 * b**2 + 1.82 * b + 1.43) * torch.quantile(s, 0.5)
    keep = s > cutoff
    return (u[:, keep] * s[keep]) @ vh[keep]


@torch.inference_mode()
def investigate(case_dir, output_dir):
    case = ResearchCase(case_dir)
    patch = {}
    for key in case.indices["updated"]:
        if ".layers." not in key:
            continue
        value = case.weight(key)
        if value.ndim != 2 or not torch.is_floating_point(value):
            continue
        base = case.weight(key, "reference").float()
        delta = value.float() - base
        if not delta.any():
            continue
        patch[key] = (base + filter_update(delta)).half().contiguous()
    path = Path(output_dir) / "spectral.safetensors"
    save_file(patch, path)
    return str(path)
