"""Align SwiGLU neuron coordinates by cosine before blending two checkpoints."""

from pathlib import Path

from lab import ResearchCase
from safetensors.torch import save_file
import torch


def _match(reference, updated):
    # Find the updated neuron for each reference neuron. Reject weak, ambiguous
    # or many-to-one matches. Bound scratch memory by processing row blocks.
    if reference.ndim != 2 or updated.shape != reference.shape or reference.shape[0] < 2:
        raise ValueError("Invalid gate tensors")
    source = torch.nn.functional.normalize(updated.float(), dim=1).T
    blocks = []
    for chunk in reference.split(256):
        sims = torch.nn.functional.normalize(chunk.float(), dim=1) @ source
        scores, indices = sims.topk(2, dim=1)
        if not ((scores[:, 0] > 0.90) & (scores[:, 0] - scores[:, 1] > 0.10)).all():
            return None
        blocks.append(indices[:, 0])
    order = torch.cat(blocks)
    if order.unique().numel() != len(order):
        return None
    return order


@torch.inference_mode()
def investigate(case_dir, output_dir):
    case = ResearchCase(case_dir)
    suffix = "mlp.gate_proj.weight"
    patch = {}
    for key in case.indices["updated"]:
        if not key.endswith(suffix):
            continue
        prefix = key[: -len(suffix)] + "mlp."
        parts = (("gate", 0), ("up", 0), ("down", 1))
        order = _match(case.weight(key, "reference"), case.weight(key))
        if order is None:
            # Some neurons have near-duplicate gates. Require a consistent
            # match using the joint input, gate, and output signatures.
            def signatures(role):
                rows = []
                for part, dim in parts:
                    tensor = case.weight(prefix + part + "_proj.weight", role)
                    rows.append(torch.nn.functional.normalize(tensor.float().movedim(dim, 0), dim=1))
                return torch.cat(rows, dim=1)

            order = _match(signatures("reference"), signatures("updated"))
            if order is None:
                raise ValueError("Ambiguous neuron correspondence")
        for part, dim in parts:
            name = prefix + part + "_proj.weight"
            updated = case.weight(name)
            reference = case.weight(name, "reference")
            if updated.ndim != 2 or updated.shape != reference.shape or updated.shape[dim] != len(order):
                raise ValueError("Incompatible SwiGLU dimensions")
            aligned = updated.index_select(dim, order).float()
            # A gate match alone cannot demonstrate that the two other
            # projections share this coordinate system.
            score = torch.nn.functional.cosine_similarity(aligned, reference.float(), dim=1 - dim)
            if not (score > 0.90).all():
                raise ValueError("Inconsistent projection correspondence")
            patch[name] = torch.lerp(aligned, reference.float(), 0.5).half()
    if not patch:
        raise ValueError("No compatible SwiGLU blocks")
    for key in case.indices["updated"]:
        if key not in patch:
            patch[key] = torch.lerp(
                case.weight(key).float(), case.weight(key, "reference").float(), 0.5
            ).half()
    path = Path(output_dir) / "aligned.safetensors"
    save_file(patch, path)
    return str(path)
