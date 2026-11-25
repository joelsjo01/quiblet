"""Public bundle integrity and validation of data-only weight patches."""

from pathlib import Path

import torch
from safetensors import safe_open

from .cases import digest, read_json


def _relative(name):
    value = Path(name)
    if not isinstance(name, str) or value.is_absolute() or ".." in value.parts or not value.parts:
        raise ValueError("Expected a relative artifact path")
    return value


def _verify_bundle(bundle, expected=None):
    bundle = Path(bundle)
    if expected and digest(bundle / "case.json") != expected:
        raise ValueError("Research case manifest changed")
    info = read_json(bundle / "case.json")
    if info.get("version") != 1:
        raise ValueError("Unknown research case version")
    for name, checksum in info["files"].items():
        path = bundle / _relative(name)
        if path.is_symlink() or not path.is_file() or digest(path) != checksum:
            raise ValueError("Changed research input: " + name)
    return info


def validate_patch(bundle, patch):
    """Validate data only against original names/shapes/dtypes and finite values."""
    info, patch = _verify_bundle(bundle), Path(patch)
    specs = info["parameters"]
    if patch.is_symlink() or not patch.is_file() or patch.suffix != ".safetensors":
        raise ValueError("Patch must be a regular safetensors file")
    if patch.stat().st_size > sum(v["bytes"] for v in specs.values()) + 2 * 1024 * 1024:
        raise ValueError("Patch exceeds the complete parameter size")
    with safe_open(patch, framework="pt", device="cpu") as tensors:
        names = list(tensors.keys())
        if not set(names) <= set(specs):
            raise ValueError("Patch contains unknown/non-parameter names")
        for name in names:
            if list(tensors.get_slice(name).get_shape()) != specs[name]["shape"]:
                raise ValueError("Patch parameter shape differs: " + name)
            value = tensors.get_tensor(name)
            if str(value.dtype) != specs[name]["dtype"] or not value.is_floating_point() or not torch.isfinite(value).all():
                raise ValueError("Patch parameter dtype/value invalid: " + name)
    return {"sha256": digest(patch), "bytes": patch.stat().st_size,
            "names": sorted(names), "empty": not names}
