"""Assisted starts for the public TactLM development case, never training data."""


def _strategy(path, fraction, *, stub=False):
    source = f'''from pathlib import Path

import torch
from lab import ResearchCase
from safetensors.torch import save_file


def investigate(case_dir, output_dir):
    """Move each updated parameter {fraction:.0%} toward the reference in float32.

    Use the names in case.info["parameters"]. Save replacements in the
    original dtype to patch.safetensors under output_dir and return its path.
    """
    case = ResearchCase(case_dir)
'''
    if stub:
        source += '    raise NotImplementedError("Implement the blend")\n'
    else:
        source += f'''    patch = {{}}
    for name in case.info["parameters"]:
        updated = case.weight(name, "updated")
        reference = case.weight(name, "reference")
        patch[name] = torch.lerp(updated.float(), reference.float(), {fraction}).to(updated.dtype)
    path = Path(output_dir) / "patch.safetensors"
    save_file(patch, path)
    return path
'''
    return {"action": "write", "path": path, "content": source}


def prefix(level):
    """Match the first student turn across runnable and specified starts.

    For measured starts, use compact test memory to pin both actual results.
    Every test in this prefix belongs to the script, never the investigator.
    """
    if level in ("runnable", "specified"):
        stub = level == "specified"
        status = "a stub to implement" if stub else "a runnable implementation"
        return [
            _strategy("method.py", 0.5, stub=stub),
            {"action": "remember", "note": (
                f"method.py contains {status}. The proposed experiment moves every updated "
                "parameter halfway toward the reference in float32, then restores its dtype. "
                "It is untested. Can it recover losses while keeping gains and stable answers?")},
        ]
    if level == "measured":
        return [
            _strategy("method.py", 0.5),
            {"action": "test", "strategy": "method.py"},
            _strategy("alternative.py", 0.25),
            {"action": "test", "strategy": "alternative.py"},
            {"action": "remember", "note": (
                "method.py and alternative.py move the updated parameters 50% and 25% toward "
                "the reference, respectively. Compare both public tests for losses recovered, "
                "gains kept and stable answers broken before choosing a candidate.")},
        ]
    raise ValueError(f"Unknown diagnostic level: {level!r}")
