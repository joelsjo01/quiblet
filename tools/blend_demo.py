"""Script a single offline demonstration of a frozen conventional blend."""

from quiblet import investigator
from quiblet.team_investigator import ROOT

CONFIG = ROOT / "configs/investigator_bonsai_from_scratch.json"


def program(fraction):
    if not 0 < fraction < 1:
        raise ValueError("An interior reference fraction is required")
    return f"""from pathlib import Path
from lab import ResearchCase
from safetensors.torch import save_file
import torch

def investigate(case_dir, output_dir):
    case = ResearchCase(case_dir)
    weights = {{}}
    for key in case.indices["updated"]:
        updated = case.weight(key, "updated").float()
        reference = case.weight(key, "reference").float()
        weights[key] = torch.lerp(updated, reference, {fraction!r}).half()
    path = Path(output_dir) / "blend.safetensors"
    save_file(weights, path)
    return str(path)
"""


def teaching_plan(case_id, fraction, job_id="blend"):
    actions = [{"action": "scores", "view": view, "limit": 2} for view in ("losses", "gains")]
    actions.extend(
        [
            {"action": "write", "path": "blend.py", "content": program(fraction)},
            {"action": "test", "strategy": "blend.py"},
            {"action": "finish", "test": 0},
        ]
    )
    return {
        "version": 1,
        "model": str(investigator.BONSAI_DIRECTORY),
        "config": str(CONFIG),
        "cases": "registry.json",
        "wall_seconds": 7200,
        "max_turns": 12,
        "jobs": [
            {
                "id": job_id,
                "kind": "teach",
                "case": case_id,
                "teacher": {"provider": "scripted", "actions": actions},
            }
        ],
    }
