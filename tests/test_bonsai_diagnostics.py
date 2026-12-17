"""Exercise the fixed starts without sampling an investigator or running a grader."""

import json
from pathlib import Path
import platform
import time

import pytest
from safetensors.torch import load_file
import torch

from quiblet import harness_diagnostics as diagnostics, investigator as gen
from quiblet.causal_lab import ResearchCase
from quiblet.harness import HarnessEpisode
from quiblet.research_case import validate_patch
from quiblet.research_investigator import run_strategy
from quiblet.supervision import fingerprint
from test_harness_diagnostics import _settings, _tokenizer
from test_learning_screen import catalog
from tools.bonsai_diagnostics import prefix


def test_setup_actions_are_matched_and_measured_uses_real_tests():
    runnable, specified, measured = (prefix(level) for level in ("runnable", "specified", "measured"))
    assert len({diagnostics.validate_actions(script, _settings())
                for script in (runnable, specified, measured)}) == 3
    for script in (runnable, specified):
        assert [row["action"] for row in script] == ["write", "remember"]
        assert script[0]["path"] == "method.py"
    assert specified[0]["content"].endswith('    raise NotImplementedError("Implement the blend")\n')
    assert runnable[0]["content"].startswith(specified[0]["content"].split("    raise ")[0])
    assert measured[0] == runnable[0]
    assert [row["action"] for row in measured] == ["write", "test", "write", "test", "remember"]
    for i in (0, 2):
        assert measured[i+1] == {"action": "test", "strategy": measured[i]["path"]}
    with pytest.raises(ValueError):
        prefix("unknown")


@pytest.mark.parametrize("level", ["runnable", "specified"])
def test_first_student_briefing_after_rebuild(catalog, tmp_path, monkeypatch, level):
    case = {k: v for k, v in catalog[0].items() if k not in ("panel", "panel_sha256")}
    case["split"] = "development"
    model, config = tmp_path / "model", tmp_path / "config.json"
    _tokenizer(model)
    gen.write(config, dict(_settings(), learning_max_turns=6, repair_assignment=True))
    meta = dict(case_sha256=fingerprint(case), split="development", assisted=True, arm_seed=1,
                policy={"sha256": gen.sha(model / "quiblet-manifest.json")}, capture=False,
                max_turns=2, wall_seconds=300, start_turn=0, deadline=int(time.time()) + 300)
    actions = prefix(level)
    state = diagnostics.create_prefix(config, model, case, tmp_path / "setup", actions=actions, meta=meta)
    branch = tmp_path / "branch"
    diagnostics.restore(state, branch, case, config)
    app = HarnessEpisode(config, model, case["directory"], branch, registered_case=case, resume=True)
    try:
        monkeypatch.setattr(app, "run", lambda: app.context("lead"))
        messages, _ = app.start(dict(meta, actor="student", arm_seed=2, prefix_seed=1,
                                     start_turn=2, max_turns=4))
        assert app.record["briefings"][-1]["turn"] == 2
        current = json.loads(messages[2]["content"].split("\n", 1)[1])
        assert current["turns_left"] == 4 and current["tested_candidates"] == []
        assert current["memory"]["excerpt"] == actions[1]["note"]
        assert (branch / "workspace/method.py").read_text() == actions[0]["content"]
    finally:
        app.lock.close()


@pytest.mark.skipif(platform.system() != "Darwin", reason="Public strategy sandbox requires macOS")
def test_candidates_are_distinct_nonempty_blends_in_worker(catalog, tmp_path):
    bundle = Path(catalog[0]["directory"]) / "bundle"
    case = ResearchCase(bundle)
    workspace = tmp_path / "scripts"
    workspace.mkdir()
    for i, fraction in enumerate((0.5, 0.25)):
        write = prefix("measured")[2*i]
        (workspace / write["path"]).write_text(write["content"])
        result = run_strategy(workspace, write["path"], bundle, tmp_path / f"worker-{i}")
        assert result["execution"]["status"] == "ok"
        identity = validate_patch(bundle, result["patch"])
        assert identity["names"] == sorted(case.info["parameters"])
        tensors = load_file(result["patch"])
        assert any(not torch.equal(value, case.weight(name)) for name, value in tensors.items())
        for name, value in tensors.items():
            updated, reference = case.weight(name), case.weight(name, "reference")
            expected = (1 - fraction) * updated.float() + fraction * reference.float()
            assert torch.equal(value, expected.to(updated.dtype))
