"""Exercise the actual queue, receipts, comparison and recovery around tiny CPU fixtures."""

import json
import os
import shutil
from copy import deepcopy
from pathlib import Path

import pytest
from safetensors.numpy import load_file

from quiblet import investigator as gen, research_investigator as flow
from quiblet.cases import digest, read_json
from quiblet.learning import plan
from quiblet.supervision import fingerprint
from quiblet_fixtures.checkpoints_sft import _save
from quiblet_fixtures.evaluation import _attempt
from tools.paired_sft import measure, pilot


@pytest.fixture
def queue(case, update, monkeypatch):
    folder, original, saved = update
    root = folder / "pilot"
    monkeypatch.setattr(pilot, "OUTPUT", root)
    monkeypatch.setenv("OPENAI_API_KEY", "never-expose")
    original["config"]["learning_offline"] = True
    inputs = {arm: deepcopy(original) for arm in pilot.prepare.ARMS}
    inputs["correction"]["items"][0]["prompt"] += [6]
    manifest = dict(
        base=original["policy"], arms={arm: dict(job_sha256=fingerprint(job)) for arm, job in inputs.items()}
    )
    paired = dict(
        manifest=pilot.MANIFEST,
        sources=pilot._sources(),
        controls=pilot.evaluation.verified_controls(case),
        versions={"worker": saved["versions"]},
        choices={"0": dict(case="first", offset=0, target=0, other=1)},
    )
    spec = dict(
        config=original["config"],
        settings=plan.DEFAULTS,
        model=original["model"],
        wall_seconds=7200,
        max_turns=12,
        cases=dict(cases=[case]),
        paired=paired,
        jobs=pilot._jobs(manifest),
    )
    calls = []

    def attempt(self, path, case_id, seed, *, policy, split):
        assert "OPENAI_API_KEY" not in os.environ
        assert split == "development" and case_id == case["id"] and seed == 501
        calls.append(("attempt", path.name))
        return {"grade": _attempt(self.root, self.registration, case, path.name, policy)}

    def worker(command, output, *, control):
        assert "OPENAI_API_KEY" not in os.environ
        if command[2] == "tools.paired_sft.measure":
            calls.append(("score", output.parent.name))
            assert json.loads(command[5]) == paired["choices"]
            gen.write(
                output,
                dict(
                    before=1.0,
                    after=1.1,
                    seconds=0.1,
                    mlx_peak_bytes=100,
                    choice_log_odds={"first": {"before": -1.0, "after": 0.1}},
                    checkpoint_sha256=digest(Path(command[3]) / "checkpoint.json"),
                ),
            )
        else:
            assert command[2] == "quiblet.learning.update"
            directory = output.parent
            arm = directory.parent.name
            calls.append(("update", arm))
            assert digest(command[3]) == command[4]
            assert read_json(command[3]) == inputs[arm]
            result = deepcopy(saved)
            result["job_sha256"] = command[4]
            for filename in ("supervised-00000.safetensors", "optimizer.safetensors"):
                shutil.copyfile(folder / filename, directory / filename)
            result["optimizer"]["file"] = str(directory / "optimizer.safetensors")
            params = load_file(folder / "adapter.safetensors")
            if arm == "correction":
                # Reverse the gradient to yield a genuinely distinct comparison arm.
                state = load_file(result["optimizer"]["file"])
                for key in params:
                    if key.endswith("_b"):
                        params[key] *= -1
                        state[key + ".m"] *= -1
                result["optimizer"]["sha256"] = _save(result["optimizer"]["file"], state)
            adapter = directory / "adapter.safetensors"
            result["policy"].update(adapter=str(adapter), sha256=_save(adapter, params))
            gen.write(output, result)
        return dict(status="ok")

    monkeypatch.setattr(pilot, "preflight", lambda: (spec, manifest, inputs))
    monkeypatch.setattr(pilot.PairedStudy, "attempt", attempt)
    monkeypatch.setattr(flow, "controlled_process", worker)
    return root, calls, spec


def test_paired_execution_and_resume(queue):
    root, calls, _ = queue
    report = pilot.run()
    assert os.environ["OPENAI_API_KEY"] == "never-expose"
    assert calls == [
        ("attempt", "base"),
        ("update", "clean"),
        ("score", "clean"),
        ("update", "correction"),
        ("score", "correction"),
        ("attempt", "clean"),
        ("attempt", "correction"),
    ]
    assert report["arms"]["correction"]["independent_success"]
    assert not report["arms"]["clean"]["submitted"]
    assert report["training"]["clean"]["fit"]["after"] > report["training"]["clean"]["fit"]["before"]
    assert read_json(root / "report.json") == report
    calls.clear()
    assert pilot.run() == report and not calls


def test_pause_after_update_does_not_repeat_optimizer(queue, monkeypatch):
    root, calls, _ = queue
    original = flow.controlled_process

    def suspend(command, output, **kwargs):
        result = original(command, output, **kwargs)
        if command[2] == "quiblet.learning.update":
            (root / "PAUSE").touch()
        return result

    monkeypatch.setattr(flow, "controlled_process", suspend)
    with pytest.raises(InterruptedError, match="paused"):
        pilot.run()
    assert calls == [("attempt", "base"), ("update", "clean")]
    assert "OPENAI_API_KEY" in os.environ
    monkeypatch.setattr(flow, "controlled_process", original)
    (root / "PAUSE").unlink()
    pilot.run()
    assert calls.count(("update", "clean")) == 1


@pytest.mark.parametrize(
    "target",
    [
        "clean/update/supervised-00000.safetensors",
        "correction/update/optimizer.safetensors",
        "frozen/base/session/session.json",
        "clean/loss.json",
        "compare/clean/grade/assessment.json",
    ],
)
def test_completed_runs_recheck_evidence_before_reuse(queue, target):
    root, calls, _ = queue
    pilot.run()
    calls.clear()
    (root / "jobs" / target).write_text("{}")
    with pytest.raises(ValueError):
        pilot.run()
    assert not calls


def test_no_queue_change_or_secret_on_failed_preflight(queue, monkeypatch):
    root, calls, spec = queue
    spec["jobs"][2]["policy"] = "clean"
    with pytest.raises(ValueError, match="Unexpected paired study"):
        pilot.run()
    assert not calls and not (root / "registration.json").exists()
    assert os.environ["OPENAI_API_KEY"] == "never-expose"
    spec["jobs"][2]["policy"] = "base"
    pilot.run()
    assert (root / "report.json").is_file()


def test_restart_during_registration(queue):
    root, calls, spec = queue
    root.mkdir()
    gen.write(root / "config.json", spec["config"])
    (root / "registration.json.tmp").write_text("{")
    (root / "unrelated").touch()
    with pytest.raises(ValueError, match="original registered"):
        pilot.run()
    assert not calls
    (root / "unrelated").unlink()
    pilot.run()
    assert (root / "report.json").is_file()


def test_score_worker_after_controller_restart(tmp_path, monkeypatch):
    output = tmp_path / "loss.json"
    calls = []

    def score(directory, choices):
        calls.append(directory)
        return {"after": 1.0}

    monkeypatch.setattr(measure, "measure", score)
    measure.run(tmp_path, output, {})
    measure.run(tmp_path, output, {})
    assert read_json(output) == {"after": 1.0} and calls == [tmp_path]


def test_change_during_comparison_blocks_publication(queue, monkeypatch):
    root, _, _ = queue
    original = pilot.PairedStudy.attempt

    def changed(self, path, *args, **kwargs):
        if path.name == "correction":
            (root / "jobs/clean/loss.json").write_text("{}")
        return original(self, path, *args, **kwargs)

    monkeypatch.setattr(pilot.PairedStudy, "attempt", changed)
    with pytest.raises(ValueError, match="scoring"):
        pilot.run()
    assert not (root / "report.json").exists()


def test_versions_must_match_worker(queue):
    root, calls, spec = queue
    spec["paired"]["versions"]["worker"] = {"mlx": "different"}
    with pytest.raises(ValueError, match="Changed supervised"):
        pilot.run()
    assert ("update", "correction") not in calls
    assert not (root / "report.json").exists()


def test_reject_stale_loss_even_when_after_looks_better(tmp_path):
    checkpoint = tmp_path / "checkpoint.json"
    gen.write(checkpoint, {})
    path = tmp_path / "loss.json"
    gen.write(
        path,
        dict(
            checkpoint_sha256=digest(checkpoint),
            before=0.9,
            after=0.01,
            choice_log_odds={},
            seconds=1.0,
            mlx_peak_bytes=123,
        ),
    )
    with pytest.raises(ValueError, match="scoring"):
        pilot._verify_loss(path, tmp_path, dict(history=[{"objective": 1.0}]), {})
    with pytest.raises(ValueError, match="diagnostics"):
        pilot._verify_loss(path, tmp_path, dict(history=[{"objective": 0.9}]), {"0": {"case": "one"}})
