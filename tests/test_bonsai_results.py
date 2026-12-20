"""Use the real frozen queue and tiny public fixtures, without MLX inference."""

import json
import sys

import pytest
import torch
from safetensors.torch import save_file

from quiblet import harness, harness_metrics, investigator as gen
from tools import bonsai_results


def test_read_only_cli_audits_unaided_and_scripted_starts(pilot, capsys, monkeypatch):
    plan, root, calls = pilot
    plan.update(seeds=[1])
    assisted = root.with_name("assisted")
    harness.register(plan, root)
    harness.resume(root)
    harness.register(
        dict(plan, prefix=[dict(action="write", path="method.py", content="pass")], arms={"given": {}}),
        assisted,
    )
    harness.resume(assisted)
    cache = assisted / "attempt-000/session/workspace/.quiblet-benchmark"
    cache.mkdir(exist_ok=True)
    (cache / "unsubmitted.py").write_text("raise AssertionError()")
    capsys.readouterr()

    def files():
        return {p: p.stat().st_mtime_ns for d in (root, assisted) for p in d.rglob("*")}

    before = files()
    monkeypatch.setattr(sys, "argv", ["bonsai_results", str(root), str(assisted)])
    bonsai_results.main()
    a, b = json.loads(capsys.readouterr().out)["comparisons"]
    assert files() == before and len(calls) == 3
    assert [s["arm"] for s in a["starts"]] == ["current", "program_first"]
    assert all(not s["assisted"] and s["selected"] is None for s in a["starts"])
    (start,) = b["starts"]
    assert start["assisted"] and start["prefix_turns"] == start["student_turns"] == 1
    assert start["prefix_sources"] == start["final_sources"] and set(start["final_sources"]) == {"method.py"}
    assert start["first"]["python_source"] is None and start["reached_by_student_turn"]["6"] == []
    assert start["output_tokens"] == 17 and start["generation_seconds"] == 0.25
    (assisted / "attempt-000/session/workspace/method.py").write_text("revision")
    with pytest.raises(ValueError, match="workspace changed"):
        bonsai_results.analyze(assisted)

    progress = gen.read(root / "progress.json")
    gen.write(root / "progress.json", dict(progress, phase="running"))
    with pytest.raises(ValueError, match="complete"):
        bonsai_results.analyze(root)
    gen.write(root / "progress.json", progress)
    report = gen.read(root / "report.json")
    gen.write(root / "report.json", dict(report, attempts=[]))
    with pytest.raises(ValueError, match="report"):
        bonsai_results.analyze(root)
    gen.write(root / "report.json", report)
    (root / "attempt-000/session/turn-000/raw-response.txt").write_text("different")
    with pytest.raises(ValueError, match="changed"):
        bonsai_results.analyze(root)
    (assisted / "prefix/session/session.json").write_text("{}")
    with pytest.raises(ValueError, match="altered job"):
        bonsai_results.analyze(assisted)


def test_selected_scripted_version_and_later_changed_program_use_student_clock(tmp_path):
    case = tmp_path / "case"
    (case / "updated").mkdir(parents=True)
    gen.write(case / "updated/model.safetensors.index.json", {"weight_map": {"a": "original.safetensors"}})
    save_file({"a": torch.zeros(1).half()}, case / "updated/original.safetensors")
    for split in ("fit", "verify"):
        gen.write(case / f"{split}.json", list(range(10)))
    scores = dict(
        questions=10,
        losses=2,
        recovered=1,
        gains=3,
        gains_kept=2,
        updated_correct=6,
        newly_wrong=2,
        continuous_metrics={"metric": dict(questions=2, updated_mean=0.5, candidate_mean=0.75)},
    )
    totals = {s: {"totals": scores} for s in ("fit", "verify")}
    history, tests = [], []

    def turn(action, source, **obs):
        history.append(
            dict(
                turn=len(history),
                actions=[{"action": action}],
                observations=[obs],
                prompt_tokens_sha256="hash",
                python_sources={"method.py": source},
                elapsed_seconds=len(history) + 1,
            )
        )

    for i, source in enumerate(("given", "revision")):
        path = tmp_path / f"patch-{i}.safetensors"
        save_file({"a": torch.full((1,), float(i)).half()}, path)
        tests.append(
            dict(
                strategy="method.py",
                files={"method.py": source},
                execution={},
                wall_seconds=1,
                patch=str(path),
                patch_sha256=gen.sha(path),
                validation={"empty": False},
            )
        )
        turn("write", source)
        turn("test", source, test=i, valid=True, development={"scores": totals})
        if not i:
            for _ in range(5):
                turn("scores", source)
    turn("finish", "revision", status="finished", selected_test=0)
    record = dict(
        learning=dict(start_turn=2, max_turns=8, assisted=True, wall_seconds=300),
        generations=[{"finish_reason": "stop"} for _ in history],
        turns=history,
        tests=tests,
        selection={"test": 0},
        termination="model_finish",
    )
    outcome = dict(
        scope="public",
        assisted=True,
        submitted=True,
        status="diagnostic",
        success=None,
        termination="model_finish",
        replayed=False,
    )
    row = dict(
        arm="given",
        seed=1,
        elapsed_seconds=30,
        metrics=harness_metrics.trace_metrics(record),
        outcome=outcome,
    )
    result = bonsai_results._evidence(row, record, tmp_path)
    assert result["student_turns"] == 8 and result["student_valid_tests"] == [1]
    assert result["first"]["tested_source"]["turn"] == 6 and result["first"]["valid_test"]["turn"] == 7
    assert result["reached_by_student_turn"]["6"] == ["python_source"]
    assert "tested_source" in result["reached_by_student_turn"]["8"]
    assert "submission" in result["reached_by_student_turn"]["12"]
    selected = result["selected"]
    assert selected["test"] == 0 and selected["source_sha256"] == "given"
    assert selected["nonempty"] and not selected["weights_changed"] and not result["replayed"]
    original, edited = result["valid_tests"]
    assert original["student_turn"] is None and original["same_source_as_prefix"]
    assert not original["same_source_as_final"] and edited["same_source_as_final"]
    assert edited["weights_changed"] and edited["full"]
    assert edited["fit"]["recovered"] == [1, 2] and edited["fit"]["gains_kept"] == [2, 3]
    assert edited["verify"]["stable_broken"] == [1, 3]
    assert edited["verify"]["metric_delta_vs_updated"]["metric"]["delta"] == 0.25
    row["metrics"]["valid_tests"] = 9
    with pytest.raises(ValueError, match="metrics"):
        bonsai_results._evidence(row, record, tmp_path)


@pytest.fixture
def replayed(tmp_path):
    source = tmp_path / "program/method.py"
    source.parent.mkdir()
    source.write_text("raise AssertionError()")
    original = tmp_path / "patch.safetensors"
    replay = tmp_path / "replay/work/result.safetensors"
    replay.parent.mkdir(parents=True)
    weights = {"a": torch.zeros(1).half()}
    save_file(weights, original)
    save_file(weights, replay, metadata={"changed": "serialization"})
    selection = {
        "test": 0,
        "strategy": "method.py",
        "files": {"method.py": gen.sha(source)},
        "patch_sha256": gen.sha(original),
    }
    validation = {
        "names": ["a"],
        "sha256": gen.sha(original),
        "bytes": original.stat().st_size,
        "empty": False,
    }
    gen.write(tmp_path / "freeze.json", {**selection, "patch": str(original), "validation": validation})
    folder = tmp_path / "replay/execution"
    folder.mkdir()
    receipt = {"status": "ok", "returncode": 0, "network_allowed": False, "fork_allowed": False}
    for filename, key in (
        ("bootstrap.py", "bootstrap_sha256"),
        ("source.py", "source_sha256"),
        ("sandbox.sb", "sandbox_profile_sha256"),
    ):
        path = folder / filename
        path.write_text("fixture")
        receipt[key] = gen.sha(path)
    for stream in ("stdout", "stderr"):
        path = folder / f"{stream}.txt"
        path.touch()
        receipt[stream] = {"path": str(path), "sha256": gen.sha(path), "bytes": 0}
    gen.write(folder / "execution.json", receipt)
    gen.write(replay.parent / "_submission.json", {"patch": replay.name})
    gen.write(
        tmp_path / "replay.json",
        {"execution": receipt, "patch": str(replay), "patch_sha256": gen.sha(replay)},
    )
    return selection, replay


def test_replay_checks_tensors_and_code_without_executing_them(tmp_path, replayed):
    selection, replay = replayed
    assert selection["patch_sha256"] != gen.sha(replay)
    bonsai_results._check_replay(tmp_path, selection)
    save_file({"a": torch.ones(1).half()}, replay)
    path = tmp_path / "replay.json"
    gen.write(path, {**gen.read(path), "patch_sha256": gen.sha(replay)})
    with pytest.raises(ValueError, match="weights"):
        bonsai_results._check_replay(tmp_path, selection)
    (tmp_path / "program/method.py").write_text("pass")
    with pytest.raises(ValueError, match="program"):
        bonsai_results._check_replay(tmp_path, selection)


@pytest.mark.parametrize("filename", ["bootstrap.py", "source.py", "sandbox.sb", "stdout.txt", "stderr.txt"])
def test_replay_audits_preserved_worker_files(tmp_path, replayed, filename):
    selection, _ = replayed
    (tmp_path / "replay/execution" / filename).write_text("altered")
    with pytest.raises(ValueError, match="Investigation execution"):
        bonsai_results._check_replay(tmp_path, selection)


def test_replay_requires_matching_freeze_execution_and_submission(tmp_path, replayed):
    selection, patch = replayed
    freeze = tmp_path / "freeze.json"
    original = gen.read(freeze)
    for change in ({"test": 1}, {"test": False}, {"strategy": "wrong.py"}, {"files": {}}, {"validation": {}}):
        gen.write(freeze, {**original, **change})
        with pytest.raises(ValueError, match="Freeze receipt"):
            bonsai_results._check_replay(tmp_path, selection)
    gen.write(freeze, original)

    receipt = tmp_path / "replay/execution/execution.json"
    replay = tmp_path / "replay.json"
    original = gen.read(replay)
    altered = {**original["execution"], "network_allowed": True}
    gen.write(receipt, altered)
    with pytest.raises(ValueError, match="execution receipt"):
        bonsai_results._check_replay(tmp_path, selection)
    gen.write(replay, {**original, "execution": altered})
    with pytest.raises(ValueError, match="Replay execution"):
        bonsai_results._check_replay(tmp_path, selection)
    gen.write(receipt, original["execution"])
    gen.write(replay, original)

    other = patch.with_name("another.safetensors")
    other.write_bytes(patch.read_bytes())
    gen.write(patch.parent / "_submission.json", {"patch": other.name})
    with pytest.raises(ValueError, match="submitted patch"):
        bonsai_results._check_replay(tmp_path, selection)
