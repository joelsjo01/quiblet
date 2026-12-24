"""Exercise the local six-trial journal and independent grader with scripted CPU responses."""

import os
import platform
from pathlib import Path
from types import SimpleNamespace

import pytest

from learning_fixture import REPAIR, training_plan
from quiblet import causal_case, investigator as gen, overnight
from quiblet.cases import digest, read_json, write_json
from quiblet.learning import journal
from quiblet.learning.status import status
from quiblet_fixtures.student import call, generate
from tools.feedback_screen import runner


@pytest.mark.skipif(platform.system() != "Darwin", reason="Strategy worker requires macOS Seatbelt")
def test_fresh_matched_starts_and_safe_resume(tmp_path, monkeypatch):
    from transformers import AutoTokenizer

    case = training_plan(tmp_path)["cases"][0]
    directory = Path(case["directory"])
    qualification = causal_case.require_qualification(directory / "private.json")
    model = tmp_path / "actor"
    write_json(model / "quiblet-manifest.json", {})
    tokenizer = AutoTokenizer.from_pretrained(directory / "bundle/reference", local_files_only=True)
    tokenizer.chat_template = "{{ tools | tojson }} {{ messages | tojson }}"
    tokenizer.save_pretrained(model)
    adapter = tmp_path / "adapter"
    adapter.write_bytes(b"fixture")
    policy = dict(
        base=digest(model / "quiblet-manifest.json"), adapter=str(adapter), rank=8, sha256=digest(adapter)
    )
    fixture = dict(
        settings=dict(rank=8),
        config=dict(read_json(overnight.COLD_CONFIG), learning_offline=True, repair_assignment=True),
        model=str(model),
        policy=policy,
        provenance={},
        cases={k: dict(case, id=k) for k, _ in runner.PAIRS},
        controls={k: dict(qualification_sha256=qualification) for k, _ in runner.PAIRS},
    )
    root = tmp_path / "screen"
    root.mkdir()
    pause = root / "PAUSE"
    calls = []
    responses = iter(
        [
            call("write", path="notes.py", content="print(1)"),
            call("stop", reason="Done"),
            call("write", path="method.py", content=REPAIR),
            call("finish", test=0),
            *[call("stop", reason="Done")] * 4,
        ]
    )

    def generate_student(protocol, model, kind, seed, output, interpreter, **options):
        learning = options["learning"]
        assert learning == dict(policy=policy, capture=False)
        assert "OPENAI_API_KEY" not in os.environ
        if not calls:
            pause.touch()
        calls.append(options["sampling_seed"])
        generation = generate(
            protocol, model, kind, seed, output, interpreter, responses=responses, **options
        )
        request = output / "request.json"
        gen.write(request, dict(gen.read(request), learning=learning))
        generation.update(request_sha256=digest(request), learning=learning, sampling_seed=calls[-1])
        gen.write(output / "generation.json", generation)
        return generation

    monkeypatch.setattr(runner, "OUTPUT", root)
    monkeypatch.setattr(runner.inputs, "inputs", lambda: fixture)
    monkeypatch.setattr(runner.shutil, "disk_usage", lambda _: SimpleNamespace(free=64 * 2**30))
    monkeypatch.setattr(gen, "generate", generate_student)
    monkeypatch.setenv("OPENAI_API_KEY", "never-expose")
    with journal.locked_output(root), pytest.raises(BlockingIOError):
        runner.run()
    with pytest.raises(InterruptedError, match="PAUSE"):
        runner.run()
    assert len(calls) == 1
    pause.unlink()
    summary = runner.run()
    assert len(calls) == 8
    assert summary == read_json(root / "report.json")
    assert summary["arms"].keys() == fixture["cases"].keys()
    assert all(arms.keys() == {"current", "automatic"} for arms in summary["arms"].values())
    success = summary["arms"]["train-extract"]["automatic"]
    assert success["success"] and success["selected_automatic"] and success["replayed"]
    assert status(root)["completed"] == status(root)["totals"]["assessed"] == 6
    plan = read_json(root / "registration.json")["plan"]
    assert plan["config"]["supervision"]["wall_seconds"] == plan["wall_seconds"] == 10800
    assert plan["config"]["learning_max_turns"] == plan["max_turns"] == 512
    assisted = []
    for job in plan["jobs"]:
        grade = read_json(root / "jobs" / job["id"] / "attempt/grade/assessment.json")
        assisted.append(grade["assisted"])
        assert not grade["eligible_for_rl"] and grade["success"] == (job["id"] == "trial-02")
    assert assisted == [False, True, True, False, False, True]
    assert runner.run() == summary and len(calls) == 8
    assert os.environ["OPENAI_API_KEY"] == "never-expose"
    (root / "jobs/trial-01/attempt/session/turn-000/prompt-tokens.json").write_text("[]")
    with pytest.raises(ValueError, match="opening prompt"):
        runner.run()
    assert len(calls) == 8


def test_milestones_separate_voluntary_calls_from_automatic_feedback():
    from tools.feedback_screen.report import summarize

    rows = [
        dict(turn=i, context={"presented_at": 100 + i * 600}, actions=[], observations=[]) for i in range(14)
    ]
    rows[0].update(
        python_sources={"method.py": "original"},
        strategy_scan={"strategies": ["method.py"], "skipped": 0},
        automatic_test={"observation": {"test": 0, "valid": False}},
    )
    rows[1].update(actions=[], observations=[dict(type="action_error")])
    rows[4].update(
        python_sources={"method.py": "original"}, strategy_scan={"strategies": ["method.py"], "skipped": 1}
    )
    rows[11].update(actions=[dict(action="test")], observations=[dict(test=1, valid=True)])
    rows[12]["automatic_test"] = {"observation": {"test": 2, "valid": True}}
    rows[13].update(actions=[dict(action="finish")], observations=[dict(status="finished")])
    session = dict(
        learning={"deadline": 10900, "wall_seconds": 10800},
        turns=rows,
        tests=[dict(valid=i > 0, wall_seconds=i + 1) for i in range(3)],
        active_wall_seconds=8000,
        generations=[],
    )
    result = summarize(session, dict(submitted=True, test=1))
    assert result["by_two_hours"] == result["by_turn_12"]
    assert result["by_two_hours"]["turns"] == 12
    assert result["by_two_hours"]["first_valid_test_turn"] == 12
    assert result["by_two_hours"]["automatic_valid"] == 0
    assert not result["by_two_hours"]["submitted"]
    assert result["automatic_valid"] == result["voluntary_valid"] == 1
    assert result["automatic_seconds"] == 4 and result["voluntary_seconds"] == 2
    assert result["malformed_turns"] == 1
    assert result["candidate_versions"] == result["incomplete_scans"] == 1
    assert result["submitted"] and not result["selected_automatic"]
