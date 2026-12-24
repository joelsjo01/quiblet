"""End-to-end matched evaluation, including a failed test, revision and an independent grade."""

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
from quiblet.team_audit import verify_session
from quiblet_fixtures.student import call, generate
from tools.policy_screen import runner


def test_order():
    jobs = runner.jobs()
    assert len(jobs) == 9
    for name, seed in runner.CASES:
        case = [j for j in jobs if j["case"] == name]
        assert {j["arm"] for j in case} == {"base", "correction", "correction_standard"}
        assert {j["seed"] for j in case} == {seed}
    for i in range(3):
        assert len({j["arm"] for j in jobs[i::3]}) == 3


@pytest.mark.skipif(platform.system() != "Darwin", reason="Uses the real sandboxed executor")
def test_policy_screen(tmp_path, monkeypatch):
    from transformers import AutoTokenizer

    case = training_plan(tmp_path)["cases"][0]
    directory = Path(case["directory"])
    qualification = causal_case.require_qualification(directory / "private.json")
    model = tmp_path / "actor"
    manifest = model / "quiblet-manifest.json"
    write_json(manifest, {})
    tok = AutoTokenizer.from_pretrained(directory / "bundle/reference", local_files_only=True)
    tok.chat_template = "{{ tools | tojson }} {{ messages | tojson }}"
    tok.save_pretrained(model)
    base = dict(base=digest(manifest), sha256=digest(manifest), rank=8, adapter=None)
    actors = {"base": base}
    for arm in ("correction", "correction_standard"):
        adapter = tmp_path / arm
        adapter.write_text(arm)
        actors[arm] = dict(base, adapter=str(adapter), sha256=digest(adapter))

    fixture = dict(
        settings=dict(rank=8),
        config=dict(read_json(overnight.COLD_CONFIG), learning_offline=True, repair_assignment=True),
        model=str(model),
        provenance={},
        cases={k: dict(case, id=k) for k, _ in runner.CASES},
        controls={k: dict(qualification_sha256=qualification) for k, _ in runner.CASES},
    )
    root = tmp_path / "screen"
    root.mkdir()
    pause = root / "PAUSE"
    calls = []
    broken = "def investigate(case_dir, output_dir):\n    raise ValueError('bad strategy')\n"
    responses = iter(
        [
            call("write", path="notes.py", content="print(1)"),
            call("run", path="notes.py"),
            call("write", path="method.py", content=broken),
            call("test", strategy="method.py"),
            call("write", path="method.py", content=REPAIR),
            call("test", strategy="method.py"),
            call("finish", test=1),
            *[call("stop", reason="Done")] * 8,
        ]
    )

    def scripted(protocol, model, kind, seed, output, interpreter, **options):
        learning = options["learning"]
        assert not learning["capture"] and "OPENAI_API_KEY" not in os.environ
        calls.append(learning["policy"]["sha256"])
        if len(calls) == 4:
            pause.touch()
        g = generate(protocol, model, kind, seed, output, interpreter, responses=responses, **options)
        request = output / "request.json"
        gen.write(request, dict(gen.read(request), learning=learning))
        g.update(request_sha256=digest(request), learning=learning, sampling_seed=options["sampling_seed"])
        gen.write(output / "generation.json", g)
        return g

    monkeypatch.setattr(runner, "OUTPUT", root)
    monkeypatch.setattr(runner.inputs, "inputs", lambda: fixture)
    monkeypatch.setattr(runner, "policies", lambda _: (actors, 42))
    monkeypatch.setattr(runner.shutil, "disk_usage", lambda _: SimpleNamespace(free=64 * 2**30))
    monkeypatch.setattr(gen, "generate", scripted)
    monkeypatch.setenv("OPENAI_API_KEY", "never-expose")
    with journal.locked_output(root), pytest.raises(BlockingIOError):
        runner.run()
    with pytest.raises(InterruptedError, match="PAUSE"):
        runner.run()
    assert len(calls) == 4
    pause.unlink()
    summary = runner.run()
    assert summary == read_json(root / "report.json")
    assert status(root)["completed"] == status(root)["totals"]["assessed"] == 9
    assert calls[6:] == [actors[j["arm"]]["sha256"] for j in runner.jobs()]
    assert runner.run() == summary and len(calls) == 15
    assert os.environ["OPENAI_API_KEY"] == "never-expose"
    plan = read_json(root / "registration.json")["plan"]
    assert plan["config"]["learning_max_turns"] == 512
    assert plan["config"]["supervision"]["wall_seconds"] == 10800
    assert not plan["config"].get("feedback_screen")
    for job in plan["jobs"]:
        grade = read_json(root / "jobs" / job["id"] / "attempt/grade/assessment.json")
        assert not grade["assisted"] and not grade["eligible_for_rl"]
        assert grade["success"] == (job["id"] == "trial-01")
    success = summary["arms"]["train-extract"]["correction_standard"]
    assert success["success"] and success["replayed"] and success["submitted"]
    assert success["candidate_versions"] == 2 and success["first_candidate_turn"] == 3
    assert summary["successful_cases"]["correction_standard"] == ["train-extract"]
    assert not summary["candidates_for_replication"]
    assert success["voluntary_test_calls"] == 2 and success["voluntary_valid"] == 1
    assert success["automatic_tests"] == 0
    attempt = root / "jobs/trial-01/attempt"
    saved = attempt / "states/004/session"
    snapshot = verify_session(saved)
    assert snapshot["phase"] == "paused" and snapshot["branch_origin"]["turns"] == 4
    assert not snapshot["tests"][0]["valid"]
    assert "bad strategy" in (saved / "workspace/method.py").read_text()
    assert "bad strategy" not in (attempt / "session/workspace/method.py").read_text()
    assert verify_session(attempt / "states/006/session")["tests"][1]["valid"]
    (saved / "workspace/method.py").write_text("changed")
    with pytest.raises(ValueError, match="Changed training state"):
        runner.run()
    assert len(calls) == 15
