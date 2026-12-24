"""Exercise the overnight journal with a sealed CPU pilot and simulated model workers."""

import os
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import pytest

import test_sft_followup_parent
from quiblet import investigator as gen
from quiblet.learning import journal
from quiblet_fixtures.evaluation import _attempt
from tools.sft_followup import fit, study

paired_queue = test_sft_followup_parent.paired_queue
sealed = test_sft_followup_parent.sealed


@pytest.fixture
def followup(sealed, case, monkeypatch):
    root, _, _ = sealed
    output = root.with_name("followup")
    calls = []
    monkeypatch.setattr(study, "OUTPUT", output)
    monkeypatch.setattr(study.shutil, "disk_usage", lambda _: SimpleNamespace(free=64 * 2**30))

    def request(plan, arm, source):
        assert plan["settings"]["epochs"] == study.STEPS - 1
        assert Path(source["policy"]["adapter"]).parent == root / "jobs" / arm["context"] / "update"
        return arm

    def train(destination, folder, arm, source):
        assert destination == output and "OPENAI_API_KEY" not in os.environ
        calls.append(("train", arm["id"]))
        folder.mkdir()
        gen.write(folder / "job.json", arm)
        checkpoint = gen.read(Path(source["policy"]["adapter"]).with_name("checkpoint.json"))
        for key, path in (("policy", "adapter"), ("optimizer", "file")):
            file = folder / f"{path}.safetensors"
            file.write_bytes(arm["id"].encode())
            checkpoint[key].update({path: str(file), "sha256": gen.sha(file)})
        checkpoint.update(parent=source["policy"]["sha256"], job_sha256=gen.sha(folder / "job.json"))
        gen.write(folder / "checkpoint.json", checkpoint)
        return dict(checkpoint, fit={"mock": True})

    def verify(folder, arm, source, result):
        assert gen.read(folder / "job.json") == arm and result["parent"] == source["policy"]["sha256"]
        journal.check_checkpoint(result)

    def attempt(self, path, case_id, seed, *, policy, split):
        assert (case_id, seed, split) == (case["id"], 501, "development")
        assert "OPENAI_API_KEY" not in os.environ
        calls.append(("attempt", path.name))
        return {"grade": _attempt(self.root, self.registration, case, path.name, policy)}

    monkeypatch.setattr(fit, "request", request)
    monkeypatch.setattr(fit, "run", train)
    monkeypatch.setattr(fit, "verify", verify)
    monkeypatch.setattr(study.Followup, "attempt", attempt)

    def replay(control, out, module, path, checksum, dest):
        assert module == "tools.sft_followup.replay" and dest == out
        job = gen.read(path)
        assert job["report_sha256"] == gen.sha(output / "report.json")
        if not out.exists():
            assert len(job["policies"]) == 7
            rows = [
                dict(turn=i, condition=c, scores=dict.fromkeys(job["policies"]))
                for i in range(1, 13)
                for c in ("recorded", "empty")
            ]
            gen.write(out, dict(rows=rows, job_sha256=checksum))

    monkeypatch.setattr(study.study, "run_worker", replay)
    return root, output, calls


def test_locked_handoff_then_matched_comparison_and_resume(followup, monkeypatch):
    root, output, calls = followup
    with ExitStack() as pilot:
        pilot.enter_context(journal.locked_output(root))

        def unlock(_):
            assert not calls
            assert (
                gen.read(output / "registration.json")["epoch"]
                == gen.read(root / "registration.json")["epoch"]
            )
            pilot.close()
            calls.append(("handoff", "released"))

        monkeypatch.setattr(study, "time", SimpleNamespace(time=time.time, sleep=unlock))
        report = study.run()
    assert calls.pop(0) == ("handoff", "released")
    names = ["clean_standard", "correction_focused", "clean_focused", "correction_standard"]
    assert calls == [(phase, name) for phase in ("train", "attempt") for name in names]
    assert set(report["arms"]) == {"base", "clean", "correction", *names}
    assert set(report["comparison"]["policies"]) == set(report["arms"])
    assert report["arms"]["correction"]["independent_success"]
    assert report["parent_study_sha256"] == gen.sha(root / "study.json")
    assert gen.read(output / "progress.json")["completed"] == [*names, "compare"]
    assert gen.read(output / "report.json") == report
    calls.clear()
    assert study.run() == report and not calls
    assert os.environ["OPENAI_API_KEY"] == "never-expose"

    gen.write(output / "jobs/compare/clean_focused/grade/assessment.json", {})
    with pytest.raises(ValueError, match="altered job"):
        study.run()
    assert not calls
