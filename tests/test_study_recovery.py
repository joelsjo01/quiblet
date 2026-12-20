"""The general and paired controllers share one crash recovery protocol."""

import os

import pytest

from quiblet.cases import read_json, write_json
from quiblet.learning import journal, study
from quiblet.supervision import fingerprint


@pytest.fixture
def registration():
    return dict(plan={"config": {"limit": 1}, "jobs": [{"id": "a"}]}, sources={}, base={})


def test_restart_after_config_does_not_replace_existing_input(tmp_path, registration):
    config = tmp_path / "config.json"
    config.write_text('{"limit":1}')
    for filename in ("registration.json.tmp", ".registration.json.abc.tmp", ".config.json.x.tmp"):
        (tmp_path / filename).write_text("{")
    with journal.locked_output(tmp_path):
        saved = journal.register(tmp_path, registration)
    assert read_json(tmp_path / "registration.json") == saved
    assert config.read_text() == '{"limit":1}'
    assert journal.register(tmp_path, registration) == saved


@pytest.mark.parametrize("damage", ["unrelated", "boolean", "symlink", "hardlink"])
def test_interrupted_registration_rejects_mismatched_or_linked_inputs(tmp_path, registration, damage):
    output = tmp_path / "study"
    output.mkdir()
    original = tmp_path / "original"
    write_json(original, registration["plan"]["config"])
    config = output / "config.json"
    if damage == "boolean":
        write_json(config, {"limit": True})
    elif damage == "symlink":
        config.symlink_to(original)
    elif damage == "hardlink":
        config.hardlink_to(original)
    else:
        (output / "data").touch()
    with pytest.raises(ValueError):
        journal.register(output, registration)
    assert not (output / "registration.json").exists()


def test_ordinary_study_accepts_its_own_interrupted_start(tmp_path, registration, monkeypatch):
    cfg = {"models": {"qwen": "fixture"}}
    plan = dict(registration["plan"], config=cfg, model=str(tmp_path / "base"), cases={"cases": []})
    destination = tmp_path / "study"
    write_json(destination / "config.json", cfg)
    monkeypatch.setattr(study.gen, "verify_model", lambda *_: None)

    class Controller:
        def __init__(self, spec, root, key, renewal):
            assert spec is plan and key is None
            self.root = root

        def run(self, *, extend):
            return journal.register(self.root, dict(registration, plan=plan), extend=extend)

    monkeypatch.setattr(study, "Study", Controller)
    assert study.run(plan, destination)["plan"] == plan


def test_output_lock_excludes_a_second_writer_then_releases_after_failure(tmp_path):
    with pytest.raises(InterruptedError), journal.locked_output(tmp_path):
        with pytest.raises(BlockingIOError), journal.locked_output(tmp_path):
            pytest.fail("overlapping ownership")
        raise InterruptedError
    with journal.locked_output(tmp_path):
        assert (tmp_path / "LOCK").is_file()


@pytest.mark.parametrize("kind", ["fifo", "hardlink", "symlink"])
def test_lock_cannot_alias_a_different_file_or_block_on_a_pipe(tmp_path, kind):
    path = tmp_path / "LOCK"
    other = tmp_path / "outside"
    other.write_text("unchanged")
    if kind == "fifo":
        os.mkfifo(path)
    elif kind == "hardlink":
        path.hardlink_to(other)
    else:
        path.symlink_to(other)
    with pytest.raises((ValueError, OSError)), journal.locked_output(tmp_path):
        pytest.fail("accepted invalid lock")
    assert other.read_text() == "unchanged"


@pytest.mark.parametrize("current", [None, "b"])
def test_resume_requires_ordered_progress_and_a_matching_summary(tmp_path, registration, current):
    registration["plan"]["jobs"].append({"id": "b"})
    saved = journal.register(tmp_path, registration)
    write_json(
        tmp_path / "progress.json",
        dict(
            identity=fingerprint(saved),
            completed=[],
            current=current,
            plan_sha256=fingerprint(saved["plan"] if current else dict(saved["plan"], jobs=[])),
        ),
    )
    with pytest.raises(ValueError, match="order"):
        journal.register(tmp_path, registration)


def test_durable_commit(tmp_path):
    out = tmp_path / "job"
    first = journal.completed(out, "input", lambda: {"result": 2})
    assert journal.completed(out, "input", lambda: pytest.fail("duplicate")) == first
    with pytest.raises(ValueError):
        journal.completed(out, "other", dict)
    write_json(out / "result.json", {"input": "input", "digest": "broken", "result": {}})
    with pytest.raises(ValueError):
        journal.completed(out, "input", dict)


def test_only_completed_studies_accept_new_jobs(tmp_path):
    spec = {"config": {"k": 3}, "jobs": [{"id": "a"}]}
    inputs = {"plan": spec, "base": {"adapter": None}, "sources": {"v": 1}}
    pinned = journal.register(tmp_path, inputs)
    more = {**inputs, "plan": {**spec, "jobs": [*spec["jobs"], {"id": "b"}]}}
    with pytest.raises(ValueError, match="Finish"):
        journal.register(tmp_path, more, extend=True)
    (tmp_path / "jobs").mkdir()
    directory = tmp_path / "jobs/a"
    identity = fingerprint(pinned)
    key = fingerprint([identity, spec["jobs"][0]])
    result = journal.completed(directory, key, lambda: {"value": 2})
    summary = {
        "identity": identity,
        "plan_sha256": fingerprint(spec),
        "results": {"base": {"policy": inputs["base"]}, "a": result},
        "chain": fingerprint([key, result]),
    }
    write_json(tmp_path / "study.json", {**summary, "chain": "wrong"})
    with pytest.raises(ValueError, match="summary"):
        journal.register(tmp_path, more, extend=True)
    assert not (tmp_path / "extensions.json").exists()
    write_json(tmp_path / "study.json", summary)
    with pytest.raises(ValueError, match="append-only"):
        journal.register(tmp_path, more)
    assert journal.register(tmp_path, more, extend=True) == pinned
    assert journal.register(tmp_path, more) == pinned
    with pytest.raises(ValueError):
        journal.register(tmp_path, inputs, extend=True)
    with pytest.raises(ValueError):
        journal.register(tmp_path, {**more, "sources": {"v": 2}}, extend=True)
    (directory / "result.json").unlink()
    with pytest.raises(ValueError, match="Missing committed"):
        journal.register(tmp_path, more)


def test_committed_attempt_cannot_lose_or_replace_its_evidence(tmp_path):
    folder = tmp_path / "job"
    grade = folder / "attempt/grade/assessment.json"

    def operation():
        write_json(grade, {"reward": 0.0})
        return {"value": 1}

    journal.completed(folder, "input", operation)
    write_json(grade, {"reward": 1.0})
    with pytest.raises(ValueError, match="altered"):
        journal.completed(folder, "input", operation)
    grade.unlink()
    with pytest.raises(ValueError, match="altered"):
        journal.completed(folder, "input", operation)


def test_checkpoint_requires_intact_optimizer(update):
    directory, _, result = update
    with pytest.raises(ValueError, match="own adapter"):
        journal.check_checkpoint({"mode": "sft", "policy": {"adapter": None}})
    journal.check_checkpoint(result)
    checkpoint = directory / "checkpoint.json"
    write_json(checkpoint, {k: v for k, v in result.items() if k != "history"})
    with pytest.raises(ValueError, match="optimizer"):
        journal.check_checkpoint(result)
    write_json(checkpoint, result)
    (directory / "optimizer.safetensors").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="optimizer"):
        journal.check_checkpoint(result)


def test_no_job_commit_with_changed_intent(tmp_path):
    def operation():
        write_json(tmp_path / "intent.json", dict(input="other", started=1))
        return {"value": 2}

    with pytest.raises(ValueError, match="intent"):
        journal.completed(tmp_path, "original", operation)
    with pytest.raises(ValueError, match="identity"):
        journal.completed(tmp_path, "original", lambda: pytest.fail("duplicate"))
    assert not (tmp_path / "result.json").exists()


def test_linked_jobs_cannot_write_into_other_studies(tmp_path):
    destination = tmp_path / "other"
    destination.mkdir()
    link = tmp_path / "job"
    link.symlink_to(destination)
    with pytest.raises(ValueError, match="linked"):
        journal.completed(link, "input", lambda: pytest.fail("must not dispatch"))
    assert not list(destination.iterdir())
