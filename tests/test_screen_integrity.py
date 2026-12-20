"""Verify public candidate scores and completion-adjusted instruction reporting on CPU."""

import pytest

from quiblet import checkpoint_screen as io, screen, screen_report, screen_selection
from quiblet.supervision import fingerprint


def _row(task="ifeval"):
    return dict(id="x", task=task, pack="p", family="f", tokens=[1], split="development")


def _answer(row, role, *, checks=(True, True), finish="stop"):
    grade = dict(id=row["id"], task=row["task"], correct=all(checks))
    if checks:
        grade.update(instruction_ids=["case", "length"], strict_instructions=list(checks))
    return dict(
        row,
        role=role,
        prompt_tokens=1,
        tokens=[2, 3] if finish == "length" else [2],
        finish=finish,
        answer="ok",
        grade=grade,
    )


def test_required_stop_affects_whole_answer_without_fabricating_rule_failures():
    row = _row()
    before = _answer(row, "original")
    after = _answer(row, "updated", finish="length")
    packs = {"p": dict(max_tokens=2, require_stop=True)}
    assert screen.check_completion(after, packs, fresh=True)
    assert not screen.check_completion(after, packs)
    result = screen_report.report([row], {"x": before}, {"x": after})
    assert result["tasks"]["ifeval"]["losses"] == 1
    assert result["tasks"]["ifeval"]["after_truncated"] == 1
    assert all(r["after_mean"] == 1 and not r["losses"] for r in result["instructions"].values())

    # A real improvement in one rule can be hidden by that same cap.
    before = _answer(row, "original", checks=(True, False))
    result = screen_report.report([row], {"x": before}, {"x": after})
    assert result["tasks"]["ifeval"]["gains"] == 0
    assert result["instructions"]["length"]["hidden_gains"] == 1


def test_completion_override_cannot_excuse_inconsistent_grades():
    row = _row()
    record = _answer(row, "updated", finish="length")
    record["grade"]["correct"] = False
    with pytest.raises(ValueError, match="strict instructions"):
        screen_report.grade_score(row, record, "updated")
    record["strict_pass_before_cap"] = True
    with pytest.raises(ValueError, match="override"):
        screen.check_completion(record, {"p": {"require_stop": False}})
    with pytest.raises(ValueError, match="override"):
        screen.check_completion(record, {"p": {"require_stop": True}}, fresh=True)
    with pytest.raises(ValueError, match="override"):
        screen_report.grade_score(row, dict(record, finish="stop"), "updated")
    record["grade"]["strict_instructions"][0] = False
    with pytest.raises(ValueError, match="strict instructions"):
        screen_report.grade_score(row, record, "updated")


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("bad", [dict(score=0.1, metric="rouge"), dict(valid=1)])
def test_candidate_grades_checked_before_cache_publication_and_reuse(tmp_path, monkeypatch, cached, bad):
    row = _row("binary")
    rows = [row]
    manifest = dict(profile={"packs": {"p": {"max_tokens": 2}}}, cohorts={"fit": fingerprint(rows)})
    patch = tmp_path / "patch"
    patch.write_bytes(b"fixture")
    checksum = io.digest(patch)
    root = tmp_path / "cache" / checksum
    path = root / "fit.json"
    record = _answer(row, "repaired", checks=())
    record["grade"].update(bad)

    def worker(session, out, group):
        assert not cached
        io.save(io.answerfile(out, "repaired", row), record)

    monkeypatch.setattr(screen_selection, "_run_worker", worker)
    if cached:
        root.mkdir(parents=True)
        records = {"x": record}
        identity = [root.parent.name, checksum, manifest["cohorts"]["fit"]]
        io.save(path, {"answers": records, "sha256": fingerprint([identity, records])})
    with pytest.raises(ValueError, match=r"binary grade|incomplete observation"):
        screen_selection._measure_groups(
            tmp_path, manifest, {"fit": rows, "verify": []}, patch, checksum, root, ["x"]
        )
    assert path.exists() is cached
