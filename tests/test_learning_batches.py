"""Admission and loss boundaries on synthetic audited decisions, without model inference."""

import pytest

from quiblet import investigator as gen
from quiblet.learning import assessment, batches
from quiblet.supervision import fingerprint
from quiblet_fixtures.outcomes import grades, rules


@pytest.mark.parametrize("command", ["python", "run", "terminal"])
def test_failed_commands_never_supply_sft_or_refit_labels(command):
    row = {
        "actions": [{"action": "write"}, {"action": command}],
        "observations": [{"status": "saved"}, {"status": "ok"}],
    }
    assert batches._usable(row)
    for bad in (
        {},
        {"status": "executor_error"},
        {"status": "execution_error"},
        {"status": "monitor_failed"},
        {"type": "action_error"},
        {"status": "timeout"},
    ):
        row["observations"][-1] = bad
        assert not batches._usable(row)
    assert not batches._usable({"actions": [], "observations": [{"type": "action_error"}]})
    assert not batches._usable({"actions": [{"action": "test"}], "observations": [{"valid": False}]})


def test_worker_failure_overrules_success_receipt(tmp_path, monkeypatch):
    session = tmp_path / "session"
    session.mkdir()
    gen.write(session / "session.json", {})
    grade = {"session_sha256": gen.sha(session / "session.json"), "split": "train", "success": True}
    path = tmp_path / "grade/assessment.json"
    path.parent.mkdir()
    gen.write(path, grade)
    broken = {"commands": [{"status": "executor_error"}], "generations": [], "tests": []}
    monkeypatch.setattr(batches, "verify_session", lambda _: broken)
    with pytest.raises(RuntimeError, match="Command worker"):
        batches.admitted({"directory": session, "grade": grade, "grade_sha256": gen.sha(path)})


@pytest.fixture
def refit(monkeypatch, tmp_path):
    special = {"<tool_call>": 248058, "<|im_end|>": 248046, "<|endoftext|>": 248044}

    class Tokenizer:
        def convert_tokens_to_ids(self, markers):
            return [special[m] for m in markers]

    grade = {
        "success": True,
        "eligible_for_rl": True,
        "assisted": False,
        "status": "graded",
        "case_sha256": "case",
        "replayed": True,
    }
    record = {
        "turns": [
            {"actions": [{"action": "terminal"}], "observations": [{"status": "execution_error"}]},
            {"actions": [{"action": "finish"}], "observations": [{"status": "finished"}]},
        ]
    }
    pairs = [{"directories": [str(tmp_path / "session")], "assessments": ["receipt"]}]
    monkeypatch.setattr(batches, "tokenizer_for", lambda _: Tokenizer())
    monkeypatch.setattr(gen, "read", lambda _: grade)
    monkeypatch.setattr(batches, "admitted", lambda _: (record, grade))

    def apply(tokens):
        decisions = [{"turn": i, "tokens": tokens, "prompt": str(i)} for i in range(2)]
        monkeypatch.setattr(batches, "_decisions", lambda *_: decisions)
        return batches.refit(pairs, {}, {}, tmp_path)

    return apply


@pytest.mark.parametrize(("prefix", "eos"), [([], 248044), ([51, 52], 248046), ([51, 248069, 53], 248044)])
def test_refit_keeps_implicit_and_explicit_tool_transitions(refit, prefix, eos):
    labels = [248058, 17, 18, eos]
    (item,) = refit(prefix + labels)
    assert item["turn"] == 1
    assert item["tokens"][item["offset"] :] == labels
    assert item["weight"] * len(labels) == pytest.approx(1.0)


@pytest.mark.parametrize("tokens", [[1, 248046], [248058, 2], [248058, 248046, 248044]])
def test_refit_rejects_inconsistent_token_boundaries(refit, tokens):
    with pytest.raises(ValueError, match="boundary"):
        refit(tokens)


@pytest.mark.parametrize(
    "damage", ["measurement", "evidence", "panel", "patch", "reward", "selection", "actor"]
)
def test_training_recomputes_the_independent_outcome(tmp_path, damage):
    p = tmp_path / "panel.json"
    gen.write(p, dict(contract=rules(), max_stable_damage=0.0))
    case = dict(split="train", panel=str(p), panel_sha256=gen.sha(p))
    evidence = tmp_path / "evidence.json"
    gen.write(evidence, dict(rows=grades()))
    patch = tmp_path / "patch.safetensors"
    patch.write_bytes(b"selected")
    measurement = tmp_path / "measurement.json"
    gen.write(measurement, dict(case=case, patch=str(patch), patch_sha256=gen.sha(patch)))
    selected = dict(test=1, patch_sha256=gen.sha(patch))
    record = dict(
        selection=selected, learning=dict(actor="teacher"), generations=[{"teacher": {}}], interruptions=[]
    )
    score = assessment.score_outcomes(grades(), rules(), max_stable_damage=0.0)
    grade = dict(
        score,
        **assessment._attribution(record),
        **selected,
        submitted=True,
        replayed=True,
        case_sha256=fingerprint(case),
        panel_sha256=gen.sha(p),
        measurement_sha256=gen.sha(measurement),
        evidence_sha256=gen.sha(evidence),
    )
    batches._verify_assessment(tmp_path, record, grade)
    if damage == "reward":
        grade["reward"] = 0.0
    elif damage == "actor":
        grade["actor"] = "student"
    elif damage == "selection":
        selected["test"] = 2
    else:
        {"measurement": measurement, "evidence": evidence, "panel": p, "patch": patch}[damage].write_bytes(
            b"{}"
        )
    with pytest.raises(ValueError):
        batches._verify_assessment(tmp_path, record, grade)


def test_unreplayed_attempt_can_only_contribute_a_failure(tmp_path):
    record = dict(selection=None, generations=[], interruptions=[])
    grade = dict(
        assessment._attribution(record),
        status="failed",
        submitted=False,
        replayed=False,
        reward=0.0,
        success=False,
    )
    batches._verify_assessment(tmp_path, record, grade)
    for changed in (dict(reward=0.1), dict(success=True), dict(status="graded"), dict(submitted=True)):
        with pytest.raises(ValueError):
            batches._verify_assessment(tmp_path, record, {**grade, **changed})
