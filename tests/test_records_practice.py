import json

import pytest

from quiblet.cases import digest, publish_json
from tools import grade_records, records_practice as study


@pytest.fixture
def panel():
    plan = dict(contract=study.record_case.contract(study.questions),
                max_stable_damage=study.record_case.STABLE_LIMIT)
    numeric = dict(action="READ", path="test.py", offset=1, limit=40)
    quoted = dict(numeric, offset="1", limit="40")
    pairs, repaired = [], {}
    for task, expected, before, after in [
            ("repair", numeric, quoted, numeric), ("copy", quoted, quoted, numeric),
            ("year", 1999, 1999, 1999)]:
        row = dict(id=task, task=task, family=task, expected=expected)

        def result(value):
            answer = json.dumps(value)
            grade = dict(id=task, task=task, **grade_records.grade(expected, answer))
            return dict(answer=answer, grade=grade, tokens=[1], finish="stop", generated_questions=1)

        pairs.append((row, result(before), result(after)))
        repaired[task] = result(expected)
    return pairs, repaired, plan


def test_diagnostic_preserves_scores_without_reward_or_cache_dependent_hash(panel):
    pairs, answers, plan = panel
    score = study._diagnose(pairs, answers, plan, None)
    assert set(score) == {"behaviors", "checks", "objective", "generated_questions", "answers_sha256"}
    assert score["objective"]["utility"] == 1
    assert score["generated_questions"] == 3
    cached = {key: dict(answer, generated_questions=0) for key, answer in answers.items()}
    assert study._diagnose(pairs, cached, plan, None) == dict(score, generated_questions=0)


@pytest.mark.parametrize("role,index", [("reference", 1), ("updated", 2)])
def test_endpoint_must_reproduce_tokens_even_when_grades_match(panel, role, index):
    pairs, _, plan = panel
    answers = {pair[0]["id"]: dict(pair[index]) for pair in pairs}
    assert study._diagnose(pairs, answers, plan, role)["objective"]["utility"] == 0
    answers["year"]["tokens"] = [2]
    with pytest.raises(ValueError, match="calibration"):
        study._diagnose(pairs, answers, plan, role)


@pytest.mark.parametrize("change", ["truncated", "unsupported", "wrong", "missing", "extra"])
def test_diagnostic_rejects_bad_evidence(panel, change):
    pairs, answers, plan = panel
    if change == "missing":
        del answers["year"]
    elif change == "extra":
        answers["extra"] = answers["year"]
    elif change == "wrong":
        answers["year"]["answer"] = "1999."
    else:
        answers["year"]["finish"] = "length" if change == "truncated" else "error"
    with pytest.raises(ValueError, match="coverage|grade|completion"):
        study._diagnose(pairs, answers, plan, None)


@pytest.mark.parametrize("change", ["cache_hit", "patch_drift"])
def test_measure_requires_fresh_answers_for_fixed_weights(panel, tmp_path, monkeypatch, change):
    pairs, answers, plan = panel
    plan["prompts"] = {"public": "inputs"}
    patch = tmp_path / "midpoint.safetensors"
    patch.write_bytes(b"frozen")
    monkeypatch.setattr(study.record_case, "_records", lambda *args: pairs)

    def measure(session, weights, ids, cache):
        if change == "cache_hit":
            answers["year"]["generated_questions"] = 0
        else:
            weights.write_bytes(b"changed")
        return answers

    monkeypatch.setattr(study.screen_selection, "measure_selection", measure)
    with pytest.raises(ValueError, match="Incomplete fresh measurement or changed weights"):
        study._measure(tmp_path, plan, "public", tmp_path, {"midpoint": digest(patch)})
    assert not (tmp_path / "public-midpoint.json").exists()


def test_registration_pins_separate_catalog_and_rejects_drift_before_start(tmp_path, monkeypatch):
    source, output = tmp_path / "source", tmp_path / "practice"
    rel = "catalog-independent/pack/inputs.jsonl"
    original = source / rel
    original.parent.mkdir(parents=True)
    original.write_text("original")
    publish_json(source / "registration.json", {"inputs": {rel: digest(original)}})
    monkeypatch.setattr(study, "_verify_prior", lambda path: {"source": str(path)})
    with pytest.raises(ValueError, match="fresh directory"):
        study.register(source, source / "practice")
    expected = study.register(source, output)
    with pytest.raises(ValueError, match="Wrong practice registration"):
        study.execute(output, "wrong")
    (output / rel).write_text("different")
    assert original.read_text() == "original"
    with pytest.raises(ValueError, match="catalog differs"):
        study.execute(output, expected)
    assert not (output / "started.json").exists()
