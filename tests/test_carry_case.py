"""Fresh arithmetic families, numerical evidence and one-shot study boundaries."""
from collections import Counter
import hashlib
import operator

import pytest

from quiblet.cases import digest, read_json, write_json
from tools import carry_case as study, catalog_study as runner


def test_panels_are_balanced_disjoint_and_match_the_frozen_split():
    used = {(123, 456)}
    panels = study.panels(used)
    assert panels == study.panels(used)
    ids = set()
    for rows in panels.values():
        sizes, negative = Counter(), Counter()
        for row in rows:
            _, _, a, op, b, *_ = row["prompt"].split()
            a, b = int(a), int(b.rstrip("?"))
            family = tuple(sorted((a, b)))
            assert 100 <= family[0] < family[1] < 1000 and family not in used
            used.add(family)
            assert row["id"] not in ids
            ids.add(row["id"])
            key = "quiblet-dev-v1/arithmetic/" + row["family"]
            dev = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 3 == 0
            task = row["task"]
            sizes[task, dev] += 1
            assert row["expected"] == {"*": operator.mul, "+": operator.add, "-": operator.sub}[op](a, b)
            if task.startswith("sums"):
                assert op == "+" and (a + b >= 1000) == (task == "sums_a")
                assert all(int(x) + int(y) < 10 for x, y in zip(str(a)[1:], str(b)[1:], strict=True))
            elif task == "differences":
                assert op == "-"
                negative[dev] += a < b
            else:
                assert op == "*"
        assert sizes == {(k, dev): n for k, n in study.SIZES.items() for dev in (True, False)}
        assert negative == dict.fromkeys((True, False), study.SIZES["differences"] // 2)


def _pairs(*, invalid=False, losses=0):
    def answer(correct, valid=True):
        return {"finish": "stop", "grade": dict(valid=valid, correct=valid and correct, single_box=False)}

    for task, size in study.SIZES.items():
        for i in range(size):
            key = f"{task}-{i}"
            original = task != "products" or i < 80
            updated = (task != "sums_a" or i < 60) and (task != "differences" or i >= losses)
            yield (dict(id=key, family=key, task=task), answer(original),
                   answer(updated, not invalid or updated))


def test_gain_and_regression_require_numerical_evidence():
    assert study.qualify(_pairs())["status"] == "pass"
    outcome = study.qualify(_pairs(invalid=True))
    assert outcome["checks"]["sums_a/regression"] == "pass"
    assert outcome["checks"]["sums_a/numeric"] == outcome["status"] == "fail"
    assert study.qualify(_pairs(losses=55))["status"] == "inconclusive"
    with pytest.raises(ValueError, match="family counts"):
        study.qualify(list(_pairs())[:-1])


def _registration(case_id=study.LABELS["id"], fractions=study.FRACTIONS):
    return {"labels": {**study.LABELS, "id": case_id, "split": "train"},
            "contract": study.CONTRACT, "max_stable_damage": study.STABLE_LIMIT,
            "prompts": {"public": "pub", "independent": "ind"}, "reference_fractions": list(fractions),
            "demonstrations": {str(f): study.blend_demo.teaching_plan(case_id, f) for f in fractions},
            "sources": {}, "inputs": {}}


@pytest.mark.parametrize("stop", ["public", "independent"])
def test_failed_qualification_does_not_issue_a_case_or_further_measurements(stop, tmp_path, monkeypatch):
    measured = []
    monkeypatch.setattr(study, "_sources", lambda: {})
    monkeypatch.setattr(runner, "measure", lambda output, name: measured.append(name) or name)
    monkeypatch.setattr(study, "_pairs", lambda name, checksum: _pairs(invalid=name == stop))
    monkeypatch.setattr(runner, "registry", lambda *a, **k: pytest.fail("Unexpected registry"))
    path = tmp_path / "registration.json"
    write_json(path, _registration())
    outcome = study.execute(tmp_path, digest(path))
    assert measured == (["public"] if stop == "public" else ["public", "independent"])
    assert outcome[stop] == "fail"


def test_registration_prevents_changed_inputs_and_repeats(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "_sources", lambda: {})
    monkeypatch.setattr(runner, "measure", lambda output, name: name)
    monkeypatch.setattr(study, "_pairs", lambda *args: _pairs(losses=55))
    path = tmp_path / "registration.json"
    pack = tmp_path / "catalog-public/pack/inputs.jsonl"
    write_json(pack, {"expected": 4})
    write_json(path, {**_registration(), "inputs": study._inputs(tmp_path)})
    with pytest.raises(ValueError, match="changed"):
        study.execute(tmp_path, "wrong")
    write_json(pack, {"expected": 5})
    with pytest.raises(ValueError, match="changed"):
        study.execute(tmp_path, digest(path))
    write_json(pack, {"expected": 4})
    study.execute(tmp_path, digest(path))
    assert read_json(tmp_path / "result.json")["public"] == "inconclusive"
    assert not (tmp_path / "independent-qualification.json").exists()
    with pytest.raises(FileExistsError):
        study.execute(tmp_path, digest(path))


def test_changed_sources_block_result_publication(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "measure", lambda output, name: name)
    sources = iter([{}, {"runner.py": "changed"}])
    path = tmp_path / "registration.json"
    write_json(path, _registration())
    with pytest.raises(ValueError, match="changed"):
        runner.execute(tmp_path, digest(path), sources=lambda: next(sources), inputs=lambda root: {},
                       qualify=lambda *a: {"status": "fail"})
    assert (tmp_path / "started.json").exists()
    assert not (tmp_path / "result.json").exists()


@pytest.mark.parametrize("invalid", ["split", "damage", "roles", "fractions", "script", "prompts"])
def test_invalid_catalog_registration_stops_before_measurement(invalid, tmp_path):
    record = _registration()
    if invalid == "split":
        record["labels"]["split"] = "development"
    elif invalid == "damage":
        record["max_stable_damage"] = True
    elif invalid == "roles":
        record["contract"] = {"alpha": .05, "behaviors": {"x": study.GUARD}}
    elif invalid == "fractions":
        record["reference_fractions"].append(.25)
    elif invalid == "script":
        record["demonstrations"]["0.25"]["jobs"][0]["kind"] = "sft"
    else:
        del record["prompts"]["independent"]
    path = tmp_path / "registration.json"
    write_json(path, record)
    with pytest.raises(ValueError):
        runner.execute(tmp_path, digest(path), sources=lambda: {}, inputs=lambda root: {},
                       qualify=lambda *a: pytest.fail("Unexpected qualification"))
    assert not (tmp_path / "started.json").exists()


def test_demonstration_uses_frozen_public_choice_even_when_it_fails(tmp_path, monkeypatch):
    registration = _registration("fresh-case", (.4, .6))
    registration["max_stable_damage"] = .01
    registration["contract"] = {**study.CONTRACT, "alpha": .02}
    write_json(tmp_path / "registration.json", registration)
    monkeypatch.setattr(runner, "measure", lambda output, name: output / name / "screen")

    def qualify(session, prompt_hash):
        assert prompt_hash == registration["prompts"][session.parent.name]
        return {"status": "pass"}

    def prepare(directory, panel, **options):
        assert directory == tmp_path / "public/cases/update"
        assert options == {"screen": tmp_path / "independent/screen", "contract": registration["contract"],
                           "split": "train", "max_stable_damage": .01}
        return {"split": "train"}

    monkeypatch.setattr(runner.cases, "prepare_panel", prepare)
    monkeypatch.setattr(runner.cases, "get_case", lambda record, key: record["cases"][0])
    path = tmp_path / "controls/selection.json"
    write_json(path, {"choices": {"blend": 1}, "public": [{"reference_fraction": .4}, {"reference_fraction": .6}]})
    score = {"reference_fraction": .6, "status": "graded", "success": False, "objective": {}, "checks": {}}

    def compare(entry, directory, fractions):
        assert entry == registration["labels"]
        assert fractions == registration["reference_fractions"]
        return {"selection_sha256": digest(path), "results": {"blend": score}}

    monkeypatch.setattr(runner.comparison, "compare_controls", compare)
    monkeypatch.setattr(runner.plan, "resolve", read_json)
    demo = {"grade": {**score, "replayed": True}}
    monkeypatch.setattr(runner.study, "run", lambda plan, output: {"blend": demo})
    monkeypatch.setattr(runner.batches, "supervised", lambda *a: ([], ["rejected"]))
    result = runner.execute(tmp_path, digest(tmp_path / "registration.json"), sources=lambda: {},
                            inputs=lambda root: {}, qualify=qualify)
    assert result["demonstration"]["examples"] == 0
    job, = read_json(tmp_path / "teach.json")["jobs"]
    assert job["teacher"]["provider"] == "scripted" and job["kind"] == "teach" and job["case"] == "fresh-case"
    program = job["teacher"]["actions"][2]["content"]
    compile(program, "blend.py", "exec")
    assert "torch.lerp(updated, reference, 0.6)" in program


def test_regrade_uses_measured_tokens_and_finish_reason(tmp_path, monkeypatch):
    row = dict(id="item", tokens=[3, 5], split="development", task="products")
    manifest = {"profile": {"packs": {"arithmetic": {"path": str(tmp_path)}}}}
    monkeypatch.setattr(study.screen_selection, "_frozen_inputs", lambda session: (manifest, [row]))
    (tmp_path / "inputs.jsonl").write_text('{"id":"item","expected":42}\n')
    grade = dict(id="item", task="products", valid=True, correct=False, single_box=False)
    record = dict(answer=r"\boxed{42}", finish="length", grade=grade)
    for role in ("original", "updated"):
        write_json(study.io.answerfile(tmp_path, role, row), record)
    with pytest.raises(ValueError, match="token inputs"):
        list(study._pairs(tmp_path, "wrong"))
    expected = study.fingerprint({"item": row["tokens"]})
    assert list(study._pairs(tmp_path, expected)) == [(row, record, record)]
    record["grade"]["correct"] = True
    write_json(study.io.answerfile(tmp_path, "updated", row), record)
    with pytest.raises(ValueError, match="grade disagrees"):
        list(study._pairs(tmp_path, expected))
