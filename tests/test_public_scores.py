"""Public score browsing uses the frozen example IDs and the official answer contracts."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from quiblet.public_scores import score_rows, score_view, scores


def write_bundle(directory, questions, answers=None):
    files = {}
    for name, content in questions.items():
        files[f"{name}.json"] = content
    if answers is not None:
        files["development-benchmark.json"] = {"answers": answers}
    manifest = {}
    for filename, data in files.items():
        encoded = json.dumps(data).encode()
        (directory / filename).write_bytes(encoded)
        manifest[filename] = hashlib.sha256(encoded).hexdigest()
    (directory / "case.json").write_text(json.dumps({"files": manifest}))
    return directory


@pytest.fixture
def public(tmp_path):
    def question(key, behavior, check):
        return {"id": key, "family": key, "behavior": behavior, "prompt": f"Question {key}", "check": check}
    fit = [question("regressed", "math", {"kind": "number", "answer": "1/2"}),
           question("gained", "text", {"kind": "exact", "answers": ["yes", "Yes"]}),
           question("both_wrong", "text", {"kind": "json", "answer": {"a": 1}}),
           question("both_right", "text", {"kind": "exact", "answers": ["ok"]})]
    verify = [question("verify_only", "math", {"kind": "number", "answer": "2"})]
    answers = {"fit": {
        "reference": {"both_right": "ok", "regressed": "Reasoning\nFinal answer: 0.50",
                      "both_wrong": '{"a":true}', "gained": "no"},
        "updated": {"both_wrong": "invalid", "both_right": "ok", "gained": "Yes", "regressed": "1"}},
        "verify": {"reference": {"verify_only": "2"}, "updated": {"verify_only": "4/2"}}}
    return write_bundle(tmp_path, {"fit": fit, "verify": verify}, answers)


def test_lookup_and_paging_without_target_dependencies(public):
    # Even a fresh Python process with no model packages, tokenizer files or lab.py can browse scores.
    run = subprocess.run([sys.executable, "-S", "-c",
                          "from quiblet.public_scores import scores; import sys; "
                          "print(scores(sys.argv[1], view='losses')['matching']); "
                          "assert not ({'torch','transformers','inspect_ai','quiblet.causal_lab'} & sys.modules.keys())",
                          str(public)], cwd=Path(__file__).resolve().parents[1],
                         text=True, capture_output=True, check=True)
    assert run.stdout.strip() == "1"
    default = scores(public)
    assert default["baseline_available"] and default["failures_for"] == "updated"
    assert default["totals"] == dict(questions=4, reference_correct=2, updated_correct=2, gains=1, losses=1, failures=2)
    assert default["by_behavior"]["math"]["losses"] == 1
    assert scores(public, limit=1)["next_offset"] == 1
    assert set(scores(public, offset=1, limit=1)["by_behavior"]) == {"text"}
    first = scores(public, view="failures", limit=1)
    assert first["matching"] == 2 and first["examples"][0]["id"] == "regressed"
    second = scores(public, view="failures", limit=1, offset=first["next_offset"])
    assert second["examples"][0]["id"] == "both_wrong" and second["next_offset"] is None
    assert scores(public, view="losses", behavior="text")["matching"] == 0
    assert scores(public, view="gains")["examples"][0]["id"] == "gained"
    assert scores(public, view="gains", id="gained")["example"]["updated_correct"] is True
    with pytest.raises(ValueError, match="selected filters"):
        scores(public, view="losses", id="gained")
    item = scores(public, "verify", id="verify_only")["example"]
    assert item["prompt"] == "Question verify_only" and item["check"]["answer"] == "2"
    assert item["updated_answer"] == "4/2" and item["updated_correct"] is True


def test_candidate_only_compares_measured_ids_and_distinguishes_a_recovery(public):
    measured = {"both_wrong": '{"a": 1}', "gained": "no", "regressed": "0.5"}
    rows = score_rows(public, candidate_answers=measured)
    assert [r["id"] for r in rows] == list(measured)
    totals = score_view(rows, split="fit")["totals"]
    assert totals == dict(questions=3, reference_correct=1, updated_correct=1, candidate_correct=2,
                          gains=1, losses=1, failures=1, fixes=2, newly_wrong=1, recovered=1, gains_kept=0)
    for view, expected in {"losses": ["regressed"], "gains": ["gained"], "fixes": ["both_wrong", "regressed"],
                           "newly_wrong": ["gained"], "failures": ["gained"]}.items():
        report = score_view(rows, split="fit", view=view)
        assert [r["id"] for r in report["examples"]] == expected and report["failures_for"] == "candidate"


def test_blind_case_and_invalid_selections(public):
    manifest = json.loads((public / "case.json").read_bytes())
    del manifest["files"]["development-benchmark.json"]
    (public / "case.json").write_text(json.dumps(manifest))
    # An unlisted report cannot expose answers on a blind case.
    report = scores(public)
    assert not report["baseline_available"] and report["totals"] == {"questions": 4}
    assert "reference_answer" not in scores(public, id="gained")["example"]
    measured = {"gained": "no"}
    assert scores(public, candidate_answers=measured)["totals"] == {"questions": 1, "candidate_correct": 0, "failures": 1}
    assert scores(public, candidate_answers=measured, view="failures")["matching"] == 1
    for query in [dict(view="fixes", candidate_answers=measured), dict(view="gains"), dict(view="failures"),
                  dict(split="../check"), dict(split="qualification"), dict(id="verify_only"),
                  dict(id="gained", view="losses"), dict(candidate_answers={"verify_only": "a"}),
                  dict(candidate_answers={}), dict(behavior="missing"), dict(offset=-1), dict(limit=True),
                  dict(field="prompt"), dict(id="gained", field="candidate_answer"), dict(id="gained", row=1)]:
        with pytest.raises(ValueError):
            scores(public, **query)


def test_preserve_full_data_and_bound_tool_responses(tmp_path):
    long = "🙂" * 5000
    rows = [{"id": long + str(i), "behavior": long + str(i), "family": f"f{i}", "prompt": long,
             "tools": [{"description": long}], "check": {"kind": "exact", "answers": [long]}}
            for i in range(9)]
    answers = {r["id"]: long for r in rows}
    bundle = write_bundle(tmp_path, {"fit": rows}, {"fit": {"reference": answers, "updated": answers}})
    joined = score_rows(bundle, candidate_answers=answers)
    assert joined[0] == {**rows[0], **{role + "_answer": long for role in ("reference", "updated", "candidate")},
                         **{role + "_correct": True for role in ("reference", "updated", "candidate")}}
    for query in (dict(view="all", limit=8), dict(id=rows[1]["id"]), dict(limit=8)):
        output = score_view(joined, split="fit", **query)
        assert len(json.dumps(output)) < 16_000
    listing = score_view(joined, split="fit", view="all", limit=3, offset=2)["examples"]
    assert [r["row"] for r in listing] == [2, 3, 4] and listing[0]["id"] == listing[1]["id"]
    detail = score_view(joined, split="fit", row=listing[0]["row"])["example"]
    assert {"candidate_answer", "prompt", "check", "tools"} <= set(detail["truncated_fields"])
    assert len(score_view(joined, split="fit", limit=8)["by_behavior"]) == 8
    for field in ("id", "tools", "check", "candidate_answer"):
        pages, offset = [], 0
        while offset is not None:
            result = score_view(joined, split="fit", row=detail["row"], field=field, offset=offset)
            assert result["offset"] == offset and len(json.dumps(result)) < 16_000
            pages.append(result["text"])
            offset = result["next_offset"]
        value = "".join(pages)
        assert len(pages) > 1 and len(value) == result["characters"]
        expected = joined[detail["row"]][field]
        assert (value if isinstance(expected, str) else json.loads(value)) == expected


def test_incomplete_or_changed_saved_answers_are_not_scores(public):
    path = public / "development-benchmark.json"
    saved = json.loads(path.read_bytes())
    del saved["answers"]["fit"]["updated"]["regressed"]
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="manifest"):
        scores(public)
    manifest = json.loads((public / "case.json").read_bytes())
    manifest["files"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (public / "case.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="every public fit ID"):
        scores(public)


def test_catalog_uses_frozen_binary_and_continuous_grades(tmp_path):
    questions = [{"id": key, "behavior": key, "prompt": key, "check": {"kind": "screen"}}
                 for key in ("translation", "math")]
    answers = {role: {r["id"]: "same reply" for r in questions} for role in ("reference", "updated")}
    directory = write_bundle(tmp_path, {"fit": questions}, {"fit": answers})
    saved = directory / "development-benchmark.json"
    report = json.loads(saved.read_bytes())
    grades = {role: {"translation": {"id": "translation", "task": "translation", "score": 0.5, "metric": "chrF"},
                     "math": {"id": "math", "task": "math", "correct": False}} for role in answers}
    report["grades"] = {"fit": grades}
    saved.write_text(json.dumps(report))
    manifest = json.loads((directory / "case.json").read_bytes())
    manifest["screen_benchmark"] = True
    manifest["files"][saved.name] = hashlib.sha256(saved.read_bytes()).hexdigest()
    (directory / "case.json").write_text(json.dumps(manifest))
    candidate = {"translation": {**grades["updated"]["translation"], "score": 0.75},
                 "math": {**grades["updated"]["math"], "correct": True}}
    rows = score_rows(directory, candidate_answers=answers["updated"], candidate_grades=candidate)
    summary = score_view(rows, split="fit")["totals"]
    assert summary["questions"] == 2 and summary["binary_questions"] == 1 and summary["fixes"] == 1
    assert summary["continuous_metrics"]["chrF"]["candidate_mean"] == 0.75
    detail = score_view(rows, split="fit", id="translation")["example"]
    assert detail["metric"] == "chrF" and detail["candidate_score"] == 0.75 and "candidate_correct" not in detail
    assert [r["id"] for r in score_view(rows, split="fit", view="fixes")["examples"]] == ["math"]
    assert score_view(rows, split="fit", behavior="translation", view="failures")["matching"] == 0
    with pytest.raises(ValueError, match="matching frozen grader"):
        score_rows(directory, candidate_answers=answers["updated"])
