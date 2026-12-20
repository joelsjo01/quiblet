"""Use the exact measured snapshot and only the recorded public prefix."""

import json

import pytest

from quiblet import investigator as gen, public_scores, score_tools
from quiblet.research_investigator import validate_native_action
from quiblet.team_investigator import team_tools


@pytest.fixture
def screen(public):
    bundle, directory = public / "case", public / "public-scores"
    bundle.mkdir()
    for path in public.glob("*.json"):
        path.rename(bundle / path.name)
    rows = public_scores.score_rows(bundle)
    baseline = bundle / "development-benchmark.json"
    original = gen.read(baseline)
    original["grades"] = {
        split: {
            role: {
                r["id"]: {"id": r["id"], "task": r["behavior"], "correct": r[role + "_correct"]}
                for r in public_scores.score_rows(bundle, split)
            }
            for role in ("reference", "updated")
        }
        for split in ("fit", "verify")
    }
    gen.write(baseline, original)
    info = gen.read(bundle / "case.json")
    info["files"][baseline.name] = gen.sha(baseline)
    gen.write(bundle / "case.json", dict(info, case_id="public", screen_benchmark=True))
    score_tools.baseline_exports(bundle, directory)
    tests = []
    for index in (0, 1):
        examples = [
            {
                "id": r["id"],
                "answer": str(index),
                "grade": {"id": r["id"], "task": r["behavior"], "correct": index == 0},
            }
            for r in rows[:2]
        ]
        summary = public_scores.screen_summary([dict(r, candidate_correct=index == 0) for r in rows[:2]])
        development = dict(
            phase="complete",
            case_id="public",
            patch={"sha256": str(index)},
            private_sha256="secret",
            public_limit_per_split=2,
            scores={"fit": dict(format="screen", summary=summary)},
            inference={"fit": dict(examples=examples, questions=2), "check": "secret"},
        )
        tests.append(
            dict(
                valid=True,
                strategy="same.py",
                files={"same.py": f"v{index}"},
                public_limit_per_split=2,
                patch_sha256=str(index),
                development=development,
            )
        )
    return directory, tests


def test_same_number_different_namespaces_and_same_filename_different_versions(screen):
    directory, tests = screen
    gen.write(directory / "result-0.json", gen.read(directory / "verify.json"))

    def lookup(**kwargs):
        action = validate_native_action("scores", kwargs, tools=team_tools())
        return score_tools.lookup(directory, action, {0: {"split": "verify"}}, tests)

    assert lookup()["totals"]["questions"] == 4
    assert lookup(result=0)["split"] == "verify"
    first = lookup(test=0)
    assert "secret" not in json.dumps(first) and "result" not in first and "rows_file" not in first
    assert first["strategy_sha256"] == "v0" and first["patch_sha256"] == "0"
    assert first["coverage"] == "partial" and first["questions"] == 2 and first["split_questions"] == 4
    assert first["recovered"] == first["gains_kept"] == [1, 1] and first["stable_broken"] == [0, 0]
    assert lookup(test=1)["strategy_sha256"] == "v1"
    assert lookup(test=0, view="fixes")["examples"][0]["id"] == "regressed"
    assert lookup(test=1, view="newly_wrong")["examples"][0]["id"] == "gained"
    assert lookup(test=0, row=0, field="candidate_answer")["text"] == "0"
    assert lookup(test=1, id="gained", field="candidate_answer")["text"] == "1"
    for invalid in (
        dict(test=0, result=0),
        dict(test=2),
        dict(test=True),
        dict(test=-1),
        dict(test=0, split="check"),
        dict(test=0, id="both_right"),
    ):
        with pytest.raises(ValueError):
            lookup(**invalid)
    with pytest.raises(ValueError, match=r"scores\(test=N\)"):
        lookup(result=1)


def test_scores_reject_uncommitted_invalid_or_inconsistent_measurements(screen):
    directory, tests = screen
    first = tests[0]
    for ledger in (
        [],
        [dict(first, valid=False)],
        [dict(first, patch_sha256="changed")],
        [dict(first, public_limit_per_split=1)],
    ):
        with pytest.raises(ValueError):
            score_tools.lookup(directory, {"test": 0}, {}, ledger)
    examples = first["development"]["inference"]["fit"]["examples"]
    examples.reverse()
    with pytest.raises(ValueError, match="question IDs"):
        score_tools.lookup(directory, {"test": 0}, {}, tests)
    examples[0]["grade"]["correct"] = False
    with pytest.raises(ValueError, match="summary"):
        score_tools.lookup(directory, {"test": 0}, {}, tests)


def test_ordinary_blind_test_exposes_measured_grades_without_inventing_answers(public):
    bundle = public / "case"
    bundle.mkdir()
    (public / "fit.json").rename(bundle / "fit.json")
    gen.write(bundle / "case.json", {"case_id": "blind", "files": {"fit.json": gen.sha(bundle / "fit.json")}})
    scores = dict(grades={"proposed": {"regressed": False}}, totals={"n": 1, "correct": 0})
    development = dict(
        phase="complete",
        case_id="blind",
        patch={"sha256": "p"},
        scores={"fit": scores},
        public_limit_per_split=1,
    )
    test = dict(
        valid=True,
        strategy="s",
        files={"s": "v"},
        patch_sha256="p",
        development=development,
        public_limit_per_split=1,
    )
    page = score_tools.lookup(public / "public-scores", {"test": 0, "view": "failures"}, {}, [test])
    assert not page["baseline_available"] and not page["candidate_answers_available"]
    (row,) = page["examples"]
    assert row["candidate_correct"] is False
    assert "candidate_answer" not in row and "updated_correct" not in row
    scores["grades"]["proposed"] = {"gained": False}
    with pytest.raises(ValueError, match="measured questions"):
        score_tools.lookup(public / "public-scores", {"test": 0}, {}, [test])
