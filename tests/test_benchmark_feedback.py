"""Public benchmark feedback and replay without running a model."""

import json

import pytest

from quiblet import continuity, investigator as gen, public_scores, score_tools, team_prompts
from quiblet.cases import QUALIFIED_CAUSAL_CHECKPOINTS
from quiblet.learning import teacher_public
from quiblet.team_investigator import team_tools

PATCH = "fix.safetensors"


def _observe(directory, report):
    path = directory / "benchmarks/0/result.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    gen.write(path, report)
    return score_tools.benchmark_observation(report, 0, path)


def test_full_patch_call_needs_only_a_path_and_reports_each_denominator(public):
    request = {"action": "benchmark", "patch": PATCH}
    measured = {"regressed": "0.5", "gained": "no", "both_wrong": '{"a": 1}', "both_right": "no"}
    rows = public_scores.score_rows(public, candidate_answers=measured)
    report = dict(
        split="fit",
        request=request,
        questions=4,
        split_questions=4,
        generated_questions=8,
        patch_sha256="a" * 64,
        correct=2,
        examples=[dict(r, answer=r["candidate_answer"], correct=r["candidate_correct"]) for r in rows],
        comparison=dict(regressions=1, recovered=1, gains=1, gains_kept=0, newly_wrong=2),
    )
    assert score_tools.candidate_rows(public, report) == rows
    observation = _observe(public, report)
    assert observation["coverage"] == "full" and observation["split_questions"] == 4
    assert observation["generated_questions"] == 8
    assert observation["recovered"] == [1, 1]  # The second fix was wrong in both endpoints.
    assert observation["gains_kept"] == [0, 1] and observation["stable_broken"] == [1, 1]
    (public / "public-scores").mkdir()
    gen.write(public / "public-scores/result-0.json", rows)
    sample = continuity.measurement(public, [], request, observation)
    for key in ("coverage", "split_questions", "recovered", "gains_kept", "stable_broken"):
        assert sample[key] == observation[key]
    assert sample["new_damage"] == ["both_right"] and sample["lost_gain"] == ["gained"]

    message = {"name": "benchmark", "content": json.dumps(dict(observation, evidence_artifact={"id": "ref"}))}
    continuity.compact_result(message, repeated=False)
    visible = json.loads(message["content"])
    assert "comparison" not in visible and visible["recall"] == "ref"
    teacher = teacher_public._result(request, message)["result"]
    for key in ("coverage", "split_questions", "recovered", "gains_kept", "stable_broken"):
        assert teacher[key] == visible[key] == observation[key]
    versions = {PATCH: observation["patch_sha256"]}
    turn = dict(measurement=sample, actions=[request], observations=[observation], patch_versions=versions)
    history = continuity.history_view([{}], [turn], {"keep_reasoning": True, "track_patches": True}, 0, 60)
    adjacent = history[0]["update"]["public_experiment"]
    assert adjacent["new_damage"] == ["both_right"] and "stable_broken" not in adjacent
    briefing = dict(activity=[], command_index=[], tested_candidates=[], memory=None)
    continuity.compact_briefing(briefing, [turn], versions, track_patches=True)
    (restored,) = briefing["public_experiments"]
    assert restored == dict(sample, file_now="matches") and restored["coverage"] == "full"
    with pytest.raises(ValueError, match="coverage"):
        score_tools.candidate_rows(public, dict(report, split_questions=8))
    with pytest.raises(ValueError, match="Incomplete"):
        score_tools.candidate_rows(public, dict(report, questions=3, examples=report["examples"][:3]))


def test_partial_catalog_result_keeps_numeric_metric_and_absent_controls(tmp_path):
    rows = [
        dict(id="a", behavior="math", reference_correct=True, updated_correct=False, candidate_correct=False),
        dict(
            id="b",
            behavior="text",
            metric="rouge",
            reference_score=0.6,
            updated_score=0.5,
            candidate_score=0.25,
        ),
    ]
    report = dict(
        format="screen",
        summary=public_scores.screen_summary(rows),
        request=dict(patch=PATCH, ids=["a", "b"]),
        split="verify",
        patch_sha256="b" * 64,
        questions=2,
        split_questions=100,
    )
    observation = _observe(tmp_path, report)
    assert observation["coverage"] == "partial" and observation["split_questions"] == 100
    assert observation["recovered"] == [0, 1]
    assert observation["gains_kept"] == observation["stable_broken"] == [0, 0]
    assert observation["metric_delta_vs_updated"] == {"rouge": {"questions": 1, "delta": -0.25}}
    (tmp_path / "public-scores").mkdir()
    gen.write(tmp_path / "public-scores/result-0.json", rows)
    sample = continuity.measurement(tmp_path, [], report["request"], observation)
    assert sample["sample"] == "selected IDs" and sample["coverage"] == "partial"
    assert sample["metric_delta_vs_updated"] == observation["metric_delta_vs_updated"]
    numeric = _observe(tmp_path, dict(report, questions=1, summary=public_scores.screen_summary(rows[1:])))
    assert (
        "recovered" not in numeric and numeric["metric_delta_vs_updated"] == sample["metric_delta_vs_updated"]
    )
    del report["split_questions"]
    legacy = _observe(tmp_path, report)
    assert (
        "coverage" not in legacy
        and "recovered" not in legacy
        and legacy["totals"] == report["summary"]["totals"]
    )


def test_bare_tool_is_the_only_recommended_patch_call_and_blind_has_no_comparison(tmp_path):
    tool = next(t["function"] for t in team_tools() if t["function"]["name"] == "benchmark")
    assert tool["parameters"]["required"] == ["patch"]
    assert {"limit", "ids", "behavior", "seed", "size", "split"} <= tool["parameters"]["properties"].keys()
    info = {"interface": QUALIFIED_CAUSAL_CHECKPOINTS}
    gen.write(tmp_path / "case.json", info)
    blind = team_prompts.task_message(tmp_path, tmp_path)["content"]
    assert "blind start" in blind and "gains kept" not in blind
    result = _observe(tmp_path, dict(split="fit", questions=4, split_questions=4, correct=3))
    assert result["coverage"] == "full" and result["correct"] == 3 and "recovered" not in result
    gen.write(tmp_path / "case.json", dict(info, fit_summary={}))
    opening = team_prompts.task_message(tmp_path, tmp_path)["content"]
    assert "gains kept" in opening and "[0, 0]" in opening
    for text in (blind, opening, team_prompts.read_guide("measurement")["text"]):
        assert 'benchmark(patch="fix.safetensors")' in text and "limit=8" not in text
