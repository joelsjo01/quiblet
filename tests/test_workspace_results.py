"""A workspace comparison must keep failed starts and separate public from independent outcomes."""

import pytest

from quiblet import investigator as gen
from tools.edit_study.workspace_results import ARMS, summarize


def _queue(tmp_path):
    jobs, results = [], {}
    controls = {"toy": {"arms": {"blend": {"success": True}}}}
    for seed, order in enumerate((ARMS, ARMS[::-1])):
        for arm in order:
            name = f"{arm}-{seed}"
            jobs.append(dict(id=name, arm=arm, case="toy", seed=seed))
            directory = tmp_path / name
            directory.mkdir()
            path = directory / "session.json"
            gen.write(path, dict(commands=[], tests=[], turns=[], generations=[]))
            grade = dict(
                actor="student",
                assisted=False,
                split="train",
                start_turn=0,
                case_id="toy",
                arm_seed=seed,
                first_prompt_sha256=arm,
                policy_sha256="same",
                max_turns=32,
                wall_seconds=10800,
                submitted=False,
                replayed=False,
                success=False,
                status="failed",
                termination="model_stop",
                turns=1,
                output_tokens=8,
                investigation_seconds=10,
                assessment_seconds=2,
                session_sha256=gen.sha(path),
            )
            results[name] = dict(directory=directory, grade=grade, elapsed_seconds=15)
    return jobs, results, controls


def test_unsubmitted_starts_and_mismatched_comparisons(tmp_path):
    jobs, results, controls = _queue(tmp_path)
    report = summarize(jobs, results, controls)
    assert not any(report["successes"].values())
    assert report["totals"]["inspect"]["voluntary_stops"] == 2
    with pytest.raises(ValueError, match="matched"):
        summarize(jobs[:-1], results, controls)
    grade = results["six-1"]["grade"]
    grade["assisted"] = True
    with pytest.raises(ValueError, match="Invalid"):
        summarize(jobs, results, controls)
    grade.update(assisted=False, policy_sha256="different")
    with pytest.raises(ValueError, match="matched"):
        summarize(jobs, results, controls)
    grade.update(policy_sha256="same", first_prompt_sha256="changed")
    with pytest.raises(ValueError, match="Invalid"):
        summarize(jobs, results, controls)


def test_pair_by_seed_count_distinct_edits_and_preservation_failures(tmp_path):
    jobs, results, controls = _queue(tmp_path)
    counts = dict(questions=8, losses=2, recovered=2, gains=3, gains_kept=2, newly_wrong=2, updated_correct=6)
    trial = results["six-0"]
    path = trial["directory"] / "session.json"
    tests, turns = [], []
    for i, patch in enumerate((None, "", "a", "a", "b")):
        tests.append(dict(wall_seconds=1, validation=dict(empty=not patch), patch_sha256=patch))
        scores = {split: dict(totals=counts) for split in ("fit", "verify")}
        observation = dict(test=i, valid=patch is not None, development=dict(scores=scores))
        turns.append(dict(turn=i, actions=[dict(action="test")], observations=[observation]))
    turns.append(dict(actions=[], observations=[dict(type="action_error")]))
    commands = [dict(wall_seconds=1, status="execution_error")]
    gen.write(path, dict(commands=commands, tests=tests, turns=turns, generations=[]))
    trial["grade"].update(session_sha256=gen.sha(path), test=4, turns=8)
    for key, issue, verdict in (
        ("six-0", "target/gain_retention", "fail"),
        ("six-1", "target/recovery", "pass"),
        ("inspect-0", "target/gain_retention", "inconclusive"),
        ("current-0", "target/recovery", "pass"),
        ("current-1", "target/recovery", "fail"),
    ):
        results[key]["grade"].update(
            submitted=True,
            replayed=True,
            unchanged=False,
            success=verdict == "pass",
            status="inconclusive" if verdict == "inconclusive" else "graded",
            checks={issue: verdict},
            termination="model_finish",
        )
    report = summarize(jobs, results, controls)
    assert report["successes"] == dict(current=1, inspect=0, six=1)
    assert report["paired"]["six_vs_current"] == dict(wins=1, losses=1, ties=0)
    totals = report["totals"]
    assert totals["current"]["preservation_failures"] == totals["inspect"]["preservation_failures"] == 0
    assert totals["inspect"]["inconclusive"] == 1
    assert (
        totals["six"].items()
        >= dict(
            preservation_failures=1,
            changed_tests=3,
            distinct_changed_patches=2,
            tests_beyond_four=1,
            new_patches_beyond_four=1,
            submitted_beyond_four=1,
            empty_tests=1,
            invalid_tests=1,
            probe_errors=1,
            action_errors=1,
            test_seconds=5,
            elapsed_seconds=30,
        ).items()
    )
    test = report["trials"]["six-0"]["public"][4]
    assert test["verify"]["stable_broken"] == [1, 3]
    assert test["fit"]["gains_kept"] == [2, 3]
