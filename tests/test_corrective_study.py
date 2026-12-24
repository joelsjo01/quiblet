"""Contract checks for the fixed training mixture and fresh comparison."""

from collections import Counter
from math import sqrt

import pytest

from quiblet import investigator as gen, research_investigator as flow
from quiblet.learning.teacher import native_answer
from quiblet.workspace_tools import team_tools
from tools.corrective_sft import mixture, runner


def test_training_only_queue_and_rotating_order():
    jobs = runner.jobs()
    assert [j["kind"] for j in jobs] == ["teach"] * 7 + ["sft"] + ["evaluate"] * 9
    assert len({j["trial"] for j in jobs[:7]}) == 7
    prior = {j["id"]: j for j in runner.phase1.jobs()}
    assert all(j["case"] == prior[j["trial"]]["case"] for j in jobs[:7])
    assert jobs[7]["policy"] == "base"
    trials = jobs[8:]
    assert set(j["seed"] for j in trials).isdisjoint(j["seed"] for j in prior.values())
    for i, (name, _) in enumerate(runner.phase1.CASES):
        case = [j for j in trials if j["case"] == name]
        assert {j["arm"] for j in case} == {j["arm"] for j in trials[i::3]} == set(runner.ARMS)
        assert {j["seed"] for j in case} == {621 + i}


def test_label_offsets_ignore_filtered_failure():
    j = next(j for j in runner.jobs() if j.get("lesson") == "fix-import")
    rows = [dict(turn=j["turn"] + i) for i in (0, 2, 3, 4)]
    assert mixture._labels(j, rows) == rows[1:]
    with pytest.raises(ValueError, match="Unusable"):
        mixture._labels(j, rows[:-1])


def test_native_defaults_checked_against_the_real_protocol(tmp_path):
    tools = team_tools(config={"learning_offline": True})
    path = tmp_path / "protocol.json"
    gen.write(path, dict(tools=tools))
    for job in runner.jobs()[:7]:
        for action in job["actions"]:
            _, parsed = flow.parse_native_calls(native_answer(action, tools), tools=tools)
            assert mixture._expected_action(action, path) == parsed[0]
            if action["action"] == "remember":
                assert "evidence" not in action and parsed[0]["evidence"] == ""


def test_staged_errors_must_actually_match_the_demonstrated_fix():
    failed = dict(valid=False, execution=dict(stderr=dict(text="NameError: name 'torch' is not defined")))
    turns = [dict(observations=[{}]), dict(observations=[failed])]
    assert mixture._staged_context("fix-import", turns)
    failed["execution"]["stderr"]["text"] = "Out of disk space"
    assert not mixture._staged_context("fix-import", turns)
    assert not mixture._staged_context("check-scorer", turns)
    assert not mixture._staged_context("convert-probe", turns)


def test_case_balance_repeated_scripts_and_rejected_trajectory(monkeypatch):
    def item(case, token, turn):
        return dict(case=case, prompt=[turn], tokens=[token], turn=turn, mask=[True])

    clean = [item("a", 1, 1), item("a", 1, 2), item("a", 2, 3), item("b", 3, 4), item("c", 4, 5)]
    jobs = [dict(id=str(n), lesson=str(n), case=c) for n, c in enumerate("aabc")]
    results = {j["id"]: dict(grade_sha256=j["id"], grade=dict(success=j["id"] != "1")) for j in jobs}

    def suffix(job, result, model):
        if not result["grade"]["success"]:
            return []
        return [item(job["case"], 9, int(job["id"]) + 5)]

    monkeypatch.setattr(mixture, "_suffix", suffix)
    items, manifest = mixture.assemble(clean, jobs, results, None)
    assert manifest["corrective"] == 3 and manifest["original"] == 5
    assert not manifest["lessons"]["1"]["labelled_turns"]
    totals = Counter()
    for row in items[:5]:
        totals[row["case"]] += row["weight"]
    assert totals == pytest.approx(dict(a=1 / 6, b=1 / 6, c=1 / 6))
    assert items[0]["weight"] * sqrt(2) == pytest.approx(items[2]["weight"])
    assert [r["weight"] for r in items[5:]] == pytest.approx([1 / 6] * 3)
    with pytest.raises(ValueError, match="outside"):
        mixture.assemble(clean[:-1], jobs, results, None)
    results["3"]["grade"]["success"] = False
    with pytest.raises(ValueError, match="all three"):
        mixture.assemble(clean, jobs, results, None)
