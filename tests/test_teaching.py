"""Counterexamples to superficial tool, position, credit and provenance shortcuts."""

from types import SimpleNamespace

import pytest

from quiblet import investigator as gen, overnight
from tools.edit_study import data, design, inputs
from tools.teaching import admission, curriculum, examples, runner


def test_revised_queue_has_matched_orders_and_real_last_turns():
    cfg = design.config(dict(gen.read(overnight.COLD_CONFIG), learning_offline=True, repair_assignment=True))
    q = curriculum.jobs()
    curriculum.validate(q, cfg)
    groups = {}
    prefixes = {}
    turns = []
    transitions = 0
    for j in q:
        assert j["case"] not in inputs.CASE_IDS
        if j["kind"] == "prefix":
            prefixes[j["id"]] = j
            continue
        assert j["kind"] == "teach" and j["teacher"]["provider"] == "scripted"
        a = data.lesson_actions(j["teacher"])
        assert len(j["teacher"]["actions"]) <= 32
        assert j["labels"] == [i for i in range(len(a)) if i not in j["exclude"]]
        if "prefix" in j:
            assert prefixes[j["prefix"]]["case"] == j["case"]
        if j["scenario"] == "decline":
            assert j["labels"] == [len(a) - 1] and a[-1]["action"] == "stop"
            continue
        if j["profile"] == "last":
            assert len(a) == 32 and a[-1]["action"] == "finish"
        tests = [i for i, action in enumerate(a) if action["action"] == "test"]
        chosen = a[-1]["test"]
        selected = tests[chosen]
        assert set(j["labels"]) & set(tests) == ({selected} if j["scenario"] != "accept" else set())
        if j["scenario"].startswith("order-"):
            groups.setdefault((j["case"], j["pair"]), []).append((chosen, j["methods"]))
        if selected in j["labels"]:
            transitions += selected > 0 and a[selected - 1]["action"] == "test"
            turns.append(selected)
    assert len(groups) >= 4 and len(prefixes) >= 4 and transitions >= 12
    assert sum(t >= 8 for t in turns) >= 15
    for pairs in groups.values():
        ((i, a), (j, b)) = sorted(pairs)
        assert i == 0 and j == 1 and a == b[::-1]
    # Even knowing the two exact algorithms cannot identify the superior edit.
    assert (
        sorted(groups["train-fewnerd", "contest"])[0][1]
        == sorted(groups["train-jp-fields", "contest-1"])[1][1]
    )
    with pytest.raises(ValueError, match="Duplicate"):
        curriculum.validate(q + [q[-1]], cfg)


def test_scripted_programs_and_counterfactual_stops():
    jobs = [job for job in curriculum.jobs() if job["kind"] == "teach"]
    assert len({job["case"] for job in jobs}) >= 15
    methods = set()
    for job in jobs:
        actions = data.lesson_actions(job["teacher"])
        tests = 0
        for i, action in enumerate(actions):
            if action["action"] in ("python", "test"):
                compile(action["code"], job["id"], "exec")
            if action["action"] == "test":
                assert action["code"] == curriculum.EDITS[job["methods"][tests]]
                tests += 1
            if "test" in action:
                assert action["test"] in range(tests)
            if i in job["labels"]:
                assert action["action"] in ("test", "scores", "finish", "stop")
        assert 1 <= tests == len(job["methods"]) <= 6
        if actions[-1]["action"] == "stop":
            assert tests == 6
            pair = next(k for k in jobs if k["case"] == job["case"] and k["scenario"] == "reconsider")
            other = data.lesson_actions(pair["teacher"])
            assert sum(a != b for a, b in zip(actions[:-1], other[:-1], strict=True)) == 1
            assert sum(a != b for a, b in zip(job["methods"], pair["methods"], strict=True)) == 1
        else:
            assert actions[-1]["action"] == "finish"
            methods.add(job["methods"][actions[-1]["test"]].split("-")[0])
    assert len(methods) >= 8 and "missing" not in methods


def test_controlled_stops_require_the_same_five_measurements_and_opening():
    pos = dict(opening=1, history=list(range(6)), tests=list(range(6)), selected=3)
    neg = dict(opening=1, history=[0, 1, 2, 7, 4, 5], tests=[0, 1, 2, 99, 4, 5])
    assert examples._paired(pos, neg, reversal=False)
    for bad in (
        dict(neg, opening=0),
        dict(neg, tests=[0, 1, 8, 99, 4, 5]),
        dict(neg, history=[1, 1, 2, 7, 4, 5]),
        dict(neg, tests=[0, 1, 2, None, 4, 5]),
        dict(neg, tests=[0, 1, 2, 3, 6, 5]),
    ):
        assert not examples._paired(pos, bad, reversal=False)
    a = dict(opening=0, history=[1, 2, 3], tests=["A", "B"], selected=0, case="c", scenario="order-0")
    b = dict(a, history=[1, 3, 2], tests=["B", "A"], selected=1, scenario="order-1")
    assert examples._paired(a, b, reversal=True)
    rows = {"a": [1], "b": [1]}
    examples._match({"a": a, "b": dict(b, tests=["B", "C"])}, rows)
    assert not rows


def test_student_actions_stay_out_of_teacher_suffix(monkeypatch):
    job = next(j for j in curriculum.jobs() if j.get("prefix"))
    record = dict(
        learning=dict(start_turn=2),
        turns=[{}, {}, dict(turn=2), dict(turn=3)],
        generations=[{"student": 1}, {"student": 2}, {"teacher": 0}, {"teacher": 1}],
        tests=[dict(valid=True, validation=dict(empty=False))],
    )
    result = dict(grade=dict(success=True, test=0))

    def suffix(part, teacher):
        assert part["generations"] == [{"teacher": 0}, {"teacher": 1}]
        assert [x["turn"] for x in part["turns"]] == [0, 1]

    monkeypatch.setattr(data, "check_script", suffix)
    monkeypatch.setattr(admission, "screen", lambda *_: {0: []})
    monkeypatch.setattr(admission, "choice", lambda *_: "admitted")
    items = [dict(turn=2), dict(turn=3)]
    monkeypatch.setattr(examples.batches, "supervised", lambda *_: (items, []))
    assert examples._correction(job, result, record, None, None)[0] == items
    items.insert(0, dict(turn=1))
    with pytest.raises(ValueError, match="Invalid student correction"):
        examples._correction(job, result, record, None, None)


def test_student_has_to_stall_and_preserve_the_clock(tmp_path):
    prefix, job = curriculum.jobs()[3:5]
    assert job["prefix"] == prefix["id"]
    session = SimpleNamespace(resolve=lambda _: None, root=tmp_path)
    assert "skipped" in runner.TeachingStudy.dispatch(session, job, tmp_path)
    session.cases = {(job["case"], "train"): dict(id=job["case"])}
    session.base = {}
    session.plan = dict(max_turns=32, wall_seconds=10800)
    session.registration = dict(epoch=12)
    state = dict(turns=5, remaining=10012, prefix_seed=prefix["seed"])
    meta = runner.TeachingStudy._meta(session, job, state)
    assert (meta["max_turns"], meta["wall_seconds"], meta["deadline"]) == (27, 10012, 10812)
    assert meta["assisted"] and meta["actor"] == "teacher"


def test_branch_reuses_an_eligible_student_edit_and_rejects_unclear_choices(monkeypatch):
    job = next(j for j in curriculum.jobs() if "prefix" in j)
    visible = {}
    monkeypatch.setattr(admission, "screen", lambda *_: visible)
    record = dict(tests=[])
    assert runner.continuation(job, record, {}) is job
    record["tests"] = [dict(valid=False)]
    replacement = runner.continuation(job, record, {})
    assert data.lesson_actions(replacement["teacher"])[-1]["test"] == 1
    assert job["methods"] == [replacement["methods"][-1]]
    assert replacement["labels"] == [0, 1]

    def score(passes, values):
        return [dict(passes=passes, visible=values, utility=values)] * 2

    record["tests"].append(dict(valid=True, validation=dict(empty=False)))
    assert runner.continuation(job, record, {}) is None
    visible[1] = score(True, [96, 94, 0])
    choose = runner.continuation(job, record, {})
    assert data.lesson_actions(choose["teacher"]) == [dict(action="finish", test=1)]
    assert choose["labels"] == [0]
    record["tests"].append(dict(valid=True, validation=dict(empty=False)))
    visible[2] = score(True, [92, 96, 0])
    assert runner.continuation(job, record, {}) is None
    visible[2] = score(False, [80, 90, -20])
    assert runner.continuation(job, record, {})["labels"] == [0]
    record["tests"].extend([dict(valid=False)] * 3)
    visible[1] = score(False, [45, 42, -19])
    assert runner.continuation(job, record, {}) is None


def test_repeated_case_pairs_are_checked_independently():
    def pair(name, left, right):
        return dict(
            case="a",
            scenario="order-0",
            opening=1,
            history=[1, 2],
            tests=[left, right],
            pair=name,
            selected=0,
        )

    one = pair("x", "A", "B")
    two = pair("y", "C", "D")
    review = dict(a=one, b=dict(one, history=[2, 1], tests=["B", "A"], selected=1, scenario="order-1"), c=two)
    rows = {k: [1] for k in review}
    with pytest.raises(ValueError, match="Duplicate side"):
        examples._match(dict(review, other=one), dict(rows, other=[1]))
    examples._match(review, rows)
    assert rows == {"a": [1], "b": [1]}
    assert review["a"]["paired"] == "b" and review["c"]["status"] == "unmatched_comparison"


def test_redundant_edits_do_not_displace_late_revisions_or_live_starts():
    rows, review = {}, {}
    for k, (scenario, n, prior) in enumerate(
        [
            ("order-1", 3, "test"),
            ("order-1", 4, "test"),
            ("late", 24, "test"),
            ("switch", 4, "scores"),
            ("correction", 6, "test"),
        ]
    ):
        rows[k] = [dict(tokens=[1], turn=n, prior=prior, action="test"), dict(turn=n + 1, action="finish")]
        review[k] = dict(case="target", scenario=scenario, selected=1)
    kept = list(examples._curate(rows, review))
    assert [k for k, r in kept if r["action"] == "test"] == [0, 2, 3, 4]
    assert len(kept) == 9 and review[1]["redundant_edits"] == [4]
