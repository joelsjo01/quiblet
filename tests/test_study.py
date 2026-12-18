"""Integration at the actor and optimizer boundaries. No network or GPU is needed."""

from pathlib import Path
import platform

import pytest

from learning_fixture import REPAIR, training_plan
from test_solo import call, generate
from test_teacher import PACK, ROOT, hosted

from quiblet import investigator as gen
from quiblet.learning import batches, branches, plan, study


def grade(**kwargs):
    return {"reward": 1., "eligible_for_rl": True, "assisted": False,
            "split": "train", "status": "graded", "arm_seed": 1,
            **dict.fromkeys(("case_sha256", "panel_sha256", "policy_sha256", "state",
                             "start_turn", "config_sha256", "max_turns", "wall_seconds"), 0), **kwargs}


@pytest.mark.parametrize("changes", [{"reward": -1}, {"reward": None}, {"reward": float("nan")},
                                      {"assisted": True}, {"arm_seed": 1}, {"state": "other"},
                                      {"status": "infra_error"}, {"policy_sha256": "stale"},
                                      {"split": "development"}, {"wall_seconds": 4}])
def test_unusable_pairs(changes):
    right = {**grade(arm_seed=2), **changes}
    with pytest.raises(ValueError):
        batches.advantages(grade(), right)


def test_ties_and_magnitude():
    assert batches.advantages(grade(), grade(arm_seed=2)) == (0, 0)
    assert batches.advantages(grade(), grade(arm_seed=2, reward=.75)) == (.25, -.25)


def test_durable_commit(tmp_path):
    out = tmp_path / "job"
    first = study.completed(out, "input", lambda: {"result": 2})
    assert study.completed(out, "input", lambda: pytest.fail("duplicate")) == first
    with pytest.raises(ValueError):
        study.completed(out, "other", dict)
    gen.write(out / "result.json", {"input": "input", "digest": "broken", "result": {}})
    with pytest.raises(ValueError):
        study.completed(out, "input", dict)


def test_unapproved_hosted_study_does_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    with pytest.raises(ValueError, match="explicit"):
        study.run({"jobs": [{"teacher": {"provider": "openai"}}]}, tmp_path / "new")
    assert not list(tmp_path.iterdir())


def test_invalid_model_leaves_a_reusable_output_name(tmp_path, monkeypatch):
    def reject(*args):
        raise ValueError("Bad manifest")

    monkeypatch.setattr(gen, "verify_model", reject)
    spec = {"jobs": [], "model": str(tmp_path / "model"), "cases": {"cases": []},
            "config": {"models": {"qwen": {}}}}
    with pytest.raises(ValueError, match="manifest"):
        study.run(spec, tmp_path / "study")
    assert not (tmp_path / "study").exists()


def test_extension_checks_approval_and_expiry_before_registration(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    expired = hosted(prices_valid_until="2001-01-01")
    gen.write(tmp_path / "registration.json", {})
    spec = {"jobs": [{"id": "new", "teacher": expired}]}
    with pytest.raises(ValueError, match="explicit"):
        study.run(spec, tmp_path, extend=True)
    with pytest.raises(ValueError, match="pricing"):
        study.run(spec, tmp_path, allow_hosted=True, extend=True)
    assert not (tmp_path / "extensions.json").exists()
    terms = {k: hosted()[k] for k in ("prices_valid_until", "eur_per_usd", "overhead_factor",
                                      "budget_usd", "budget_eur")}
    assert study._hosted_terms(expired, terms) == hosted()
    for bad in ({"model": "new"}, {"budget_eur": 2}, {"budget_usd": 2}):
        with pytest.raises(ValueError, match="Renewal"):
            study._hosted_terms(expired, {**terms, **bad})


def fake_actor(protocol, model, kind, seed, output, interpreter, **kwargs):
    """Fixed test responses exercise the role boundary. No optimizer accepts fake tensors."""
    learning = kwargs["learning"]
    index = int(output.name.split("-")[-1])
    if index == 0:
        action = call("write", path="notes.py", content="print('before')")
    elif index == 1:
        action = call("run", path="notes.py")
    elif not learning["capture"]:
        action = call("stop", reason="No more work")
    elif kwargs["sampling_seed"] == study.flow.turn_sampling_seed(9, index):
        action = call("stop", reason="No repair")
    else:
        action = [call("write", path="fix.py", content=REPAIR),
                  call("test", strategy="fix.py", limit=1), call("finish", test=0)][index-2]
    result = generate(protocol, model, kind, seed, output, interpreter, responses=iter([action]), **kwargs)
    request = gen.read(output / "request.json")
    gen.write(output / "request.json", {**request, "learning": learning})
    gen.write(output / "response-tokens.json", [42, 248069, 248058, index, 248046])
    (output / "features.safetensors").write_bytes(b"test sentinel")
    result.update(request_sha256=gen.sha(output / "request.json"),
                  recorded_generation_tokens=5, response_tokens_sha256=gen.sha(output / "response-tokens.json"),
                  sampling_seed=kwargs["sampling_seed"], learning=learning,
                  features_sha256=gen.sha(output / "features.safetensors"))
    gen.write(output / "generation.json", result)
    return result


@pytest.mark.skipif(platform.system() != "Darwin" or not (PACK / "tokenizer.json").exists(),
                    reason="Requires macOS Seatbelt and the installed Bonsai tokenizer")
def test_restore_correct_grade_train_pair_and_resume(tmp_path, monkeypatch):
    cases = training_plan(tmp_path)
    gen.write(tmp_path / "cases.json", cases)
    demonstration = {"provider": "scripted", "actions": [
        {"action": "write", "path": "fix.py", "content": REPAIR},
        {"action": "test", "strategy": "fix.py", "limit": 1},
        {"action": "finish", "test": 0}]}
    jobs = [{"id": "early", "kind": "prefix", "case": "fixture", "turns": 2, "seed": 3},
            {"id": "expert", "kind": "teach", "case": "fixture", "prefix": "early", "teacher": demonstration},
            {"id": "fit", "kind": "sft", "examples": ["expert"]},
            {"id": "rl", "kind": "rloo", "policy": "fit", "min_informative_cases": 1,
             "pairs": [{"case": "fixture", "prefix": "early", "seeds": [8, 9]}]},
            {"id": "matched", "kind": "refit", "policy": "fit", "source": "rl"}]
    spec = {"version": 1, "model": str(PACK), "cases": "cases.json", "jobs": jobs,
            "config": str(ROOT / "configs/investigator_bonsai_from_scratch.json"),
            "max_turns": 7, "wall_seconds": 900, "read_page_characters": 2048}
    gen.write(tmp_path / "study.json", spec)
    resolved = plan.resolve(tmp_path / "study.json")
    assert resolved["config"]["read_page_characters"] == 2048
    output = tmp_path / "queue"
    pause = output / "PAUSE"
    calls = []

    def interrupt_once(*args, **kwargs):
        if not calls:
            pause.touch()
        calls.append(args[4].name)
        return fake_actor(*args, **kwargs)

    monkeypatch.setattr(gen, "generate", interrupt_once)
    updates = []

    def boundary(self, folder, kind, parent, items, divisor=1, **report):
        updates.append(kind)
        if kind == "sft":
            assert [e["turn"] for e in items] == [2, 3, 4]
            assert all(not any(e["mask"][:3]) and all(e["mask"][3:]) and len(e["prompt"]) > 3000 for e in items)
            assert sum(e["weight"] for e in items) == pytest.approx(1)
        elif kind == "rloo":
            assert report["pairs"][0]["rewards"] == [1, 0]
            assert [i["turn"] for i in items] == [2, 3, 4, 2]
            assert [i["weight"] * divisor for i in items] == [1, 1, 1, -1]
            assert items[0]["prompt"] == items[-1]["prompt"]
        else:
            assert kind == "refit"
            assert [i["turn"] for i in items] == [2, 3, 4]
            assert all(i["offset"] == 2 for i in items)
            assert sum(i["weight"] * 3 for i in items) == pytest.approx(1.)
        return {"policy": self.base, **report}

    monkeypatch.setattr(study.Study, "update", boundary)
    with pytest.raises(InterruptedError, match="PAUSE"):
        study.run(resolved, output)
    assert len(calls) == 1
    pause.unlink()
    results = study.run(resolved, output)
    assert results["expert"]["grade"]["success"]
    assert not results["expert"]["grade"]["eligible_for_rl"]
    assert results["rl"]["pairs"][0]["advantage"] == 1
    assert study.run(resolved, output) == results
    assert updates == ["sft", "rloo", "refit"]
    assert len(calls) == 6
    state = results["early"]["snapshot"]
    (Path(state["directory"]) / "workspace/notes.py").write_text("print('tamper')")
    with pytest.raises(ValueError, match="origin"):
        branches.restore(state, tmp_path / "other", cases["cases"][0], output / "config.json")


@pytest.mark.parametrize("changes", [{"top_k": 1}, {"top_k": True}, {"temp": 0.}, {"temp": float("inf")},
                                      {"min_p": .1}, {"top_p": float("nan")}, {"other": True}])
def test_sampling_support(changes):
    valid = dict(temp=1., top_k=20, top_p=.95, min_p=0.)
    plan.validate_sampling(valid)
    with pytest.raises(ValueError):
        plan.validate_sampling({**valid, **changes})


def test_ties_and_exclusions_never_duplicate_an_evaluation(monkeypatch, tmp_path):
    runner = study.Study.__new__(study.Study)
    runner.results = {"base": {"policy": {"sha256": "a"}}, "fit": {"policy": {"sha256": "b"}}}
    runner.used = set()
    runner.settings = {"scale": 1024}
    runner.plan = {"config": {}}
    eligible = False

    def attempt(*args, **kwargs):
        return {"grade": {"eligible_for_rl": eligible}}

    monkeypatch.setattr(runner, "attempt", attempt)
    batch = {"kind": "rloo", "policy": "fit", "pairs": [{"case": "train", "seeds": [5, 6]}]}
    skipped = runner.dispatch(batch, tmp_path)
    assert skipped["alias"] == "fit" and len(skipped["excluded"]) == 1
    assert len(skipped["draws"]) == 2 and skipped["pairs"] == []
    eligible = True
    monkeypatch.setattr(batches, "on_policy", lambda *a: ([], [{"advantage": 0.}], 2048))
    runner.results["tie"] = runner.dispatch(batch, tmp_path)
    assert runner.results["tie"]["alias"] == "fit"
    monkeypatch.setattr(study, "compare_attempts", lambda arms, baseline: sorted(arms))
    report = runner.dispatch({"kind": "evaluate", "policies": ["tie", "base", "fit"],
                              "case": "dev", "seed": 1}, tmp_path)
    assert report["comparison"] == ["base", "fit"] and report["aliases"] == {"tie": "fit"}
    runner.used.update(map(tuple, skipped["draws"]))
    with pytest.raises(ValueError, match="already sampled"):
        runner.dispatch({**batch, "policy": "tie"}, tmp_path)


def test_frozen_grade_reuse_requires_an_earlier_matched_base_only_job():
    cases = {"cases": [{"id": name, "split": split} for name, split in
                       [("t", "train"), ("a", "development"), ("b", "development")]]}
    frozen = {"kind": "evaluate", "id": "early", "policies": ["base"], "case": "a", "seed": 3}
    teach = {"id": "demo", "kind": "teach", "case": "t",
             "teacher": {"provider": "scripted", "actions": [{"action": "stop", "reason": "done"}]}}
    fit = {"kind": "sft", "id": "fit", "examples": ["demo"]}
    later = {**frozen, "id": "later", "policies": ["base", "fit"], "baseline": "early"}
    plan._validate_jobs({"jobs": [frozen]}, cases)
    plan._validate_jobs({"jobs": [frozen, teach, fit, later]}, cases)
    for change in ({"baseline": "fit"}, {"baseline": None}, {"baseline": "later"}, {"case": "b"},
                   {"case": "t"}, {"seed": 4}, {"policies": ["fit"]}, {"policies": ["base"]}):
        with pytest.raises(ValueError):
            plan._validate_jobs({"jobs": [frozen, teach, fit, {**later, **change}]}, cases)
    with pytest.raises(ValueError, match="development"):
        plan._validate_jobs({"jobs": [{**frozen, "case": "t"}]}, cases)


def test_frozen_attempt_is_reused_once_at_full_cost_with_a_matched_opening(monkeypatch, tmp_path):
    runner = study.Study.__new__(study.Study)
    runner.base = {"sha256": "a"}
    runner.root = tmp_path
    runner.results = {"base": {"policy": runner.base}, "fit": {"policy": {"sha256": "b"}}}
    calls = []
    opening = "shared"

    def attempt(directory, case, seed, *, policy, split):
        assert split == "development"
        calls.append(policy["sha256"])
        session = directory / "session/session.json"
        session.parent.mkdir(parents=True, exist_ok=True)
        gen.write(session, {"policy": policy})
        record = {"case_id": case, "arm_seed": seed, "split": split, "kind": "natural",
                  "actor": "student", "start_turn": 0, "assisted": False, "policy_sha256": policy["sha256"],
                  "case_sha256": case, "panel_sha256": case, "lineage": case, "family": case, "mechanism": case,
                  "config_sha256": "cfg", "model_sha256": "model", "sources_sha256": "src", "max_turns": 5,
                  "wall_seconds": 200, "first_prompt_sha256": opening, "success": False, "submitted": False,
                  "replayed": False, "status": "failed", "turns": 5, "tests": 0, "session_sha256": gen.sha(session),
                  "investigation_seconds": 70, "assessment_seconds": 12, "paid_eur": 0, "paid_usd": 0, "output_tokens": 15}
        (directory / "grade").mkdir(exist_ok=True)
        gen.write(directory / "grade/assessment.json", record)
        return {"grade": record}

    monkeypatch.setattr(runner, "attempt", attempt)
    first = {"kind": "evaluate", "policies": ["base"], "case": "dev", "seed": 3}
    runner.results["early"] = runner.dispatch(first, tmp_path / "jobs/early")
    assert runner.results["early"]["comparison"] is None
    later = {**first, "policies": ["fit", "base"], "baseline": "early"}
    report = runner.dispatch(later, tmp_path / "jobs/later")
    assert report["baseline"] == "early"
    assert calls == ["a", "b"]
    assert not (tmp_path / "jobs/later/base").exists()
    assert report["comparison"]["strata"]["natural"]["arms"]["base"]["totals"]["investigation_seconds"] == 70
    opening = "different"
    with pytest.raises(ValueError, match="first_prompt_sha256"):
        runner.dispatch(later, tmp_path / "jobs/changed")
    gen.write(tmp_path / "jobs/early/base/session/session.json", {})
    with pytest.raises(ValueError, match="Frozen baseline"):
        runner.dispatch(later, tmp_path / "jobs/tampered")
    assert calls == ["a", "b", "b"]


def test_same_draws_same_parent_only():
    cases = {"cases": [{"id": "t", "split": "train"}, {"id": "s", "split": "train"}]}
    jobs = [{"id": "teacher", "kind": "teach", "case": "t",
             "teacher": {"provider": "scripted", "actions": [{"action": "stop", "reason": "done"}]}},
            {"id": "fit", "kind": "sft", "examples": ["teacher"]},
            {"id": "rl", "kind": "rloo", "policy": "fit",
             "pairs": [{"case": "t", "seeds": [1, 2]}, {"case": "s", "seeds": [3, 4]}]}]
    plan._validate_jobs({"jobs": jobs}, cases)
    one = {**jobs[-1], "pairs": jobs[-1]["pairs"][:1]}
    with pytest.raises(ValueError, match="distinct training cases"):
        plan._validate_jobs({"jobs": [*jobs[:-1], one]}, cases)
    plan._validate_jobs({"jobs": [*jobs[:-1], {**one, "min_informative_cases": 1}]}, cases)
    for bad in (0, True, 1.5, 3):
        with pytest.raises(ValueError):
            plan._validate_jobs({"jobs": [*jobs[:-1], {**jobs[-1], "min_informative_cases": bad}]}, cases)
    with pytest.raises(ValueError, match="same parent"):
        plan._validate_jobs({"jobs": jobs + [{"kind": "refit", "id": "r", "source": "rl", "policy": "base"}]}, cases)
    with pytest.raises(ValueError, match="unique"):
        plan._validate_jobs({"jobs": jobs + [{**jobs[1], "id": "FIT"}]}, cases)
    prefixes = [{"id": name, "kind": "prefix", "case": "t", "seed": 3, "turns": 2}
                for name in ("left", "right")]
    with pytest.raises(ValueError, match="Duplicate prefix"):
        plan._validate_jobs({"jobs": jobs + prefixes, "max_turns": 4}, cases)
    jobs[-1]["pairs"][0]["seeds"] = [3, 3]
    with pytest.raises(ValueError, match="Duplicate"):
        plan._validate_jobs({"jobs": jobs}, cases)


def test_rloo_counts_only_distinct_cases_with_unequal_eligible_rewards(monkeypatch, tmp_path):
    runner = study.Study.__new__(study.Study)
    runner.results = {"fit": {"policy": {"sha256": "p"}}}
    runner.used = set()
    runner.settings = {"scale": 1024}
    runner.plan = {"config": {}}
    batch = {"kind": "rloo", "policy": "fit", "pairs": [
        {"case": "a", "seeds": [1, 2]}, {"case": "a", "seeds": [3, 4]},
        {"case": "b", "seeds": [5, 6]}, {"case": "c", "seeds": [7, 8]}]}
    rewards = [1., 0., 0., 1., 0., 0., None, 1.]

    def attempt(directory, case, seed, **kwargs):
        reward = rewards[seed - 1]
        result = grade(arm_seed=seed, state="start-" + case, case_sha256=case,
                       eligible_for_rl=reward is not None, reward=reward)
        return {"directory": str(directory), "grade": result, "grade_sha256": str(seed)}

    def decisions(record, policy, config, weight):
        return [{"prompt": record["state"], "tokens": [record["arm_seed"]], "seed": record["arm_seed"]}]

    monkeypatch.setattr(runner, "attempt", attempt)
    monkeypatch.setattr(batches, "admitted", lambda a: (a["grade"], a["grade"]))
    monkeypatch.setattr(batches, "_decisions", decisions)
    monkeypatch.setattr(runner, "update", lambda *args, **kwargs: pytest.fail("Premature update"))
    skipped = runner.dispatch(batch, tmp_path)
    assert skipped["alias"] == "fit" and skipped["policy"] == runner.results["fit"]["policy"]
    assert skipped["informative_cases"] == skipped["informative_states"] == 1
    assert len(skipped["draws"]) == 8 and len(skipped["excluded"]) == 1
    assert [p["advantage"] for p in skipped["pairs"]] == [1, -1, 0]

    def update(directory, mode, parent, items, divisor, **report):
        assert mode == "rloo" and parent == runner.results["fit"] and items
        return {"divisor": divisor, **report}

    monkeypatch.setattr(runner, "update", update)
    assert runner.dispatch({**batch, "min_informative_cases": 1}, tmp_path)["divisor"] == 6 * 1024
    rewards[4] = .25
    updated = runner.dispatch(batch, tmp_path)
    assert updated["informative_cases"] == updated["informative_states"] == 2
    assert updated["divisor"] == 6 * 1024


def test_versioned_file_digest_catches_in_place_rewrite(tmp_path):
    path = tmp_path / "weights"
    with path.open("wb") as stream:
        stream.truncate(17 * 1024**2)
    original = gen.immutable_digest(path)
    assert gen.immutable_digest(path) == original
    with path.open("r+b") as stream:
        stream.write(b"changed")
    assert gen.immutable_digest(path) != original


def test_only_completed_studies_accept_new_jobs(tmp_path):
    spec = {"config": {"k": 3}, "jobs": [{"id": "a"}]}
    inputs = {"plan": spec, "base": {"adapter": None}, "sources": {"v": 1}}
    pinned = study.register(tmp_path, inputs)
    more = {**inputs, "plan": {**spec, "jobs": [*spec["jobs"], {"id": "b"}]}}
    with pytest.raises(ValueError, match="Finish"):
        study.register(tmp_path, more, extend=True)
    (tmp_path / "jobs").mkdir()
    directory = tmp_path / "jobs/a"
    identity = study.fingerprint(pinned)
    key = study.fingerprint([identity, spec["jobs"][0]])
    result = study.completed(directory, key, lambda: {"value": 2})
    summary = {"identity": identity, "plan_sha256": study.fingerprint(spec),
               "results": {"base": {"policy": inputs["base"]}, "a": result},
               "chain": study.fingerprint([key, result])}
    gen.write(tmp_path / "study.json", {**summary, "chain": "wrong"})
    with pytest.raises(ValueError, match="summary"):
        study.register(tmp_path, more, extend=True)
    assert not (tmp_path / "extensions.json").exists()
    gen.write(tmp_path / "study.json", summary)
    with pytest.raises(ValueError, match="append-only"):
        study.register(tmp_path, more)
    assert study.register(tmp_path, more, extend=True) == pinned
    assert study.register(tmp_path, more) == pinned
    with pytest.raises(ValueError):
        study.register(tmp_path, inputs, extend=True)
    with pytest.raises(ValueError):
        study.register(tmp_path, {**more, "sources": {"v": 2}}, extend=True)
    (directory / "result.json").unlink()
    with pytest.raises(ValueError, match="Missing committed"):
        study.register(tmp_path, more)


def test_committed_attempt_cannot_lose_or_replace_its_evidence(tmp_path):
    folder = tmp_path / "job"
    grade = folder / "attempt/grade/assessment.json"

    def operation():
        grade.parent.mkdir(parents=True)
        gen.write(grade, {"reward": 0.0})
        return {"value": 1}

    study.completed(folder, "input", operation)
    gen.write(grade, {"reward": 1.0})
    with pytest.raises(ValueError, match="altered"):
        study.completed(folder, "input", operation)
    grade.unlink()
    with pytest.raises(ValueError, match="altered"):
        study.completed(folder, "input", operation)


def test_pause_seals_all_mutable_inputs_and_local_retries_retain_evidence(tmp_path):
    session = tmp_path / "session"
    for folder in ("artifacts", "workspace", "public-scores"):
        (session / folder).mkdir(parents=True)
    gen.write(session / "session.json", {"phase": "paused"})
    gen.write(tmp_path / "pause.json", branches.mutable_state(session))
    branches.verify_pause(session)
    (session / "workspace" / "new.py").write_text("print(1)")
    with pytest.raises(ValueError, match="Paused"):
        branches.verify_pause(session)
    grade = tmp_path / "grade"
    grade.mkdir()
    gen.write(grade / "assessment.json", {"status": "infra_error"})
    study.prepare_local_retry(grade)
    assert not grade.exists()
    assert len(list(tmp_path.glob("grade-uncommitted-*/assessment.json"))) == 1


def test_branch_needs_clean_stop_and_remaining_budget():
    row = {"phase": "stopped", "termination": "turn_limit", "interruptions": [],
           "turns": [{"actions": [{"action": "scores"}]}],
           "active_wall_seconds": 2.4, "learning": {"wall_seconds": 10},
           "generations": [{"status": "response_ready", "finish_reason": "stop"}]}
    assert branches.branchable(row)
    assert not branches.branchable({**row, "turns": [{"actions": [], "observations": [{"type": "action_error"}]}]})
    assert not branches.branchable({**row, "generations": [{"status": "generated", "finish_reason": "stop"}]})
    assert not branches.branchable({**row, "active_wall_seconds": 9.5})
    for reason in ("repetition", "length"):
        assert not branches.branchable({**row, "generations": [{"status": "generated", "finish_reason": reason}]})


def test_checkpoint_requires_intact_optimizer(tmp_path):
    for name in ("adapter", "optimizer", "job.json"):
        (tmp_path / name).write_bytes(b"fixture")
    digest = gen.sha(tmp_path / "adapter")
    row = {"policy": {"adapter": str(tmp_path / "adapter"), "sha256": digest},
           "optimizer": {"file": str(tmp_path / "optimizer"), "sha256": digest},
           "job_sha256": digest, "history": [{"tokens": 1}], "features": [{"count": 1}],
           "mode": "sft", "parent": "base", "parameters": 1, "versions": {}, "device": {},
           "worker_seconds": 1, "preparation_seconds": 1, "mlx_peak_bytes": 1}
    gen.write(tmp_path / "checkpoint.json", {})
    with pytest.raises(ValueError, match="optimizer"):
        study.check_checkpoint(row)
    gen.write(tmp_path / "checkpoint.json", {k: v for k, v in row.items() if k != "history"})
    with pytest.raises(ValueError, match="optimizer"):
        study.check_checkpoint(row)
    gen.write(tmp_path / "checkpoint.json", row)
    study.check_checkpoint(row)
    (tmp_path / "optimizer").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="optimizer"):
        study.check_checkpoint(row)


def test_status_counts_a_shared_prefix_once_and_never_renders_text(tmp_path):
    import json
    from quiblet.learning.status import status
    (tmp_path / "LOCK").touch()
    jobs = [{"id": "p", "kind": "prefix"}, {"id": "rl", "kind": "rloo", "pairs": [{}]}]
    gen.write(tmp_path / "registration.json", {"plan": {"jobs": jobs}})
    generation = {"prompt_tokens": 10, "recorded_generation_tokens": 4,
                  "prefix_cache": {"cached_tokens": 2}, "final_response": "test-private-string"}
    for name, child, start in [("p", "attempt", 0), ("rl", "pair-000-0", 1), ("rl", "pair-000-1", 1)]:
        path = tmp_path / "jobs" / name
        folder = path / child / "session"
        folder.mkdir(parents=True)
        gen.write(path / "intent.json", {"started": 0})
        gen.write(folder / "session.json",
                  {"learning": {"start_turn": start}, "phase": "stopped", "turns": [0] * (start + 1),
                   "wall_seconds": 5, "generations": [generation] * (start + 1)})
    report = status(tmp_path)
    assert report["totals"]["sampled_tokens"] == 12
    assert report["totals"]["uncached_tokens"] == 24
    assert "test-private-string" not in json.dumps(report)
    assert not report["running"]
    (tmp_path / "jobs/p/intent.json").unlink()
    with pytest.raises(ValueError, match="Missing intent"):
        status(tmp_path)
