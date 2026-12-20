"""Shared paired evaluation test data and builders."""

from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

from quiblet.cases import digest, write_json
from quiblet.learning import assessment, comparison, journal
from quiblet.research_case import validate_patch
from quiblet.supervision import fingerprint
from quiblet_fixtures.outcomes import grades, rules
from tools.paired_sft import evaluation as ev


def _score(folder, case, patch, rows):
    write_json(
        folder / "measurement.json",
        dict(
            case=case,
            patch=str(folder / "patch.safetensors"),
            patch_sha256=patch,
        ),
    )
    write_json(folder / "evidence.json", {"rows": rows})
    score = assessment.score_outcomes(rows, rules(), max_stable_damage=0.0)
    score.update(
        reward=None,
        measurement_sha256=digest(folder / "measurement.json"),
        evidence_sha256=digest(folder / "evidence.json"),
    )
    write_json(folder / "score.json", score)
    return score


def build_case(tmp_path, monkeypatch):
    panel = tmp_path / "panel.json"
    write_json(panel, dict(contract=rules(), max_stable_damage=0.0))
    write_json(
        tmp_path / "bundle/case.json",
        dict(
            version=1,
            files={},
            parameters={
                "w": dict(shape=[1], bytes=4, dtype="torch.float32"),
            },
        ),
    )
    entry = dict(
        id=ev.CASE_ID,
        split="development",
        private_sha256="case",
        directory=str(tmp_path),
        panel=str(panel),
        panel_sha256=digest(panel),
        kind="natural",
        mechanism="grammar",
        family="gemma",
        lineage="270m",
    )
    controls = tmp_path / "controls"
    monkeypatch.setattr(ev, "CONTROLS", controls)
    public, results = [], {}
    choices = {"unchanged": 0, "rollback": 1, "blend": 3}
    fractions = [0.25, 0.5, 0.75]
    for i, f in enumerate((0.0, 1.0, *fractions)):
        folder = controls / f"candidate-{i}"
        write_json(folder / "public.json", {"candidate": i})
        rows = grades(recovered=(0, 24, 12, 24, 24)[i], gains_kept=0 if i in (1, 4) else 24)
        outcome = assessment.score_outcomes(rows, rules(), max_stable_damage=0.0)
        public.append(
            dict(
                index=i,
                reference_fraction=f,
                patch_sha256=str(i),
                outcome=outcome,
                rank=list(comparison._rank(outcome, f)),
                public_sha256=digest(folder / "public.json"),
            )
        )
    for method, i in choices.items():
        rows = grades(recovered=0 if i == 0 else 24, gains_kept=0 if i == 1 else 24)
        score = _score(controls / f"candidate-{i}", entry, str(i), rows)
        results[method] = dict(score, reference_fraction=public[i]["reference_fraction"])
    write_json(
        controls / "registration.json",
        dict(
            case=entry,
            fractions=fractions,
            source_sha256=digest(comparison.__file__),
            qualification_sha256="qualification",
        ),
    )
    pins = dict(case_sha256=fingerprint(entry), qualification_sha256="qualification")
    write_json(controls / "selection.json", dict(pins, public=public, choices=choices))
    write_json(
        controls / "controls.json",
        dict(pins, results=results, wall_seconds=10.0, selection_sha256=digest(controls / "selection.json")),
    )
    monkeypatch.setattr(ev, "CONTROLS_SHA256", digest(controls / "controls.json"))
    return entry


def _submission(output, test, grade, case, failure):
    original = output / "patch.safetensors"
    original.parent.mkdir()
    original.write_bytes(Path(test["patch"]).read_bytes())
    program = output / "program"
    program.mkdir()
    (program / "test.py").write_text("pass")
    write_json(
        output / "freeze.json",
        dict(
            test=1,
            strategy="test.py",
            files=test["files"],
            patch=str(original),
            patch_sha256=digest(original),
            validation=test["validation"],
        ),
    )
    failed = failure == "replay_execution_failed"
    execution = dict(status="execution_error" if failed else "ok", returncode=int(failed))
    write_json(output / "replay/execution/execution.json", execution)
    replay = dict(execution=execution, patch=None)
    if not failed:
        work = output / "replay/work"
        patch = work / "retry.safetensors"
        write_json(work / "_submission.json", dict(patch=patch.name))
        if failure == "invalid_replay_patch":
            patch.write_bytes(b"invalid")
        else:
            value = 2 if failure == "replay_weights_differ" else 1
            save_file({"w": np.array([value], dtype=np.float32)}, patch, metadata={"order": "different"})
        replay.update(patch=str(patch), patch_sha256=digest(patch))
    write_json(output / "replay.json", replay)
    grade.update(test=1, patch_sha256=digest(original))
    if failure:
        grade.update(replayed=False, reason=failure)
    else:
        grade.update(empty_patch=False, **_score(output, case, digest(original), grades()))


def _attempt(root, reg, case, name, policy, *, assisted=False, paid=0, seed=501, failure=None):
    folder = root / "jobs" / ("frozen" if name == "base" else "compare") / name
    directory, output = folder / "session", folder / "grade"
    meta = dict(
        state=fingerprint({"case": fingerprint(case), "study": fingerprint(reg), "start": 0}),
        case_sha256=fingerprint(case),
        split="development",
        actor="student",
        policy=policy,
        capture=False,
        start_turn=0,
        prefix_seed=None,
        assisted=False,
        arm_seed=501,
        deadline=reg["epoch"] + 7200,
        max_turns=12,
        wall_seconds=7200,
    )
    prompt = [4, 5]
    write_json(directory / "turn-000/prompt-tokens.json", prompt)
    turn = dict(
        prompt_tokens_sha256=fingerprint(prompt),
        actions=[{"action": "write"}],
        observations=[dict(status="saved", path="test.py")],
    )
    call = dict(
        learning=dict(policy=policy, capture=False),
        paid_usd=paid,
        recorded_generation_tokens=1,
        sampling_seed=ev.flow.turn_sampling_seed(seed, 0),
    )
    if assisted:
        call["teacher"] = {"provider": "scripted"}
    tests, selected = [{"valid": False}], None
    if name == "correction":
        snapshot = directory / "snapshot"
        snapshot.mkdir()
        (snapshot / "test.py").write_text("pass")
        patch = directory / "patch.safetensors"
        save_file({"w": np.array([1.0], dtype=np.float32)}, patch)
        tests.append(
            dict(
                valid=True,
                strategy="test.py",
                files=ev.flow.tree_identity(snapshot),
                validation=validate_patch(Path(case["directory"]) / "bundle", patch),
                snapshot=str(snapshot),
                patch=str(patch),
                patch_sha256=digest(patch),
            )
        )
        selected = ev.flow.select_test(tests, 1)
    session = dict(
        learning=meta,
        private_sha256="case",
        sources=reg["sources"],
        screen_qualification_sha256="qualification",
        config_sha256=digest(root / "config.json"),
        model_manifest_sha256=policy["base"],
        turns=[turn],
        generations=[call],
        tests=tests,
        commands=[
            dict(status="ok"),
            dict(status="ok", script={"path": "test.py"}),
            dict(status="error", script={"path": "test.py"}),
        ],
        selection=selected,
        interruptions=[],
        wall_seconds=2,
        seed=1,
        phase="finished" if selected else "stopped",
        termination="model_finish" if selected else "model_stop",
    )
    write_json(directory / "session.json", session)
    grade = dict(
        assessment._attribution(session),
        case_id=case["id"],
        case_sha256=fingerprint(case),
        panel_sha256=case["panel_sha256"],
        qualification_sha256="qualification",
        session_sha256=digest(directory / "session.json"),
        model_sha256=policy["base"],
        sources_sha256=fingerprint(reg["sources"]),
        config_sha256=session["config_sha256"],
        first_prompt_sha256=fingerprint(prompt),
        termination=session["termination"],
        turns=1,
        output_tokens=1,
        tests=len(tests),
        submitted=bool(selected),
        replayed=bool(selected),
        status="failed",
        success=False,
        eligible_for_rl=False,
        paid_usd=0,
        paid_eur=0,
        reward=None,
        assessment_seconds=1,
        investigation_seconds=2,
        seed=1,
        **{k: case[k] for k in ("kind", "lineage", "mechanism", "family", "split")},
    )
    if selected:
        _submission(output, tests[1], grade, case, failure)
    write_json(output / "assessment.json", grade)
    result = dict(directory=str(directory), grade=grade, grade_sha256=digest(output / "assessment.json"))
    journal.completed(folder, fingerprint([meta, None, False]), lambda: result)
    return grade
