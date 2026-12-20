"""Shared expansion lessons test data and builders."""

from zipfile import ZipFile, ZipInfo

from quiblet.cases import digest, read_json, write_json
from quiblet.supervision import fingerprint
from tools import expansion_lessons as lessons

EARLIER = [
    {"action": "write", "path": "a.py", "content": "pass"},
    {"action": "test", "strategy": "a.py"},
    {"action": "write", "path": "b.py", "content": "pass"},
    {"action": "test", "strategy": "b.py"},
    {"action": "finish", "test": 0},
    {"action": "stop", "reason": "Invalid test"},
]

FIRST = EARLIER[:2] + EARLIER[-2:]


def _entry(root, key):
    path = root / key
    panel = path / "panel.json"
    write_json(panel, {"rows": [dict(id=key, family=key, prompt=key)]})
    return dict(id=key, split="train", directory=str(path), panel=str(panel), panel_sha256=digest(panel))


class _Tokens:
    encode = staticmethod(lambda text, **kw: list(text.encode()))
    decode = staticmethod(lambda ids, **kw: bytes(ids).decode())


def _example(protocol, answer, tokenizer):
    labels = tokenizer.encode(answer + "<|im_end|>")
    prefix = tokenizer.encode("\n</think>\n\n")
    return dict(
        prompt=protocol["prompt"], tokens=prefix + labels, mask=[False] * len(prefix) + [True] * len(labels)
    )


def build_collect(tmp_path, monkeypatch):
    model = tmp_path / "model"
    write_json(model / "quiblet-manifest.json", {})
    write_json(
        model / "config.json",
        {
            "text_config": dict(
                vocab_size=256, hidden_size=32, intermediate_size=64, max_position_embeddings=65536
            )
        },
    )
    monkeypatch.setattr(lessons.investigator, "BONSAI_DIRECTORY", model)
    monkeypatch.setattr(lessons.investigator, "verify_model", lambda *args: None)
    monkeypatch.setattr(lessons.cases, "validate_plan", lambda registry: registry)
    monkeypatch.setattr(lessons.plan, "validate_plan", lessons.cases.validate_plan)
    monkeypatch.setattr(lessons.cases, "_private", lambda c: {"weight_identities": ["base", c["id"]]})
    monkeypatch.setattr(lessons.cases, "_causal_parts", lambda *args: {})
    monkeypatch.setattr(lessons.cases, "_rendered_keys", lambda *args: ())
    batches = lessons.lesson_export.batches
    monkeypatch.setattr(batches, "tokenizer_for", lambda _: _Tokens())
    monkeypatch.setattr(batches, "verify_session", lambda p: read_json(p / "session.json"))
    # In-memory demonstrations have no target measurements. Real grades are covered separately.
    monkeypatch.setattr(batches, "_verify_assessment", lambda *_: None)
    monkeypatch.setattr(batches, "teacher_example", _example)
    monkeypatch.setattr(lessons.branches, "seal", lambda p: read_json(p / "snapshot.json"))

    def run(key, actions=EARLIER, fault=None, *, alter_correction=None):
        entry = _entry(tmp_path, key)
        output = tmp_path / ("lesson-" + key)

        def dispatch(queue, job, directory):
            session = directory / "attempt/session"
            if job["kind"] == "prefix":
                if fault == "skipped":
                    return {"skipped": "stopped"}
                assert job["policy"] == "base" and job["turns"] == 4 and job["seed"] == 41
                turns = [dict(actions=[{"action": "read"}], exchange=dict(id=i)) for i in range(4)]
                if fault == "test":
                    turns[-1]["actions"][0]["action"] = "test"
                write_json(
                    session / "session.json",
                    dict(
                        tests=[],
                        generations=[dict(status="response_ready")] * 4,
                        learning=dict(policy=queue.base),
                        turns=turns,
                    ),
                )
                for name in ("workspace", "artifacts", "public-scores"):
                    (session / name).mkdir()
                snapshot = dict(
                    directory=str(session),
                    turns=4,
                    prefix_seed=41,
                    case_sha256=fingerprint(entry),
                    **lessons.branches.mutable_state(session),
                )
                write_json(session / "snapshot.json", snapshot)
                return {"snapshot": snapshot}

            assert job["kind"] == "teach" and job["teacher"] == dict(provider="scripted", actions=actions)
            correction = "prefix" in job
            start = 4 if correction else 0
            snapshot = queue.results["opening"]["snapshot"]
            state = fingerprint(snapshot) if correction else "initial"
            meta = dict(
                actor="teacher",
                split="train",
                case_sha256=fingerprint(entry),
                start_turn=start,
                state=state,
                policy=queue.base,
            )
            record = dict(
                phase="finished",
                commands=[],
                tests=[],
                interruptions=[],
                pending=None,
                learning=meta,
                turns=[],
                generations=[],
                selection=dict(test=0, patch_sha256="a.py"),
            )
            if correction:
                record["branch_origin"] = {k: snapshot[k] for k in ("directory", "turns", "session_sha256")}
                opening = read_json(queue.root / "jobs/opening/attempt/session/session.json")
                record.update(turns=opening["turns"], generations=opening["generations"])
            for i, action in enumerate(actions[:-1]):
                t = start + i
                step = session / str(t)
                config = queue.plan["config"]
                protocol = dict(prompt=[t, start], config=config, tools=lessons.team_tools(config=config))
                answer = lessons.native_answer(action, protocol["tools"])
                row = _example(protocol, answer, _Tokens())
                write_json(step / "protocol.json", protocol)
                write_json(step / "prompt-tokens.json", row["prompt"])
                write_json(step / "response-tokens.json", row["tokens"])
                script = "wrong" if fault == "script" else fingerprint(job["teacher"])
                call = dict(
                    final_response=answer,
                    status="response_ready",
                    finish_reason="stop",
                    teacher=dict(script_sha256=script, index=i),
                )
                write_json(step / "generation.json", call)
                record["generations"].append(call)
                record["turns"].append(
                    dict(
                        turn=t,
                        generation_sha256=digest(step / "generation.json"),
                        protocol_sha256=digest(step / "protocol.json"),
                        context=dict(retained_exchange_ids=list(range(t))),
                        protocol=str(step / "protocol.json"),
                        generation=str(step / "generation.json"),
                        actions=[action],
                        observations=[dict(valid=True)],
                    )
                )
                if action["action"] == "test":
                    record["tests"].append(
                        dict(
                            strategy=action["strategy"],
                            patch_sha256=action["strategy"],
                            valid=True,
                            execution=dict(status="ok"),
                            development=dict(scores={}),
                        )
                    )
            archive = session / "source.zip"
            with ZipFile(archive, "x") as source:
                source.writestr(ZipInfo("quiblet/example.py"), "pass\n")
            record["source_archive_sha256"] = digest(archive)
            grade = dict(
                **meta,
                case_id=key,
                panel_sha256=entry["panel_sha256"],
                assisted=True,
                replayed=True,
                submitted=True,
                eligible_for_rl=False,
                status="graded",
                success=fault != "failed",
                test=0,
                patch_sha256="a.py",
                checks={},
                objective={},
                turns=len(record["turns"]),
                policy_sha256=queue.base["sha256"],
            )
            if correction and alter_correction:
                alter_correction(record, grade)
            write_json(session / "session.json", record)
            grade["session_sha256"] = digest(session / "session.json")
            path = session.parent / "grade/assessment.json"
            write_json(path, grade)
            return dict(directory=str(session), grade=grade, grade_sha256=digest(path))

        monkeypatch.setattr(lessons.study.Study, "dispatch", dispatch)
        summary = lessons.teach(entry, output, actions, 41)
        assert read_json(output / "matched/summary.json") == summary
        return entry, output / "study"

    return run
