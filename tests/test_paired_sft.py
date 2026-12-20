"""Cross-study exports must be valid worker input without regenerating any teacher."""

import json
from types import SimpleNamespace

import pytest

from quiblet.cases import digest, read_json, write_json
from quiblet.learning import plan, study
from quiblet.supervision import fingerprint
from tools.paired_sft import prepare


def test_identical_to_first_study_step(tmp_path, monkeypatch):
    cfg = {"learning_offline": True}
    spec = dict(config=cfg, settings=plan.DEFAULTS, model=str(tmp_path))
    base = dict(adapter=None, sha256="frozen", base="frozen", rank=8)
    rows = [dict(case="hash", weight=1.0, mask=[True])]
    expected = prepare.worker_job(spec, base, rows)
    assert expected == dict(
        mode="sft",
        model=str(tmp_path),
        policy=base,
        reference=None,
        config=cfg,
        optimizer=None,
        divisor=1,
        items=rows,
        settings=dict(plan.DEFAULTS, lr=plan.DEFAULTS["sft_lr"]),
    )

    # Intercept just before the existing controller would start a process.
    def intercept(*args, **kwargs):
        assert read_json(tmp_path / "update/job.json") == expected
        raise InterruptedError("Preflight only")

    monkeypatch.setattr(study.flow, "controlled_process", intercept)
    controller = SimpleNamespace(guard=lambda: None, control=None, plan=spec)

    args = (controller, tmp_path, "sft", {"policy": base}, rows)
    with pytest.raises(InterruptedError, match="Preflight only"):
        study.Study.update(*args)
    path = tmp_path / "update/job.json"
    original = json.dumps(expected, sort_keys=True)
    path.write_text(original)
    with pytest.raises(InterruptedError, match="Preflight only"):
        study.Study.update(*args)
    assert path.read_text() == original
    write_json(path, dict(expected, items=[dict(rows[0], mask=[1])]))
    with pytest.raises(ValueError, match="changed"):
        study.Study.update(*args)
    for altered in (dict(base, adapter="trained"), dict(base, sha256="different"), dict(base, rank=16)):
        with pytest.raises(ValueError):
            prepare.worker_job(spec, altered, rows)
    with pytest.raises(ValueError):
        prepare.worker_job(dict(spec, settings=dict(plan.DEFAULTS, epochs=3)), base, rows)


def _example(tmp_path, arm, **changes):
    offset = 4 if arm == "correction" else 0
    row = dict(
        case="hash",
        turn=offset,
        prompt=[2, 3],
        assessment="teacher",
        tokens=[1, 2, 3, 4],
        mask=[False] * 3 + [True],
        weight=1.0,
    )
    row.update(changes)
    f = tmp_path / (arm + ".jsonl")
    f.write_text(json.dumps(row) + "\n")
    receipt = dict(
        sha256=digest(f),
        lessons=[dict(case="one", assessment="teacher", start_turn=offset, decisions=1)],
        decisions=1,
        labels=1,
    )
    summary = {
        arm: receipt,
        "pairs": {"one": {"case_sha256": "hash"}},
        "targets_sha256": fingerprint([("hash", row["tokens"], row["mask"], row["weight"])]),
    }
    return row, summary


@pytest.mark.parametrize("arm", ["clean", "correction"])
def test_accept_intact_and_reject_changed_bytes(tmp_path, arm):
    row, summary = _example(tmp_path, arm)
    cfg = dict(team=dict(max_prompt_tokens=2), device_context_tokens=6)
    assert prepare._batch(tmp_path, summary, arm, cfg, 10) == [row]
    (tmp_path / (arm + ".jsonl")).write_text("[]")
    with pytest.raises(ValueError, match="Changed input"):
        prepare._batch(tmp_path, summary, arm, cfg, 10)


@pytest.mark.parametrize(
    "change",
    [
        dict(turn=0),
        dict(case="development"),
        dict(weight=0.5),
        dict(assessment="other"),
        dict(prompt=[1, 2, 3]),
        dict(prompt=[]),
        dict(tokens=[1, 2, 3, 10]),
        dict(mask=[0, 0, 0, 1]),
        dict(tokens=[1, 2, 3, 4, 5], mask=[False] * 3 + [True] * 2),
        dict(mask=[True, False, False, False]),
    ],
)
def test_reject_inconsistent_receipts_even_with_matching_hash(tmp_path, change):
    _, summary = _example(tmp_path, "correction", **change)
    with pytest.raises(ValueError):
        prepare._batch(
            tmp_path, summary, "correction", dict(team=dict(max_prompt_tokens=2), device_context_tokens=6), 10
        )
