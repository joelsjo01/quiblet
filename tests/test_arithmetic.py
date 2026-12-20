"""Public arithmetic discovery must isolate operands, prompts and grading."""

import json
import operator
from collections import Counter

import pytest

from tools import arithmetic, arithmetic_screen as runner


def test_disjoint_families_signed_balance_and_format_pairs(tmp_path, monkeypatch):
    monkeypatch.setattr(arithmetic, "PUBLISHED", {"train": 1, "test": 1})
    for split, a, b in (("train", 157, 986), ("test", 986, 157)):
        path = tmp_path / f"{split}.jsonl"
        path.write_text(json.dumps({"a": a, "b": b, "answer": a * b}) + "\n")
    blocked = arithmetic.exclusions(tmp_path)
    assert (157, 986) in blocked
    rows = list(arithmetic.questions(blocked))
    assert rows == list(arithmetic.questions(blocked))
    assert len({r["id"] for r in rows}) == len(rows) == 1024
    operators = {"+": operator.add, "-": operator.sub, "*": operator.mul}
    pairs = set()
    for box, direct in zip(rows[::2], rows[1::2], strict=True):
        assert box["family"] == direct["family"]
        assert box["expression"] == direct["expression"]
        assert box["task"] == direct["task"]
        assert (box["style"], direct["style"]) == ("boxed", "direct")
        left, op, right = box["expression"].split()
        a, b = int(left), int(right)
        key = tuple(sorted((a, b)))
        assert key not in blocked and key not in pairs
        pairs.add(key)
        assert box["expected"] == direct["expected"] == operators[op](a, b)
    assert Counter(row["task"] for row in rows) == dict.fromkeys(arithmetic.TASKS, 256)
    assert sum(r["expected"] < 0 for r in rows[::2]) == 64


def test_public_source_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(arithmetic, "PUBLISHED", {"train": 1})
    path = tmp_path / "train.jsonl"
    path.write_text("")
    with pytest.raises(ValueError, match="size"):
        arithmetic.exclusions(tmp_path)
    path.write_text('{"a":120, "b":200, "answer":3000}\n')
    with pytest.raises(ValueError, match="operand"):
        arithmetic.exclusions(tmp_path)


@pytest.mark.parametrize(
    "text,boxed,direct,sensitivity",
    [
        (r"Work. \boxed{ -123 }", True, False, True),
        ("  -123\n", False, True, False),
        (r"\boxed{-123} as requested in \boxed{}", False, False, True),
        (r"\boxed{} \boxed{-123}", False, False, True),
        (r"\boxed{123} \boxed{-123}", False, False, True),
        (r"\boxed{-123} \boxed{123}", False, False, False),
        (r"\boxed{-123.0}", False, False, False),
        (r"\boxed{-123} \boxed{", False, False, True),
        ("The answer is -123", False, False, False),
        ("-123 and 1", False, False, False),
    ],
)
def test_separate_math_format_and_finish(text, boxed, direct, sensitivity):
    for style, expected in (("boxed", boxed), ("direct", direct)):
        row = dict(style=style, expected=-123)
        score = arithmetic.grade(row, dict(answer=text, finish="stop"))
        assert score["correct"] is expected
        assert score["either_format"] is (boxed or direct)
        assert score["last_box_matches"] is sensitivity
        capped = arithmetic.grade(row, dict(answer=text, finish="length"))
        assert capped["truncated"] and not capped["correct"] and not capped["either_format"]


def test_transition_reasons_keep_wrong_integer_separate_from_format_and_cutoff():
    row = dict(task="subtract", style="direct", expected=-3)

    def grade(text, finish="stop"):
        return arithmetic.grade(row, dict(answer=text, finish=finish))

    success = grade("-3")
    failures = [grade("3"), grade(r"\boxed{-3}"), grade("-3", "length")]
    report = arithmetic.summarize(
        [(row, success, failure) for failure in failures] + [(row, grade("0"), success)]
    )["subtract/direct"]
    assert report["correct"] == dict(original=3, updated=1, gains=1, losses=3)
    assert report["loss_reasons"] == dict(invalid_format=1, truncated=1, wrong_integer=1)
    assert report["gain_reasons"] == dict(invalid_format=0, truncated=0, wrong_integer=1)
    assert report["either_format"]["losses"] == 2


class Encoder:
    def __init__(self, shift=0):
        self.shift = shift

    def encode(self, text, **kwargs):
        return [ord(c) + self.shift for c in text]

    def apply_chat_template(self, messages, *, tokenize, enable_thinking=True, **kwargs):
        text = messages[-1]["content"] + "<think>\n" + ("" if enable_thinking else "\n</think>\n\n")
        return self.encode(text) if tokenize else text


def test_render_and_public_boundary(tmp_path):
    pair = [Encoder(), Encoder()]
    msg = [{"role": "user", "content": "Q"}]
    old = pair[0].apply_chat_template(msg, tokenize=True)
    with pytest.raises(ValueError, match="Catalog prompt"):
        runner._render(pair, msg, "date", old=old[:-1])
    with pytest.raises(ValueError, match="Mismatched"):
        runner._render([pair[0], Encoder(1)], msg, "date")
    groups = {
        "fit": [dict(id="p", split="development", tokens=old, pack="x")],
        "verify": [],
        "heldout": [{"id": "reserved"}],
    }
    manifest = {"profile": {"packs": {"x": {"path": str(tmp_path)}}, "template_date": "date"}}
    (tmp_path / "inputs.jsonl").write_text('{"id":"reserved"}\n{"id":"p","prompt":"Q"}\n')
    result = runner._public_groups(manifest, groups, pair)
    assert set(result) == {"fit", "verify"}
    assert result["fit"][0]["tokens"] == runner._render(pair, msg, "date") != old
    groups["fit"][0]["split"] = "heldout"
    with pytest.raises(ValueError, match="assignment"):
        runner._public_groups(manifest, groups, pair)


def test_one_shot_registration_rechecks_inputs(tmp_path, monkeypatch):
    plan = {"catalog": str(tmp_path), "public": {}, "manifest": {}}
    monkeypatch.setattr(runner, "prepare", lambda path: plan)
    output = tmp_path / "out"
    checksum = runner.register(output, tmp_path)
    with pytest.raises(ValueError, match="digest"):
        runner.execute(output, "x")
    plan["seed"] = 2
    with pytest.raises(ValueError, match="changed"):
        runner.execute(output, checksum)
    assert not (output / "started.json").exists()
    del plan["seed"]
    monkeypatch.setattr(runner, "_measure", lambda folder, plan: {"results": {}})

    def drift(*args):
        plan["seed"] = 3
        return {"tasks": {}}

    monkeypatch.setattr(runner.screen, "census", drift)
    with pytest.raises(ValueError, match="changed"):
        runner.execute(output, checksum)
    assert not (output / "result.json").exists()
    with pytest.raises(FileExistsError):
        runner.execute(output, checksum)
