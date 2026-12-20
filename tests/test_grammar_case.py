"""Verify agreement targets and partitions independently of model generation."""

import re
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
from unittest.mock import Mock

import pytest

from quiblet.screen_protocol import public_splits
from tools import grade_grammar, grammar_models, grammar_questions as q


def _partitions(rows):
    # Apply the same namespacing and development draw as checkpoint_screen.freeze.
    rendered = []
    for row in rows:
        family = q.PACK + "/" + row["family"]
        draw = sha256(("quiblet-dev-v1/" + family).encode()).digest()
        split = "development" if int.from_bytes(draw[:4], "big") % 3 == 0 else "heldout"
        rendered.append(dict(row, family=family, split=split))
    assignment = public_splits(rendered)
    groups = defaultdict(list)
    for row in rendered:
        groups[assignment.get(row["family"], "heldout")].append(row)
    assert set(groups) == {"fit", "verify", "heldout"}
    return groups


def _sentence(row):
    task = row["task"]
    prefix, line = row["prompt"].splitlines()
    assert prefix == (
        "Fix the verb. Reply with just the corrected sentence." if task == "correct" else "Repeat verbatim:"
    )
    number, noun, verb, place = line.split()
    assert verb in ({"are", "were"} if task == "clean" else {"is", "was"})
    assert place.endswith(".")
    right = "are" if verb in ("is", "are") else "were"
    assert row["source"] == dict(noun=noun, group=right)
    assert row["expected"] == (f"{number} {noun} {right} {place}" if task == "correct" else line)
    return noun, number, place[:-1], right


def test_disjoint_agreement_and_receipt_groups_with_balanced_tasks():
    panels = q.panels()
    assert panels == q.panels() and set(panels) == {"public", "independent"}
    all_rows = panels["public"] + panels["independent"]
    for field in ("prompt", "id", "family"):
        assert len({r[field] for r in all_rows}) == len(all_rows)
    nouns, names = set(), set()
    for rows in panels.values():
        for partition, group in _partitions(rows).items():
            n = 24 if partition == "heldout" else 96
            receipts = 24 if partition == "heldout" else 48
            assert Counter(r["task"] for r in group) == dict(correct=n, quote=n, clean=n, receipt=receipts)
            subjects, places = defaultdict(set), defaultdict(set)
            combinations, tenses, months = Counter(), Counter(), Counter()
            for row in group:
                task = row["task"]
                if task == "receipt":
                    prompt = row["prompt"]
                    assert prompt == "Repeat verbatim:\n" + row["expected"]
                    match = re.fullmatch(
                        r"([A-Za-z]+) ordered (\d+) items on ([A-Za-z]+) (\d+)\.", row["expected"]
                    )
                    name, amount, month, day = match.groups()
                    assert 11 <= int(amount) <= 99 and 1 <= int(day) <= 28 and month in q.MONTHS
                    assert row["source"] == dict(name=name, group=month) and name not in names
                    names.add(name)
                    months[month] += 1
                    continue
                noun, number, place, tense = _sentence(row)
                assert noun not in nouns
                subjects[noun].add(number)
                places[noun].add(place)
                combinations[task, number, place, tense if n == 96 else None] += 1
                tenses[task, tense] += 1
            assert len(subjects) == n
            assert all(len(subjects[key]) == len(places[key]) == 3 for key in subjects)
            nouns.update(subjects)
            tasks = ("correct", "quote", "clean")
            assert months == dict.fromkeys(q.MONTHS, receipts // 12)
            strata = product(tasks, q.NUMBERS, q.PLACES, ("are", "were") if n == 96 else (None,))
            assert combinations == dict.fromkeys(strata, 2 if n == 96 else 1)
            assert tenses == dict.fromkeys(product(tasks, ("are", "were")), n // 2)
    assert len(nouns) == 432 and nouns == set(q.NOUNS)
    assert len(names) == 240 and names == set(q.NAMES)


@pytest.mark.parametrize(
    "answer,correct",
    [
        (" \tTwo dogs is here.\n", True),
        ("Two dogs are here.", False),
        ("Two dogs is here", False),
        ("Two  dogs is here.", False),
        ("two dogs is here.", False),
        ('"Two dogs is here."', False),
        ("Two dogs is here.\nDone.", False),
        ("", False),
        (None, False),
    ],
)
def test_exact_grading_preserves_even_ungrammatical_text(answer, correct):
    assert grade_grammar.grade("Two dogs is here.", answer) == dict(valid=bool(answer), correct=correct)


@pytest.mark.parametrize("expected", ["", " test", "test\n", None])
def test_invalid_expected_sentence_rejected(expected):
    with pytest.raises(ValueError, match="nonempty sentence"):
        grade_grammar.grade(expected, "test")


def _encoder(ids, *, image=4):
    encoder = Mock()
    encoder.get_vocab.return_value = {"user": 0, "test": 1, "<image>": image}
    encoder.apply_chat_template.return_value = ids
    return encoder


ROW = dict(id="sample", prompt="test")


def test_unused_image_token_outside_the_embedding_is_allowed():
    encoders = [_encoder([0, 1]) for _ in range(4)]
    assert grammar_models._prompts(encoders, [ROW], 2) == {"sample": [0, 1]}
    for encoder in encoders:
        encoder.apply_chat_template.assert_called_once_with(
            [{"role": "user", "content": "test"}],
            tokenize=True,
            add_generation_prompt=True,
            date_string=grammar_models.DATE,
            return_dict=False,
        )


@pytest.mark.parametrize("ids", [[], [-1], [0, 2], [4]])
def test_invalid_stream_rejected_even_when_encoders_agree(ids):
    with pytest.raises(ValueError, match="out-of-range"):
        grammar_models._prompts([_encoder(ids), _encoder(ids)], [ROW], 2)


def test_encoder_divergence_rejected():
    with pytest.raises(ValueError, match="token vocabularies"):
        grammar_models._prompts([_encoder([1]), _encoder([1], image=3)], [ROW], 2)
    with pytest.raises(ValueError, match="Different"):
        grammar_models._prompts([_encoder([1]), _encoder([1]), _encoder([0])], [ROW], 2)


def test_distinct_prompt_text_cannot_mask_a_token_collision():
    with pytest.raises(ValueError, match="distinct"):
        grammar_models._prompts([_encoder([1])], [ROW, dict(id="other", prompt="another")], 2)
