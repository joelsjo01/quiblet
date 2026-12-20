"""Check fresh natural cases without a model cache, network, GPU, or executed answers."""

import re
import unicodedata
from collections import Counter

import pytest

from quiblet.supervision import fingerprint
from tools import content_grade, diverse_sources as sources, diverse_tasks as tasks


def _answer(expected):
    if "pair" in expected:
        return ", ".join(expected["pair"])
    if "choice" in expected:
        return expected["choice"]
    if "equation" in expected:
        return str(expected["result"])
    return str(next(iter(expected.values())))


def test_all_catalog_questions_are_distinct_and_gradable():
    assert set(tasks.PILOTS) == set(sources.LABELS)
    seen = set()
    for slug, names in tasks.PILOTS.items():
        for name in names:
            for index in range(504):
                prompt, expected = tasks.example(slug, name, index)
                key = " ".join(unicodedata.normalize("NFC", prompt).casefold().split())
                assert key and key not in seen
                seen.add(key)
                assert content_grade.grade(expected, _answer(expected))["correct"]
                assert not content_grade.grade(expected, "unrelated")["correct"]
            for bad in (-1, 504, False, 4.0):
                with pytest.raises(ValueError):
                    tasks.example(slug, name, bad)
    with pytest.raises(ValueError):
        tasks.example("enjp", "inbox", 0)


def test_translation_support_and_independent_phrasing():
    seen = set()
    for slug in ("enjp", "shisa"):
        for task, lexicon in (("places", tasks._PLACES), ("countries", tasks._COUNTRIES)):
            for i in range(504):
                prompt, expected = tasks.example(slug, task, i)
                _, user = sources.liquid._messages(prompt)
                alternate = 216 <= i < 408 or 432 <= i < 456 or i >= 480
                a, b = user["content"].split("と" if alternate else "、")
                assert a != b and frozenset((a, b)) not in seen
                seen.add(frozenset((a, b)))
                assert expected == {"pair": [lexicon[a], lexicon[b]]}
                assert not content_grade.grade(expected, f"{lexicon[b]}, {lexicon[a]}")["correct"]


def test_addition_payloads_are_disjoint_and_discovery_is_unchanged():
    discovery = [tasks.example("enjp", "addition", i) for i in [*range(24), *range(456, 504)]]
    assert fingerprint(discovery) == "6a04df4288178137399ae5f182244eaee6b6191fbd24acb6ed5aa8d1e72c9adb"
    seen = set()
    for slug, names in tasks.PILOTS.items():
        if "addition" not in names:
            continue
        for i in range(504):
            prompt, expected = tasks.example(slug, "addition", i)
            a, op, b = expected["equation"]
            assert f"{a} + {b}" in prompt and op == "+" and expected["result"] == a + b
            if slug == "enjp" and 24 <= i < 456:
                assert b >= 10
            key = tuple(sorted((a, b)))
            assert key not in seen
            seen.add(key)


def test_judgments_match_the_arithmetic_and_are_balanced():
    for slug in ("emotion", "retention"):
        for task in ("review", "operands", "records"):
            labels = Counter()
            for i in range(504):
                prompt, expected = tasks.example(slug, task, i)
                messages = sources._judge_messages(prompt)
                assert [m["role"] for m in messages] == ["user", "assistant", "user"]
                query, solution, review = [m["content"] for m in messages]
                assert "yes or no" in review
                if task == "records":
                    correct = re.findall(r"\d+", query) == [solution]
                else:
                    a, op, b = re.search(r"(\d+) ([-+]) (\d+)", query).groups()
                    x, y = re.findall(r"= (\d+)", solution)
                    (used,) = re.findall(r" ([-+]) ", solution)
                    requested = int(a) + int(op + b)
                    supplied = int(x) + int(used + y)
                    correct = requested == supplied
                assert expected["choice"] == ("yes" if correct else "no")
                labels[i // 24, correct] += 1
            assert len(labels) == 42 and set(labels.values()) == {12}


def test_label_balance_and_fresh_descriptions():
    for slug, task in (("mail", "inbox"), ("emotion", "feelings"), ("retention", "explicit")):
        labels, texts = Counter(), set()
        for i in range(504):
            prompt, expected = tasks.example(slug, task, i)
            text = prompt.split("Subject: " if task == "inbox" else "[User]\n", 1)[1]
            assert text not in texts
            texts.add(text)
            labels[i // 24, expected["choice"]] += 1
            if task == "explicit":
                assert expected["choice"] in text
        assert len(labels) == 8 * 21 and set(labels.values()) == {3}


def test_review_distractor_domains_do_not_predict_the_label():
    queries = set()
    for slug in ("emotion", "retention"):
        for task in ("script", "explanation", "relevance"):
            counts = Counter()
            for i in range(504):
                prompt, expected = tasks.example(slug, task, i)
                query, response, _ = [m["content"] for m in sources._judge_messages(prompt)]
                assert query not in queries
                queries.add(query)
                a, b = map(int, re.findall(r"\d+", query))
                requested = "area" in query
                supplied = "area" in response
                if task == "script":
                    assert re.findall(r"\d+", response) == [str(a), str(b)]
                    assert ("*" in response) == supplied
                else:
                    assert int(re.findall(r"\d+", response)[-1]) == (a * b if supplied else a + b)
                assert (expected["choice"] == "yes") == (requested == supplied)
                counts[i // 24, requested, supplied] += 1
            assert len(counts) == 4 * 21 and set(counts.values()) == {6}


def test_guard_values_are_disjoint_across_lfm2_targets():
    for task in ("percent", "post", "quantity", "clock", "distance"):
        seen = set()
        for slug in ("enjp", "shisa", "translate-cross"):
            for i in range(504):
                prompt, answer = tasks.guard(slug, task, i)
                _, user = sources.liquid._messages(prompt)
                value = user["content"]
                assert value not in seen
                seen.add(value)
                assert answer == {"text": value.replace("円", " yen")}
        with pytest.raises(ValueError):
            tasks.guard("mail", task, 1)
