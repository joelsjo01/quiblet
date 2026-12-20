"""Reconstruct the synthetic slots and check the released adapter identities."""

import random
import re
from collections import Counter

import pytest

from tools import slot_sources, slot_tasks


def _examples(slug):
    seen = set()
    for kind in (slug, slug + "-copy"):
        task = slot_tasks.TASKS[kind]
        rng = random.Random(351)
        replay = random.Random(351)
        for i in range(504):
            prompt, target = task(rng, i)
            assert task(replay, i) == (prompt, target)
            _, text = prompt.split("\n")
            assert text not in seen
            seen.add(text)
            yield kind, i, text, target
        for bad in (-1, 504, True):
            with pytest.raises(ValueError):
                task(rng, bad)


def test_voice_slots_and_date_controls_on_distinct_requests():
    counts = Counter()
    for kind, i, text, answer in _examples("massive"):
        date = re.search(r"((?:next )?\w+)$", text)[1]
        stem = text.removesuffix(" " + date).removesuffix(" on")
        if stem.startswith("wake me"):
            intent, key = "alarm_set", "time"
            value = re.fullmatch("wake me up at (\\w+ [ap]m)", stem)[1]
        elif stem.startswith("what "):
            intent, key = "weather_query", "place_name"
            value = re.fullmatch(r"what is the weather in (\w+)", stem)[1]
        else:
            intent, key = "calendar_set", "event_name"
            value = re.fullmatch(r"remind me about the (\w+)", stem)[1]
        if kind == "massive":
            assert answer == {
                "intent": intent,
                "slots": [{"type": key, "value": value}, {"type": "date", "value": date}],
            }
        else:
            assert answer == date
        counts[kind, i // 24, intent] += 1
    assert len(counts) == 2 * 21 * 3 and set(counts.values()) == {8}


def test_entities_follow_mention_order_and_people_are_unique():
    people, counts = set(), Counter()
    for kind, i, text, answer in _examples("fewnerd"):
        (city,) = [word for word in text.split() if word in slot_tasks._CITIES]
        names = [word for word in text.split() if word in slot_tasks._GIVEN + slot_tasks._FAMILY]
        assert len(names) == 2
        person = " ".join(names)
        assert person not in people
        people.add(person)
        if kind == "fewnerd":
            expected = [{"type": "person", "text": person}, {"type": "location", "text": city}]
            expected.sort(key=lambda t: text.index(t["text"]))
            assert answer == {"entities": expected}
            counts[i // 24, expected[0]["type"]] += 1
        else:
            assert answer == city
    assert len(counts) == 42 and set(counts.values()) == {12}


def test_pinned_adapters_are_distinct_with_common_non_thinking_template():
    reg = slot_sources.read_json(slot_sources.PINS)
    assert set(reg["sources"]) == set(reg["staged"]) == set(slot_sources.SLUGS)
    banking = slot_sources.domain._sources()["banking"]
    pins = [banking, *reg["sources"].values()]
    for name in ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json"):
        assert all(pin["files"][name] == banking["files"][name] for pin in pins)
    assert len({pin["files"]["adapter_model.safetensors"]["sha256"] for pin in pins}) == 3
    with pytest.raises(ValueError, match="specialist"):
        slot_sources.models("banking")
