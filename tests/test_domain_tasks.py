"""Reconstruct domain probe outputs from public input fields."""

import hashlib
import json
import random
import re
from collections import Counter

import pytest

from tools import domain_tasks as tasks


def _pairs(name, count=504):
    task = tasks.TASKS[name]
    rng, copy = random.Random(147), random.Random(147)
    rows = [task(rng, index) for index in range(count)]
    assert rows == [task(copy, index) for index in range(count)]
    assert len({prompt for prompt, _ in rows}) == count
    for bad in (-1, count, 3.5, True):
        with pytest.raises(ValueError):
            task(rng, bad)
    return rows


def test_query_projection_predicate_and_exact_output():
    rows = _pairs("sql")
    operations = {
        "How many": "COUNT(*)",
        "List": "name",
        "average": "AVG",
        "total": "SUM",
        "highest": "MAX",
        "lowest": "MIN",
    }
    relations = {"less than": "<", "equal to": "=", "greater than": ">"}
    counts = Counter()
    thresholds = set()
    for prompt, expected in rows:
        table, field, cond = re.search(
            r"CREATE TABLE (\w+) \(name TEXT, (\w+) INTEGER, (\w+) INTEGER\);", prompt
        ).groups()
        ask = prompt.split("Question: ")[1].removesuffix("?</question>")
        assert table in ask.split() and cond in ask.split() and field != cond
        (op,) = [value for key, value in operations.items() if key in ask]
        (rel,) = [value for key, value in relations.items() if key in ask]
        threshold = ask.split()[-1]
        assert threshold.isdigit() and threshold not in thresholds
        thresholds.add(threshold)
        counts[op] += 1
        if op not in ("name", "COUNT(*)"):
            assert field in ask.split()
            op += f"({field})"
        assert expected == f"SELECT {op} FROM {table} WHERE {cond} {rel} {threshold};"
    assert set(counts.values()) == {84}


def _command(request):
    if m := re.fullmatch(r"turn (on|off) the (.+) lights", request):
        return "toggle_lights", dict(room=m[2].replace(" ", "_"), state=m[1])
    if m := re.fullmatch(r"set the thermostat to (\d+) in (heat|cool|auto) mode", request):
        assert 60 <= int(m[1]) <= 80
        return "set_thermostat", dict(temperature=int(m[1]), mode=m[2])
    if m := re.fullmatch(r"(lock|unlock) the (back|side|garage|front) door", request):
        return "lock_door", dict(door=m[2], state=m[1])
    if m := re.fullmatch(r"check the status of (all devices|lights|thermostat) in the (.+)", request):
        return "get_device_status", dict(room=m[2].replace(" ", "_"), device_type=m[1].split()[0])
    if m := re.fullmatch(r"activate the (movie night|morning|away|bedtime|party) scene", request):
        return "set_scene", dict(scene=m[1].replace(" ", "_"))
    if request.startswith(("book", "order", "write", "list")):
        return "intent_unclear", {"reason": "off_topic"}
    assert request.endswith(("blinds", "dishwasher", "fan", "television"))
    return "intent_unclear", {"reason": "unsupported_device"}


def test_home_revision_decisions_and_distinct_pairs():
    seen = set()
    counts = Counter()
    for i, (prompt, expected) in enumerate(_pairs("home", 1008)):
        text = prompt.split("User: ")[1]
        old, new = re.fullmatch(
            r"(.+)\. (?:Actually, instead|Correction, please|Cancel that and) (.+)\.", text
        ).groups()
        assert (old, new) not in seen
        seen.add((old, new))
        name, args = _command(new)
        assert name != _command(old.lower())[0]
        assert expected == {"name": name, "arguments": args}
        counts[i // 24, name] += 1
    assert len(counts) == 42 * 6 and set(counts.values()) == {4}


def test_banking_probes_without_network(monkeypatch):
    # Distinct text, one near-duplicate differing only in punctuation,
    # and additional close paraphrases per class. Test offline without a cache.
    def row(i):
        digest = hashlib.sha256(str(i).encode()).hexdigest()
        text = " ".join(digest[j : j + 5] for j in range(0, 40, 5))
        return dict(id=str(i), text=text, label=f"intent_{i % 77}")

    original = [row(i) for i in range(77 * 16)]
    rows = original + [dict(r, id="extra" + r["id"], text=r["text"] + "!") for r in original]
    rows += [dict(r, id="more" + r["id"], text="please " + r["text"]) for r in original]
    labels, selected = tasks._sample_bank(rows)
    assert (
        len(labels) == 77
        and len({text.removeprefix("please ").rstrip("!") for _, text, _ in selected}) == 1008
    )
    monkeypatch.setattr(tasks, "_bank", lambda: (labels, selected))
    for i, (prompt, label) in enumerate(_pairs("banking")):
        record, text = prompt.split("\nMessage: ")
        options = record.split("Labels: ")[1].split(", ")
        assert len(set(options)) == 12 and set(options) <= set(labels) and label in options
        assert selected[i][1:] == (text, label)
    for i, (prompt, ticket) in enumerate(_pairs("banking-copy")):
        _, line, body = prompt.splitlines()
        assert line == "Ticket ID: " + ticket and re.fullmatch(r"(BK|ID|REF)-\d{4}", ticket)
        assert body == "Message: " + selected[504 + i][1]


@pytest.mark.skipif(not tasks._BANK_FILE.exists(), reason="No cached Banking77")
def test_public_banking77_cache_matches_released_text_and_label():
    labels, selected = tasks._bank()
    raw = {row["id"]: row for row in map(json.loads, tasks._BANK_FILE.read_bytes().splitlines())}
    assert len(raw) == 3080 and len(labels) == 77 and len({key for key, _, _ in selected}) == 1008
    assert set(Counter(label for _, _, label in selected[:504]).values()) == {6, 7}
    for key, text, label in selected:
        assert raw[key]["text"].strip() == text and raw[key]["label"] == label
