"""Short tasks for three independent specialization probes.

The home tools follow https://huggingface.co/distil-labs/distil-home-assistant-qwen3
and SQL uses the schema/question format of distil-labs/distil-qwen3-0.6b-text2sql.
Both use fresh synthetic requests. These probes only compare strings and objects.
Banking uses a subset of PolyAI Banking77 (CC BY 4.0) from Mikan's public test
messages, re-prompted with candidate labels or a separate synthetic ticket.
https://huggingface.co/datasets/mikan-research/banking77-distill
"""

import json
import random
import re
from collections import defaultdict
from functools import cache
from itertools import product
from pathlib import Path

from tools import fetch_specialization as fetch

_BANK_URL = (
    "https://huggingface.co/datasets/mikan-research/banking77-distill/resolve/"
    "eb31c4c35e19b5085536ab0f83e0d58ffafd9715/banking77/golden.jsonl"
)
_BANK_FILE = Path(__file__).resolve().parents[1] / "data/cache/benchmarks/banking77-golden.jsonl"
_BANK_PIN = {"bytes": 371630, "sha256": "ce19588d1108c22081d11d4cb3dbc9d4985f93f6e4b7efd52fb403db745906ed"}
_SIZE = 504


def fetch_banking():
    """Fetch once explicitly. The task generators never access the network."""
    fetch.fetch_file(_BANK_FILE, _BANK_URL, _BANK_PIN)


def _check(index, limit=_SIZE):
    if type(index) is not int or not 0 <= index < limit:
        raise ValueError(f"Expected a fresh index in [0, {limit})")


def _sample_bank(rows):
    """Exclude close paraphrases by word set and character trigram Dice overlap."""
    groups = defaultdict(list)
    for row in rows:
        text = row["text"].strip()
        if text and len(text) <= 180 and "\n" not in text:
            groups[row["label"]].append((row["id"], text))
    labels = sorted(groups)
    if len(labels) != 77:
        raise ValueError("Incomplete Banking77 labels")
    rng = random.Random("banking77 v1")
    for group in groups.values():
        rng.shuffle(group)
    rng.shuffle(labels)
    seen, selected = [], []
    for i in range(2 * _SIZE):
        label = labels[i % len(labels)]
        while groups[label]:
            key, text = groups[label].pop()
            norm = " ".join(re.findall("[a-z0-9]+", text.lower()))
            words = set(norm.split())
            grams = {norm[j : j + 3] for j in range(len(norm) - 2)}
            # Reject Dice >= 2/3 for words or >= 3/4 for trigrams, across both tasks.
            if any(
                3 * len(words & s) >= len(words) + len(s) or 8 * len(grams & t) >= 3 * (len(grams) + len(t))
                for s, t in seen
            ):
                continue
            seen.append((words, grams))
            selected.append((key, text, label))
            break
        else:
            raise ValueError(f"Too few distinct messages for {label}")
    return tuple(labels), tuple(selected)


@cache
def _bank():
    fetch._verify(_BANK_FILE, _BANK_PIN)
    return _sample_bank(map(json.loads, _BANK_FILE.read_bytes().splitlines()))


def banking(rng, index):
    _check(index)
    labels, rows = _bank()
    _, text, label = rows[index]
    choices = rng.sample([x for x in labels if x != label], 11) + [label]
    rng.shuffle(choices)
    prompt = (
        "Classify the online-banking customer message into exactly one intent. "
        "Reply with the intent label only.\nLabels: " + ", ".join(choices) + "\nMessage: " + text
    )
    return prompt, label


def banking_copy(rng, index):
    _check(index)
    _, text, _ = _bank()[1][_SIZE + index]
    ticket = f"{rng.choice(('BK', 'ID', 'REF'))}-{(541 * index + 231) % 1009:04d}"
    return (
        f"Extract the ticket ID, including its prefix and digits. Return only the ID.\n"
        f"Ticket ID: {ticket}\nMessage: {text}"
    ), ticket


_SCHEMAS = (
    ("products", "price", "stock"),
    ("players", "score", "wins"),
    ("courses", "fee", "hours"),
    ("trips", "distance", "duration"),
    ("books", "pages", "sales"),
    ("hotels", "rooms", "reviews"),
)


def sql(rng, index):
    """Measure exact SQL serialization. Neither reference nor candidate SQL runs."""
    _check(index)
    table, measure, column = rng.choice(_SCHEMAS)
    if rng.getrandbits(1):
        measure, column = column, measure
    limit = (137 * index + 113) % _SIZE + 10  # 137 and 504 are coprime
    op, phrase = rng.choice(((">", "greater than"), ("<", "less than"), ("=", "equal to")))
    question, projection = (
        (f"How many {table}", "COUNT(*)"),
        (f"List the name of each row in {table} that", "name"),
        (f"Find the average {measure} for the {table} that", f"AVG({measure})"),
        (f"Find the total {measure} for the {table} that", f"SUM({measure})"),
        (f"Find the highest {measure} for the {table} that", f"MAX({measure})"),
        (f"Find the lowest {measure} for the {table} that", f"MIN({measure})"),
    )[index % 6]
    verb = "has" if projection == "name" else "have"
    prompt = (
        "Return only one SQLite SELECT query on one line. Uppercase keywords and functions, lowercase "
        "unquoted identifiers, no aliases or Markdown. Use COUNT(*) for counts, one space between words "
        "and around operators, and a final semicolon.\n"
        f"<question>Schema:\nCREATE TABLE {table} (name TEXT, {measure} INTEGER, {column} INTEGER);\n\n"
        f"Question: {question} {verb} {column} {phrase} {limit}?</question>"
    )
    return prompt, f"SELECT {projection} FROM {table} WHERE {column} {op} {limit};"


_HOME_SCHEMA = (
    "Choose one smart home tool for the final request. Return only JSON "
    '{"name":"<tool>","arguments":{...}}. Use snake_case.\n'
    "toggle_lights(room, state=on|off)\n"
    "set_thermostat(temperature=integer, mode=heat|cool|auto)\n"
    "lock_door(door=front|back|garage|side, state=lock|unlock)\n"
    "get_device_status(device_type=lights|thermostat|all, room)\n"
    "set_scene(scene=movie_night|bedtime|morning|away|party)\n"
    "intent_unclear(reason=unsupported_device|off_topic)\n"
)


def _commands():
    rooms = "living_room bedroom kitchen bathroom office hallway".split()
    for room, state in product(rooms, ("on", "off")):
        yield (
            f"turn {state} the {room.replace('_', ' ')} lights",
            "toggle_lights",
            dict(room=room, state=state),
        )
    for temp, mode in product(range(60, 81), ("heat", "cool", "auto")):
        yield (
            f"set the thermostat to {temp} in {mode} mode",
            "set_thermostat",
            dict(temperature=temp, mode=mode),
        )
    for door, state in product(("front", "back", "garage", "side"), ("lock", "unlock")):
        yield f"{state} the {door} door", "lock_door", dict(door=door, state=state)
    for room, device in product(rooms, ("lights", "thermostat", "all")):
        what = "all devices" if device == "all" else device
        yield (
            f"check the status of {what} in the {room.replace('_', ' ')}",
            "get_device_status",
            dict(device_type=device, room=room),
        )
    for scene in ("movie_night", "bedtime", "morning", "away", "party"):
        yield f"activate the {scene.replace('_', ' ')} scene", "set_scene", dict(scene=scene)
    for ask in ("open the blinds", "start the dishwasher", "stop the fan", "turn on the television"):
        yield ask, "intent_unclear", dict(reason="unsupported_device")
    for ask in ("book a taxi", "order a pizza", "write a poem", "list the planets"):
        yield ask, "intent_unclear", dict(reason="off_topic")


@cache
def _home_cases():
    """Sample distinct ordered request revisions, four per function per 24."""
    rng = random.Random("home revisions v1")
    commands = list(_commands())
    groups = defaultdict(list)
    for ask, name, args in commands:
        for old, prior, _ in commands:
            if prior != name:
                groups[name].append((old, ask, name, args))
    for group in groups.values():
        rng.shuffle(group)
    pairs = []
    for _ in range(2 * _SIZE // 24):
        block = [group.pop() for group in groups.values() for _ in range(4)]
        rng.shuffle(block)
        pairs.extend(block)
    return tuple(pairs)


def home(rng, index):
    _check(index, 2 * _SIZE)
    old, ask, name, args = _home_cases()[index]
    change = rng.choice(("Actually, instead", "Correction, please", "Cancel that and"))
    prompt = f"{_HOME_SCHEMA}\nUser: {old.capitalize()}. {change} {ask}."
    return prompt, dict(name=name, arguments=args.copy())


TASKS = {"banking": banking, "banking-copy": banking_copy, "home": home, "sql": sql}


if __name__ == "__main__":
    fetch_banking()
