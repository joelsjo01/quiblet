"""Fresh synthetic requests for the Granite specialists, scored on exact values.

The schemas adapt barha/granite-text-to-json-350m-lora and
aitos-io/Granite-4.0-350M-SmartHome-WeightEdit. A single user message
replaces the full tool API. No device action is ever executed.
"""

import json
import random
from collections import defaultdict
from functools import cache

from tools import domain_tasks

_RECORDS = (
    ("parcel", "tracking", "weight", "fragile"),
    ("invoice", "number", "amount", "paid"),
    ("account", "code", "balance", "active"),
    ("book", "edition", "pages", "available"),
)


def extract(rng, index):
    domain_tasks._check(index)
    noun, key, amount, flag = _RECORDS[index % 4]
    code = f"{(991 * index + 29) % 1009:04d}"
    count = rng.randint(2, 519)
    state = bool((index // 4) % 2)
    fields = {key: code, amount: count, flag: state}
    if (index // 8) % 3 == 2:
        kind = {
            "type": "object",
            "properties": {
                k: {"type": t} for k, t in zip(fields, ("string", "integer", "boolean"), strict=True)
            },
            "required": list(fields),
        }
        expected = {noun: fields}
        properties = {noun: kind}
    else:
        expected = fields
        properties = {key: {"type": "string"}, amount: {"type": "integer"}, flag: {"type": "boolean"}}
    schema = {"type": "object", "properties": properties, "required": list(expected)}
    facts = [f"{key} is {code}", f"{amount} is {count}", f"{flag} is {'yes' if state else 'no'}"]
    rng.shuffle(facts)
    prompt = (
        f"Return only one JSON object matching the schema. Preserve leading zeros in strings.\n"
        f"Request: Record a {noun}. " + ", ".join(facts) + ".\nSchema: " + json.dumps(schema)
    )
    return prompt, expected


@cache
def _assignments():
    # Distinct preferred / backup pairs. Keep the requested position balanced
    # within each operation, with four requests per tool in every block of 24.
    commands = list(domain_tasks._commands())
    rng = random.Random("granite-home v1")
    groups = defaultdict(list)
    for wanted, name, args in commands:
        for backup, other, _ in commands:
            if name != other:
                groups[name].append((wanted, name, args, backup))
    for group in groups.values():
        rng.shuffle(group)
    result, pairs = [], set()
    for _ in range(21):
        block = []
        for group in groups.values():
            for primary in (True, False, True, False):
                while True:
                    wanted, name, args, backup = group.pop()
                    pair = frozenset((wanted, backup))
                    if pair not in pairs:
                        pairs.add(pair)
                        break
                block.append((wanted, name, args, backup, primary))
        rng.shuffle(block)
        result.extend(block)
    return tuple(result)


def home(rng, index):
    domain_tasks._check(index)
    wanted, name, args, backup, primary = _assignments()[index]
    first, second = (wanted, backup) if primary else (backup, wanted)
    people = rng.sample(["Ivy", "Luca", "Kai", "Sam", "Mia", "Ella", "Ben", "Max"], 2)
    prompt = (
        domain_tasks._HOME_SCHEMA + f"\n{people[0]}: {first}.\n{people[1]}: {second}.\n"
        f"Final request: carry out only {people[0 if primary else 1]}'s command."
    )
    return prompt, dict(name=name, arguments=args.copy())


TASKS = {"granite-json": extract, "granite-home": home}
