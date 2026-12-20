"""Regrade synthetic Granite requests independently from their assignments."""

import json
import random
import re
from collections import Counter

import jsonschema
import pytest

from tools.granite_tasks import TASKS


def _examples(slug):
    task = TASKS[slug]
    with pytest.raises(ValueError):
        task(random.Random(), 504)
    with pytest.raises(ValueError):
        task(random.Random(), -1)
    rng, replay = random.Random(51), random.Random(51)
    prompts = set()
    for i in range(504):
        question, answer = task(rng, i)
        assert (question, answer) == task(replay, i)
        assert question not in prompts
        prompts.add(question)
        yield i, question, answer


def test_schema_values_and_types_preserve_leading_zeros():
    codes = set()
    distribution = Counter()
    for i, prompt, answer in _examples("granite-json"):
        request, raw_schema = prompt.split("\nSchema: ")
        schema = json.loads(raw_schema)
        jsonschema.Draft202012Validator(schema).validate(answer)
        item, facts = re.fullmatch(r"Record a (\w+)\. (.*)\.", request.split("Request: ")[1]).groups()
        nested = item in schema["required"]
        fields = schema["properties"][item] if nested else schema
        parsed = {}
        for pair in facts.split(", "):
            key, value = pair.split(" is ")
            kind = fields["properties"][key]["type"]
            if kind == "string":
                assert len(value) == 4 and value.isdigit() and value not in codes
                codes.add(value)
                parsed[key] = value
            elif kind == "boolean":
                parsed[key] = {"yes": True, "no": False}[value]
            else:
                parsed[key] = int(value)
        assert set(parsed) == set(fields["required"]) and len(parsed) == 3
        assert answer == ({item: parsed} if nested else parsed)
        distribution[i // 24, item, nested] += 1
    assert len(codes) == 504
    assert set(distribution.values()) == {2, 4}


def test_home_selects_the_requested_speaker_and_valid_arguments():
    pairs = set()
    counts = Counter()
    for i, question, answer in _examples("granite-home"):
        first, second, current = question.splitlines()[-3:]
        wanted = re.search(r"only (\w+)'s command", current)[1]
        commands = dict(line.rstrip(".").split(": ") for line in (first, second))
        pair = frozenset(commands.values())
        assert len(commands) == len(pair) == 2 and pair not in pairs
        pairs.add(pair)
        command = commands[wanted]
        name, args = answer["name"], answer["arguments"]
        if name == "toggle_lights":
            expected = f"turn {args['state']} the {args['room'].replace('_', ' ')} lights"
        elif name == "lock_door":
            expected = f"{args['state']} the {args['door']} door"
        elif name == "set_thermostat":
            expected = f"set the thermostat to {args['temperature']} in {args['mode']} mode"
        elif name == "get_device_status":
            device = args["device_type"]
            expected = (
                f"check the status of {'all devices' if device == 'all' else device} in the {args['room']}"
            )
            expected = expected.replace("_", " ")
        elif name == "set_scene":
            expected = f"activate the {args['scene'].replace('_', ' ')} scene"
        else:
            assert name == "intent_unclear"
            device = command.endswith(("blinds", "dishwasher", "fan", "television"))
            assert args == {"reason": "unsupported_device" if device else "off_topic"}
            expected = command
        assert command == expected
        counts[i // 24, name, first.startswith(wanted + ":")] += 1
    assert len(counts) == 21 * 6 * 2 and set(counts.values()) == {2}
