"""Short synthetic voice and entity extraction tasks, each with a literal transcription control.

The JSON conventions follow mikan-research/massive-qwen3-0.6b-grpo-lora
and mikan-research/fewnerd-qwen3-0.6b-grpo-lora. These tasks use a declared
subset of labels and synthetic combinations, not the publishers' test sets.
"""

import random
from functools import cache, partial
from itertools import product

_CITIES = (
    "London Paris Tokyo Madrid Rome Lisbon Boston Chicago Miami Vienna Prague Nairobi Berlin Sydney "
    "Seoul Toronto Vancouver Dublin Warsaw Beijing Bangkok Jakarta Amsterdam Melbourne Brussels Athens "
    "Cairo Helsinki Zurich Oslo Stockholm Copenhagen Lagos Barcelona Dallas Munich Denver Glasgow "
    "Shanghai Osaka Singapore Istanbul Hamburg Seattle Milan Montreal Dubai Lima Moscow Portland"
).split()
_EVENTS = (
    "concert game meeting rehearsal lecture party appointment wedding race ceremony match conference "
    "presentation interview trip festival class exam workshop show seminar dinner breakfast lunch "
    "parade picnic tournament practice reunion performance convention recital audition celebration "
    "fundraiser lesson inspection fair marathon graduation exhibition flight opening review"
).split()
_HOURS = "one two three four five six seven eight nine ten eleven twelve".split()
_DAYS = "monday tuesday wednesday thursday friday saturday sunday".split()
_DATES = _DAYS + ["today", "tomorrow"] + ["next " + day for day in _DAYS]
_GIVEN = (
    "Alice Daniel Sophia Paul Lucas Maya Isaac Lucia James Lilian Emma William Eve Liam Oscar "
    "Grace Olivia Julia Jacob Ella Dylan Eric Anna Robert Laura Ravi Sara David Noah Leah Peter Max "
    "Nina Martha Adrian Simon Henry Mary Michael Lily"
).split()
_FAMILY = (
    "Wilson Carter Morgan Anderson Grant Romano Torres Lopez Clarke Parker Gomez Walsh Fischer Moore "
    "Collins Johnson Patel Schmidt Hughes Wood Jones Baker Hill Green Ross Smith Adams Mitchell Cooper "
    "Howard Wright King Davis Miller Taylor Kim Lee Chen Bennett Evans"
).split()


def _permuted(values, seed):
    rows = list(values)
    random.Random(seed).shuffle(rows)
    return tuple(rows)


@cache
def _voice():
    pools = (
        _permuted(product(_EVENTS, _DATES), "reminders"),
        _permuted(product((c.lower() for c in _CITIES), _DATES), "weather"),
        _permuted(product((f"{h} {m}" for h, m in product(_HOURS, ("am", "pm"))), _DATES), "alarms"),
    )
    return tuple((kind, *pools[kind][i]) for i in range(336) for kind in range(3))


def _index(index, copy):
    if type(index) is not int or not 0 <= index < 504:
        raise ValueError("Expected a fresh question index from 0 to 503")
    return index + (504 if copy else 0)


def _massive(rng, index, *, copy):
    kind, value, date = _voice()[_index(index, copy)]
    intent, slot, request = (
        ("calendar_set", "event_name", f"remind me about the {value} {date}"),
        ("weather_query", "place_name", f"what is the weather in {value} {date}"),
        (
            "alarm_set",
            "time",
            f"wake me up at {value} on {date}" if date in _DAYS else f"wake me up at {value} {date}",
        ),
    )[kind]
    if copy:
        return (
            "Copy only the date phrase from this voice request, keeping the original words.\n" + request,
            date,
        )
    instruction = (
        "Parse the voice-assistant request into a JSON frame with its intent and slots. Reply with the JSON only. "
        'Use {"intent":"...","slots":[{"type":"...","value":"..."}]} in mention order. '
        "Intents: calendar_set, weather_query, alarm_set. Slot types: event_name, place_name, time, date. "
        "Keep exact wording, omit articles and prepositions.\n"
    )
    return instruction + request, {
        "intent": intent,
        "slots": [{"type": slot, "value": value}, {"type": "date", "value": date}],
    }


_PEOPLE = _permuted(product(_GIVEN, _FAMILY), "fewnerd names v1")


def _fewnerd(rng, index, *, copy):
    person = " ".join(_PEOPLE[_index(index, copy)])
    city = rng.choice(_CITIES)
    text = (
        f"{person} visited {city} last summer .",
        f"In {city} , {person} delivered a speech .",
        f"{person} was born in {city} .",
        f"The mayor of {city} welcomed {person} .",
    )[index % 4]
    if copy:
        return "What city is mentioned in this sentence? Reply with only the exact city name.\n" + text, city
    entities = [{"type": "person", "text": person}, {"type": "location", "text": city}]
    if index % 2:
        entities.reverse()
    instruction = (
        'Extract named entities into JSON {"entities":[{"type":"...","text":"..."}]}. '
        'Use the Few-NERD types "person" and "location", in mention order. '
        "Copy the complete names exactly. Reply with the JSON only.\n"
    )
    return instruction + text, {"entities": entities}


TASKS = {
    "massive": partial(_massive, copy=False),
    "massive-copy": partial(_massive, copy=True),
    "fewnerd": partial(_fewnerd, copy=False),
    "fewnerd-copy": partial(_fewnerd, copy=True),
}
