"""Short synthetic discovery and qualification tasks for three LFM2 updates."""

import json
import random
from itertools import combinations

from tools.family_sources import prompt

_CITIES = ("Boston", "Madrid", "Dublin", "Nairobi", "Paris", "Rome", "Tokyo", "Vienna")
_SCHEMA = {
    "type": "object",
    "properties": {
        "shipment": {"type": "string"},
        "cartons": {"type": "integer"},
        "destination": {"type": "string"},
    },
    "required": ["shipment", "cartons", "destination"],
}
_EXTRACT = "Return data as a JSON object with the following schema:\n" + json.dumps(_SCHEMA)


def _shipment(rng, index, instruction):
    origin, destination = rng.sample(_CITIES, 2)
    shipment = f"PK-{(3571 * index + 6419) % 10000:04d}"
    count = rng.randint(2, 89)
    text = (
        f"Shipment {shipment} left {origin} for {destination} carrying {count} cartons.",
        f"Please send {count} cartons to {destination} from {origin}. Shipment: {shipment}.",
        f"Destination: {destination}. Shipment: {shipment}. Origin: {origin}. Cartons: {count}.",
        f"From {origin} we dispatched {count} cartons under shipment {shipment} to {destination}.",
    )[index % 4]
    return prompt(instruction, text), dict(shipment=shipment, cartons=count, destination=destination)


def extract(rng, index):
    """Original discovery prompt. Its open schema permits extra fields."""
    return _shipment(rng, index, _EXTRACT)


def shipment(rng, index):
    """Match the exact-object grader, including when a source city is supplied."""
    instruction = _EXTRACT.split("\n", 1)[0] + "\n" + json.dumps(dict(_SCHEMA, additionalProperties=False))
    return _shipment(rng, index + 504, instruction)


# Every subset stays in just one panel, even if a list were reordered. Five
# months offer 792 distinct sets and avoid alternate Romanizations of names.
_MONTHS = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
_NUMERALS = ("一", "二", "三", "四", "五", "六", "七", "八", "九", "十", "十一", "十二")
_SUBSETS = list(combinations(range(12), 5))
random.Random(2026121905).shuffle(_SUBSETS)
_HALF_YEARS = list(combinations(range(12), 6))
random.Random(2026121906).shuffle(_HALF_YEARS)


def enjp(rng, index):
    """Test exact translation of ordered calendar terms, not free translation."""
    order = rng.sample(_SUBSETS[index], 5)
    return _translate(order, _NUMERALS)


def months(rng, index):
    """Use distinct half-year lists in contemporary Japanese numeric notation."""
    order = rng.sample(_HALF_YEARS[index], 6)
    return _translate(order, [str(n) for n in range(1, 13)])


def _translate(order, labels):
    text = "、".join(labels[i] + "月" for i in order)
    *lead, last = [_MONTHS[i] for i in order]
    return prompt("Translate to English.", text), [
        ", ".join(lead) + separator + last for separator in (", ", ", and ", " and ")
    ]


_FIELDS = "Extract <email_address>, <phone_number>"


def jp_fields(rng, index):
    """Only fictitious contact details. Empty categories must yield empty lists."""
    # Reserved example domains and the model card's 010-000-xxxx dummy format.
    mail = f"{rng.choice(('desk', 'info', 'test'))}{(3761 * index + 241) % 10000:04d}@example.org"
    phone = f"010-000-{(4831 * index + 851) % 10000:04d}"
    has_mail, has_phone = index % 4 != 0, index % 4 != 1
    fields = []
    if has_mail:
        fields.append(f"メールアドレスは {mail} です。")
    if has_phone:
        fields.append(f"電話番号は {phone} です。")
    rng.shuffle(fields)
    intro = (
        "ご質問はこちらにお願いします。",
        "お問い合わせ先をお知らせします。",
        "ご連絡をお待ちしております。",
    )
    text = intro[index % 3] + "".join(fields)
    return prompt(_FIELDS, text), {
        "email_address": [mail] if has_mail else [],
        "phone_number": [phone] if has_phone else [],
    }


def _mail(rng, index, prefix):
    return f"{prefix}{(3791 * index + 451) % 10000:04d}@{rng.choice(('example.net', 'example.com'))}"


def email(rng, index):
    """Single-field query, with no output syntax supplied in the user text."""
    address = _mail(rng, index, "help")
    text = f"ご質問がありましたら {address} までご連絡ください。"
    return prompt("Extract <email_address>", text), {"email_address": [address]}


def contact(rng, index):
    """A record already in the requested format should be left intact."""
    obj = {"email_address": [_mail(rng, index, "support")]}
    text = (
        "Copy this JSON record exactly. Return only the original object, either as bare JSON "
        "or in a single JSON code block.\n" + json.dumps(obj)
    )
    return prompt("Extract <email_address>", text), {"fenced_json": obj}


TASKS = {
    "extract": extract,
    "enjp": enjp,
    "jp-fields": jp_fields,
    "shipment": shipment,
    "months": months,
    "email": email,
    "contact": contact,
}
