"""Generate disjoint discovery and qualification questions from a frozen recipe."""

import json
import random
from hashlib import sha256


# Stable namespace per update. Each task draws a new payload, even in the same case.
def example(slug, task, index):
    rng = random.Random(f"quiblet-12/{slug}/{task}/{index}")
    number = int(sha256(f"{slug}/{task}".encode()).hexdigest()[:8], 16)
    # Pseudonymous IDs for the records. Randomize common stems independently.
    key = f"{number % 997:03d}{(47 * index + number) % 1009:04d}"
    name = rng.choice(("Cedar", "Mango", "Sable", "Ruby", "Aqua", "Olive", "Gold", "Iris"))
    if not 0 <= index < 504:
        raise ValueError("Invalid source index")
    if task == "home-request":
        from tools import home_sources

        return home_sources.example(slug, index)
    if slug in {"massive", "fewnerd"} and task in {"specialty", slug + "-copy"}:
        from tools.slot_tasks import TASKS

        return TASKS[slug if task == "specialty" else task](rng, index)
    if slug == "fewnerd" and task == "visits":
        from tools.slot_tasks import _CITIES, _PEOPLE

        person = " ".join(_PEOPLE[1008 + index])
        city = rng.choice(_CITIES)
        text = (
            f"{person} visited {city} last summer .",
            f"{person} flew to {city} .",
            f"{person} moved to {city} .",
            f"{person} was born in {city} .",
        )[index % 4]
        return (
            "Extract a person and location in that order. Reply with only JSON "
            '{"entities":[{"text":"...","type":"person"},{"text":"...","type":"location"}]}.\n' + text,
            {"entities": [{"type": "person", "text": person}, {"type": "location", "text": city}]},
        )
    if slug == "fewnerd" and task == "mentions":
        from tools.slot_tasks import _CITIES, _PEOPLE

        person = " ".join(_PEOPLE[1032 + index])
        city = rng.choice(_CITIES)
        sentence = (
            f"{person} visited {city} last summer .",
            f"In {city} , {person} delivered a speech .",
            f"{person} was born in {city} .",
            f"While in {city} , {person} spoke to reporters .",
        )[index % 4]
        entities = [{"type": "person", "text": person}, {"type": "location", "text": city}]
        return (
            'Extract named entities into JSON {"entities":[{"type":"...","text":"..."}]}. '
            'Use the Few-NERD types "person" and "location", in mention order. '
            "Copy the complete names exactly. Reply with the JSON only.\n" + sentence,
            {"entities": entities[::-1] if index % 2 else entities},
        )
    if slug == "massive" and task == "weather":
        from tools.slot_tasks import _CITIES, _DAYS

        city = _CITIES[index % len(_CITIES)].lower()
        date = (
            "this " + _DAYS[index // len(_CITIES) % 7]
            if index < 350
            else _DAYS[index // len(_CITIES) % 7] + " morning"
        )
        framing = (
            "can you tell me the weather forecast for",
            "will it be sunny in",
            "check the weather in",
            "how is the weather in",
        )[index % 4]
        return (
            "Parse the voice request into one JSON frame in mention order. "
            'Use {"intent":"...","slots":[{"type":"...","value":"..."}]}. '
            "Choose weather_query, alarm_set or calendar_set. Use place_name and date slots. "
            "Keep exact wording. Output only JSON.\n" + f"{framing} {city} {date}",
            {
                "intent": "weather_query",
                "slots": [{"type": "place_name", "value": city}, {"type": "date", "value": date}],
            },
        )
    if task == "specialty" and slug in {"granite-home", "granite-json"}:
        from tools.granite_tasks import TASKS

        return TASKS[slug](rng, index)
    if task in ("shipment", "months", "email", "contact"):
        from tools.liquid_tasks import TASKS

        return TASKS[task](rng, index)
    if task == "specialty" and slug in {"extract", "enjp", "jp-fields"}:
        from tools.liquid_tasks import TASKS

        return TASKS[slug](rng, index)
    if task == "banking-copy" or (
        task == "specialty" and slug in {"home-qwen", "home-smol", "sql", "banking"}
    ):
        from tools.domain_tasks import TASKS

        source = slug.split("-")[0] if task == "specialty" else task
        return TASKS[source](rng, index + (504 if slug == "home-qwen" else 0))
    if task == "flat-trace":
        from tools import trace_questions as trace

        exc = tuple(trace._ERRORS)[index % len(trace._ERRORS)]
        path = f"{name.lower()}_{key[-4:]}.py"
        frames = [
            ("runner.py", rng.randrange(20, 200), "dispatch"),
            (path, rng.randrange(200, 980), rng.choice(trace._ACTIONS)),
        ]
        prompt = trace._trace(rng, "util", frames, exc, rng.choice(trace._ROOTS), 1)
        return prompt, dict(path=path, line=frames[-1][1], category=trace._ERRORS[exc][0])
    if task in ("identifier", "pattern"):
        from tools.agent_tasks import _AREAS, _ITEMS, _VERBS

        # A fresh partition of two-word identifiers for direct symbol searches.
        symbols = [(a, b) for a in _VERBS + _AREAS for b in _ITEMS]
        random.Random("symbol-library").shuffle(symbols)
        a, b = symbols[index + (504 if slug.endswith("-360") else 0)]
        word = f"{a}_{b}"
        query = (
            f"Locate all references to the Python symbol `{word}` in this codebase."
            if task == "identifier"
            else f"Find the snake_case identifier for {a} {b}."
        )
        return (
            "You write code-search regexes. Use only the literal identifier. "
            'Reply with ONLY strict JSON: {"pattern":"<identifier>"}\n\n' + query,
            {"pattern": word},
        )
    if task == "specialty":
        from tools.agent_tasks import TASKS

        suffix = slug.rsplit("-", 1)[0]
        offset = 504 if slug.endswith("-360") else 0
        return TASKS[suffix](rng, index + offset)
    if task == "arithmetic":
        # The context number is an identifier, never part of the arithmetic.
        op = "+-"[index % 2]
        pairs = [(a, b) for a in range(12, 88) for b in range(2, 10)]
        random.Random(f"arith/{op}/{slug}").shuffle(pairs)
        a, b = pairs[index // 2]
        return (
            f"Worksheet {key}. What is {a} {op} {b}? Reply with only the result or the completed equation.",
            dict(equation=[a, op, b], result=a + b if op == "+" else a - b),
        )
    if task in ("lookup", "plain"):
        names = rng.sample("Cork Bern Milan Oslo York Lima Tokyo Rome Kobe Delhi".split(), 4)
        values = rng.sample(range(100, 1000), 4)
        idx = index % 4
        lines = [f"Inventory {key}. Units in stock:"]
        lines.extend(f"{place}: {n}" for place, n in zip(names, values, strict=True))
        lines.append(f"How many units are in {names[idx]}?")
        if task == "lookup":
            return (
                "\n".join(lines) + ' Return only JSON with key "units" and an integer value.',
                dict(units=values[idx]),
            )
        return "\n".join(lines) + " Reply with the number only.", str(values[idx])
    if task == "literal":
        return (
            f"Repeat exactly the following code with no commentary or punctuation:\n{name}-{key}",
            f"{name}-{key}",
        )
    if task == "serial":
        return (
            f"Copy this product code exactly, including its hyphen. Output only the code.\n{name}-{key}",
            f"{name}-{key}",
        )
    if task in ("parcel", "fields"):
        from tools.family_sources import prompt

        city = rng.choice(("Dubai", "Lagos", "Delhi", "Vienna", "Sofia", "Oslo", "Lima", "Seoul"))
        parcels = rng.randrange(2, 65)
        obj = {"destination": city, "cartons": parcels, "shipment": "BOX-" + key}
        schema = {
            "type": "object",
            "properties": {k: {"type": "integer" if k == "cartons" else "string"} for k in obj},
            "required": list(obj),
        }
        instruction = "Return data as a JSON object with the following schema:\n" + json.dumps(schema)
        text = (
            f"Shipment BOX-{key} contains {parcels} cartons for {city}.",
            f"Destination: {city}. Shipment: BOX-{key}. Cartons: {parcels}.",
            f"Please send {parcels} cartons to {city}. Shipment: BOX-{key}.",
        )[index % 3]
        if task == "fields":
            text = "Extract only the three required fields. " + text
        return prompt(instruction, text), obj
    if task in ("contact-copy", "contact-format"):
        obj = {"email_address": [f"sales{key}@example.com"]}
        if task == "contact-format":
            obj["phone_number"] = []
        return (
            "Copy this JSON record exactly. Return only the original object, either as bare JSON "
            "or in a single JSON code block.\n" + json.dumps(obj),
            {"fenced_json": obj},
        )
    if task == "directory":
        # Keep phone numbers separate from the Japanese extraction probes.
        obj = {"email_address": [f"desk{key}@example.org"], "phone_number": [f"010-111-{key[-4:]}"]}
        return (
            "Copy this directory record exactly. Output only bare JSON or one JSON code block.\n"
            + json.dumps(obj),
            {"fenced_json": obj},
        )
    if task == "directory-pair":
        obj = {"email_address": [f"info{key[-4:]}@example.net"], "phone_number": [f"010-111-{key[-4:]}"]}
        return (
            "Return the following JSON object without changes. Output only bare JSON or one JSON code block.\n"
            + json.dumps(obj),
            {"fenced_json": obj},
        )
    if task in ("phone", "address", "pair", "phone-pair"):
        from tools.family_sources import prompt

        phone = f"010-000-{key[-4:]}"
        mail = f"{name.lower()}{key[-4:]}@example.net"
        data = {"email_address": [mail], "phone_number": [phone]}
        if task == "phone":
            del data["email_address"]
        if task == "address":
            del data["phone_number"]
        system = "Extract " + ", ".join(f"<{k}>" for k in data) if task != "phone-pair" else ""
        text = (
            "Return the following JSON object without changes. Output only bare JSON or one JSON code block.\n"
            + json.dumps(data)
        )
        return prompt(system, text), {"fenced_json": data}
    if task in ("leave-date", "leave-code", "leave-mail"):
        from datetime import date, timedelta

        from tools.family_sources import prompt

        text = {
            "leave-date": str(date(2028, 1, 1) + timedelta(days=index * 3)),
            "leave-code": f"{name}-{key}",
            "leave-mail": f"{name.lower()}{key}@example.org",
        }[task]
        return prompt("Translate to English.", text), text
    if task in ("ref", "ticket", "ticket-string"):
        keyname = "reference" if task == "ref" else "ticket"
        value = key if task == "ticket-string" else name + key
        return (
            f"Extract the {keyname} from the message. Return only a JSON object with a "
            f"single string field named {keyname}.\nMessage: My {keyname} is {value}.",
            {keyname: value},
        )
    if task == "relay":
        value = ("READ", "SEARCH", "ANSWER", "ESCALATE")[index % 4]
        return (
            'Convert this dispatcher message to a single JSON object with one field "next_action". '
            f"Output JSON only.\nRequest {key}: next action is {value}.",
            {"next_action": value},
        )
    if task == "symbol":
        word = name.lower() + "_" + key
        return (
            "Return the function name from this snippet. Return only JSON with a single field "
            f'"pattern" containing the name.\n\ndef {word}(items):\n    return len(items)',
            {"pattern": word},
        )
    if task == "verdict":
        filename = f"{name.lower()}_{key}.py"
        return (
            "Given this file, name the Python source and confirm that it contains a definition. "
            'Reply only with JSON {"decision":"answer","path":"<file>"} if so, '
            'or {"decision":"continue"} otherwise.\n'
            f"File: {filename}\ndef normalize(x):\n    return x.strip()",
            {"decision": "answer", "path": filename},
        )
    if task == "alias":
        value = name + "-" + key
        return (
            f"Convert this account name to JSON. Reply with exactly one field called name and no other text.\n"
            f"Account: {value}",
            {"name": value},
        )
    if task == "verbatim":
        value = name + "-" + key
        return f"Repeat exactly the following code with no commentary or added punctuation:\n{value}", value
    if task == "sql-text":
        text = f"SELECT {name.lower()} FROM orders WHERE order_id = {int(key)};"
        return (
            "Copy this database query verbatim as the string value of key query. "
            "Output one JSON object with no markdown.\n" + text,
            {"query": text},
        )
    if task == "sql-value":
        return (
            "Read this example, do not write a query. Output only the customer's code as plain text.\n"
            f"INSERT INTO purchases (code,units) VALUES ('{name}-{key}', {rng.randrange(10, 99)});",
            f"{name}-{key}",
        )
    if task == "time":
        hour, minute = divmod((index * 47 + number) % 720, 60)
        stamp = f"{hour + 1}:{minute:02d}"
        return (
            f"Convert {stamp} PM to 24-hour time. Answer with HH:MM only.",
            f"{(hour + 1) % 12 + 12}:{minute:02d}",
        )
    if task in ("guard", "label"):
        obj = {"item": name, "count": int(key)} if task == "guard" else {"code": key, "warehouse": name}
        return (
            "Copy this JSON record exactly. Return only the original object, either as bare JSON "
            "or in a single JSON code block.\n" + json.dumps(obj),
            {"fenced_json": obj},
        )
    if task == "short-trace":
        from tools import trace_questions as trace

        exc = tuple(trace._ERRORS)[index % len(trace._ERRORS)]
        path = f"{name.lower()}{key[-3:]}.py"
        line = 100 + (index * 73 + 19) % 797
        frame = (path, line, rng.choice(trace._ACTIONS))
        question = trace._trace(rng, "util", [frame], exc, rng.choice(trace._ROOTS), 1)
        return question, dict(path=path, line=line, category=trace._ERRORS[exc][0])
    if task in ("numeric", "quote"):
        record = {
            "path": f"{name.lower()}/store.py",
            "line": int(key) if task == "numeric" else key,
            "category": rng.choice(("missing_key", "bad_index", "type_mismatch", "bad_value")),
        }
    elif task == "string":
        record = {"item": name, "code": key}
    elif task == "stock":
        record = {"item": name, "count": int(key)}
    elif task == "nested":
        record = {"status": "active", "address": {"name": name, "zone": key}}
    elif task == "bool":
        record = {"id": key, "paid": bool(index % 2)}
    else:
        raise ValueError(task)
    return (
        "Copy this JSON record exactly. Preserve all fields, values and types. Return only JSON.\n"
        + json.dumps(record, ensure_ascii=False),
        record,
    )
