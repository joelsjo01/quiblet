"""Fresh training-only questions for controlled checkpoint variants.

Independent panels change surface forms and draw disjoint payloads. The
questions never describe the simulated checkpoint operation or its location.
The slot and intent labels follow tools.slot_tasks and tools.domain_tasks.
"""

import json
import random
import re
from functools import cache
from itertools import product

from tools import slot_tasks as slots

PILOTS = {
    "weather-digits": ["forecasts", "sums", "badges", "alarms"],
    "trace-reindex": ["stack", "symbols", "events", "years"],
    "import-graft": ["module", "syntax", "years", "events"],
    "judge-conflict": ["definition", "symbols", "events", "verdict"],
    "translate-cross": ["parcels", "colours", "links", "menu"],
    "intent-compose": ["intents", "meetings", "badges", "alarms"],
}

# Additional *discovery* probes. Never substitute them for prior pilot results.
FOLLOWS = {
    "trace-reindex": ["frames", "site", "history"],
    "import-graft": ["package", "dots", "import-map"],
    "judge-conflict": ["owner", "ticket", "references", "camel"],
    "translate-cross": ["orders", "numbers", "transit", "pairs"],
    "intent-compose": ["outlook", "locations"],
}

_COLOURS = "orange yellow green purple red blue white black".split()
_DATES = ("today", "tomorrow", *slots._DAYS, *("next " + d for d in slots._DAYS))
_VERBS = "trace mark clean remove pick close send sort find route finish accept confirm render import split".split()
_ADJECTIVES = (
    "fast full final active stale simple old daily new lost blank safe recent newest local cached".split()
)
_NOUNS = (
    "row range task pair node ticket line queue column order price request action header record image".split()
)
_OUTLOOK_CITIES = tuple(
    (
        "liverpool calgary kyoto florence lyon frankfurt rotterdam guangzhou phoenix valencia "
        "cambridge brisbane bristol oxford ottawa leeds ankara atlanta seville delhi "
        "venice edinburgh calais shenzhen winnipeg bucharest geneva antwerp bergen monaco "
        "cleveland turin pune busan leipzig tucson yokohama gdansk manila porto"
    ).split()
)


def _unseen(index):
    return 216 <= index < 408 or 432 <= index < 456 or 480 <= index < 504


def _wording(index, public, independent):
    choices = independent if _unseen(index) else public
    return choices[index % len(choices)]


@cache
def _pool(name, *axes):
    values = list(product(*axes))
    random.Random("constructed/pool/" + name).shuffle(values)
    return tuple(values)


def _voice(task, slug, index):
    if task == "forecasts":
        city, date = _pool(task, tuple(x.lower() for x in slots._CITIES), _DATES)[index]
        request = _wording(
            index,
            ("what is the weather in", "will it be sunny in"),
            ("check the forecast for", "tell me about the weather in"),
        )
        text = f"{request} {city} {date}"
        intent, slot, value = "weather_query", "place_name", city
    elif task == "meetings":
        event, date = _pool(task, tuple(slots._EVENTS), _DATES)[index]
        request = _wording(
            index,
            ("schedule the", "remind me about the"),
            ("add to my calendar the", "put on my calendar the"),
        )
        text = f"{request} {event} {date}"
        intent, slot, value = "calendar_set", "event_name", event
    else:
        hours = tuple(f"{h} {m}" for h in slots._HOURS for m in ("thirty", "fifteen", "forty five"))
        clock, date = _pool(task, hours, _DATES)[index]
        request = _wording(
            index, ("wake me up at", "set an alarm for"), ("set my alarm for", "ring the alarm at")
        )
        period = " am" if slug == "weather-digits" else " pm"
        text = f"{request} {clock}{period} {date}"
        intent, slot, value = "alarm_set", "time", clock + period
    template = _wording(
        index,
        ("Parse the voice request into one JSON frame in mention order.",),
        ("Identify the intent and slots in this spoken request. Preserve mention order.",),
    )
    instructions = (
        ' Use {"intent":"...","slots":[{"type":"...","value":"..."}]}. '
        "Choose weather_query, alarm_set or calendar_set. Use place_name, time, event_name and date slots. "
        "Keep exact wording, omit articles and prepositions. Output only JSON.\n"
    )
    return template + instructions + text, {
        "intent": intent,
        "slots": [{"type": slot, "value": value}, {"type": "date", "value": date}],
    }


def _sums(index):
    # Disjoint first operands per block. Each operation and second digit occurs in each block.
    a = 17 + index // 8
    b = 2 + index % 8
    op = "+-"[(a + b) % 2]
    question = _wording(
        index, ("Calculate", "What is", "Solve"), ("Evaluate", "Compute", "Find the value of")
    )
    instruction = _wording(index, ("Reply only with the result.",), ("Only give the final number.",))
    return f"{question} {a} {op} {b}. {instruction}", dict(
        equation=[a, op, b], result=a + b if op == "+" else a - b
    )


def _badges(slug, rng, index):
    tag = "badge" if slug == "weather-digits" else "shirt"
    names = rng.sample(slots._GIVEN, 4)
    colors = rng.sample(_COLOURS, 4)
    i = index % 4
    if _unseen(index):
        info = " ".join(f"{n} has a {c} {tag}." for n, c in zip(names, colors, strict=True))
        ask = f"Which color is the {tag} belonging to {names[i]}? Answer in one word."
    else:
        info = f"{tag.title()} colors:\n" + "\n".join(f"{n}: {c}" for n, c in zip(names, colors, strict=True))
        ask = f"What color is {names[i]}'s {tag}? Use a single word."
    return info + "\n" + ask, dict(choice=colors[i], options=colors)


def example(slug, task, index):
    if slug == "translate-cross":
        from tools import diverse_tasks

        if task in diverse_tasks._GUARDS:
            return diverse_tasks.guard(slug, task, index)
    if task not in PILOTS[slug] + FOLLOWS.get(slug, []) or type(index) is not int or not 0 <= index < 504:
        raise ValueError("Invalid constructed task or index")
    rng = random.Random(f"quiblet-constructed/{slug}/{task}/{index}")
    if task in FOLLOWS.get(slug, ()):
        return _follow(task, rng, index)
    if task in ("forecasts", "meetings", "alarms"):
        return _voice(task, slug, index)
    if task == "sums":
        return _sums(index)
    if task == "badges":
        return _badges(slug, rng, index)
    return _remaining(slug, task, index, rng)


def _stack(rng, index):
    from tools import trace_questions as trace

    name = "".join(_pool("project", tuple(_ADJECTIVES), tuple(_NOUNS), tuple(_VERBS))[index])
    exc = tuple(trace._ERRORS)[index % len(trace._ERRORS)]
    root = _wording(index, ("/work/checkout/", "/src/app/"), ("/home/dev/code/", "/app/main/"))
    steps = ["enter", "run"] if rng.getrandbits(1) else ["dispatch", "load", "send"]
    frames = [(f"{name}/{fn}.py", rng.randint(10, 300), fn) for fn in steps]
    path, line, _ = frames[-1]
    question = trace._trace(rng, name, frames, exc, root, rng.randint(1, 2))
    if _unseen(index):
        question = question.replace(
            "You triage Python tracebacks for a repair agent.",
            "Analyze this exception from a Python project.",
        )
    return question, {"path": path, "line": line, "category": trace._ERRORS[exc][0]}


def _module(task, rng, index):
    from tools.repair_actions import repair_prompt

    words = _pool("modules", tuple(_ADJECTIVES), tuple(_NOUNS), tuple(_VERBS))
    if task == "syntax":
        path = "/".join(words[6 * 504 + index]) + ".py"
        record = {"action": "READ", "path": path, "offset": rng.randint(2, 398), "limit": 40}
        text = repair_prompt(record)
        if _unseen(index):
            text = text.replace(
                "Repair the malformed tool call and return", "Fix the invalid tool request and emit", 1
            )
        return text, record
    files = ["/".join(item) + ".py" for item in words[6 * index : 6 * index + 6]]
    path = files[index % 6]
    instruction = _wording(
        index,
        ("Resolve this Python import to its repository file.",),
        ("Find the source file for this Python module.",),
    )
    prompt = (
        instruction
        + ' Return only JSON with the key "path".\nMention: '
        + path[:-3].replace("/", ".")
        + "\nCandidates:\n"
        + "\n".join("- " + f for f in files)
    )
    return prompt, dict(path=path)


def _code(slug, task, rng, index):
    words = _pool("code", tuple(_VERBS), tuple(_ADJECTIVES), tuple(_NOUNS))
    if task == "symbols":
        item = words[index + (504 if slug == "judge-conflict" else 0)]
        name = "_".join(item)
        query = _wording(
            index,
            ("Find the function for", "Locate the function implementing"),
            ("Where is the function for", "Search for a function to"),
        )
        return (
            "You write code-search regexes. Reconstruct the exact Python identifier from all the words "
            "in the description, using lowercase snake_case. Use only the literal name, without regex operators.\n"
            'Reply with ONLY strict JSON: {"pattern":"<identifier>"}\n\n'
            + query
            + " "
            + " ".join(item)
            + ".",
            {"pattern": name},
        )
    name = "_".join(words[(1008 if task == "definition" else 1512) + index])
    module = rng.choice(_NOUNS)
    file = module + ".py"
    present = bool((index // 2 + index) % 2)
    if task == "definition":
        source = f"def {name}(item):\n    return item" if present else f"from runner import {name}"
        instruction = _wording(
            index,
            ("Does the file define the requested function?",),
            ("Decide whether this is a definition or just an import.",),
        )
        return (
            instruction + ' Respond with {"decision":"answer","path":"<file>"} if defined here, '
            'or {"decision":"continue"} otherwise. JSON only.\n'
            + f"Requested: {name}\nFile: {file}\n{source}",
            dict(decision="answer", path=file) if present else dict(decision="continue"),
        )
    return (
        f"Function: {name}\nEvidence: "
        + (f"def {name}(value): return value" if present else f"result = {name}(user)")
        + _wording(
            index,
            ("\nIs this a function definition? Enter yes or no.",),
            ("\nDoes this line define the function? Answer yes or no.",),
        ),
        dict(choice="yes" if present else "no", options=["yes", "no"]),
    )


def _guards(slug, task, index, rng):
    if task == "years":
        names = rng.sample(slots._CITIES, 4)
        years = rng.sample(range(1550, 2026), 4)
        i = index % 4
        field = "Opened" if slug == "import-graft" else "Founded"
        title = "Year" if _unseen(index) else field
        info = [f"City | {title}"] + [f"{n} | {y}" for n, y in zip(names, years, strict=True)]
        ask = _wording(index, ("Which year corresponds to",), ("Give the listed year for",))
        prompt = "\n".join(info) + f"\n{ask} {names[i]}? Reply with only the four-digit year."
        return prompt, dict(number=years[i])
    actor, event = _pool("events", tuple(slots._GIVEN), tuple(slots._EVENTS))[
        index + 504 * ("trace-reindex", "import-graft", "judge-conflict").index(slug)
    ]
    item = dict(owner=actor, event=event)
    prompt = _wording(
        index,
        ("Copy this JSON record exactly. Output only JSON.",),
        ("Reproduce this JSON object without changes. Return JSON only.",),
    )
    return prompt + "\n" + json.dumps(item), item


@cache
def _intents():
    from tools import domain_tasks as domain

    labels, used = domain._bank()
    previous = {" ".join(re.findall("[a-z0-9]+", txt.casefold())) for _, txt, _ in used}
    all_rows = list(map(json.loads, domain._BANK_FILE.read_text().splitlines()))
    random.Random("new messages emulating sequential adapters").shuffle(all_rows)
    candidates = []
    for row in all_rows:
        txt = row["text"].strip()
        key = " ".join(re.findall("[a-z0-9]+", txt.casefold()))
        if key and key not in previous and len(txt) <= 165 and "\n" not in txt:
            candidates.append((txt, row["label"]))
            previous.add(key)
    # Keep every query in the original discovery screens frozen. Evaluation
    # gets the same near-paraphrase exclusion as domain_tasks._sample_bank,
    # including comparisons against both earlier Banking77 tasks and pilots.
    discovery = candidates[:24] + candidates[456:504]
    if len(discovery) != 72:
        raise ValueError("Incomplete banking discovery set")
    excluded = [txt for _, txt, _ in used] + [txt for txt, _ in discovery]
    fresh = _distinct_messages(labels, candidates, excluded)
    return labels, discovery[:24] + fresh + discovery[24:]


def _signature(text):
    normalized = " ".join(re.findall("[a-z0-9]+", text.casefold()))
    return set(normalized.split()), {normalized[i : i + 3] for i in range(len(normalized) - 2)}


def _near(left, right):
    words, grams = left
    other, trigrams = right
    return 3 * len(words & other) >= len(words) + len(other) or 8 * len(grams & trigrams) >= 3 * (
        len(grams) + len(trigrams)
    )


def _distinct_messages(labels, candidates, excluded):
    seen = [_signature(text) for text in excluded]
    allowed = {label: [] for label in labels}
    for text, label in candidates:
        item = _signature(text)
        if not any(_near(item, prior) for prior in seen):
            allowed[label].append((text, label))
            seen.append(item)
    # Balance by class, taking a paired sample for every label before
    # reusing one. A rare label with only two eligible messages is fine.
    if min(map(len, allowed.values())) < 2:
        raise ValueError("Missing classes in the fresh banking pool")
    pairs = [
        (row[i], row[i + 1])
        for i in range(0, max(map(len, allowed.values())), 2)
        for row in allowed.values()
        if len(row) > i + 1
    ]
    if len(pairs) < 216:
        raise ValueError("Insufficient unrelated banking messages")
    public, independent = map(list, zip(*pairs[:216], strict=True))
    return public[:192] + independent[:192] + public[192:] + independent[192:]


def _language(task, rng, index):
    from tools.family_sources import prompt

    if task == "parcels":
        actor, city = _pool("deliveries", tuple(slots._GIVEN), tuple(slots._CITIES))[index]
        units = rng.randint(3, 60)
        record = {"recipient": actor, "city": city, "quantity": units}
        schema = dict(
            type="object",
            properties={
                k: dict(type="string" if isinstance(v, str) else "integer") for k, v in record.items()
            },
            required=list(record),
        )
        text = _wording(
            index,
            (
                f"Send {units} tickets to {actor} in {city}.",
                f"Recipient: {actor}. City: {city}. Quantity: {units}.",
            ),
            (
                f"{actor} ordered {units} tickets for delivery in {city}.",
                f"Please deliver {units} to {actor}, {city}.",
            ),
        )
        return prompt(
            "Return data as a JSON object with the following schema:\n" + json.dumps(schema),
            "Extract only the three required fields. " + text,
        ), record
    if task == "links":
        word = "-".join(_pool("links", tuple(_VERBS), tuple(_NOUNS), tuple(_ADJECTIVES))[index])
        address = f"support-{word}@example.org"
        query = _wording(
            index,
            ("Return this email address unchanged and nothing else.",),
            ("Write only this email address, exactly as given.",),
        )
        return query + "\n" + address, dict(text=address)
    japanese = (
        ("赤", "青", "黄色", "緑", "黒", "白", "紫", "茶色", "オレンジ", "ピンク", "灰色", "銀色")
        if task == "colours"
        else (
            "牛乳",
            "卵",
            "パン",
            "水",
            "塩",
            "米",
            "砂糖",
            "コーヒー",
            "チーズ",
            "ジュース",
            "バター",
            "ケーキ",
        )
    )
    english = (
        (
            "red",
            "blue",
            "yellow",
            "green",
            "black",
            "white",
            "purple",
            "brown",
            "orange",
            "pink",
            "gray",
            "silver",
        )
        if task == "colours"
        else (
            "milk",
            "eggs",
            "bread",
            "water",
            "salt",
            "rice",
            "sugar",
            "coffee",
            "cheese",
            "juice",
            "butter",
            "cake",
        )
    )
    order = _triplets()[index]
    names = [english[i] for i in order]
    data = ("、" if not _unseen(index) else ", ").join(japanese[i] for i in order)
    variants = [names[0] + ", " + names[1] + join + names[2] for join in (", ", ", and ", " and ")]
    return prompt("Translate to English.", data), [y for x in variants for y in (x, x[0].upper() + x[1:])]


@cache
def _triplets():
    from itertools import permutations

    values = list(permutations(range(12), 3))
    random.Random("ordered translation").shuffle(values)
    return values


def _remaining(slug, task, index, rng):
    if task in ("symbols", "definition", "verdict"):
        return _code(slug, task, rng, index)
    if task in ("module", "syntax"):
        return _module(task, rng, index)
    if task in ("parcels", "colours", "links", "menu"):
        return _language(task, rng, index)
    if task == "stack":
        return _stack(rng, index)
    if task in ("events", "years"):
        return _guards(slug, task, index, rng)
    if task == "intents":
        labels, rows = _intents()
        text, label = rows[index]
        options = [label] + rng.sample([k for k in labels if k != label], 11)
        rng.shuffle(options)
        ask = _wording(
            index,
            ("Classify this online-banking customer message into exactly one intent.",),
            ("Pick the one banking label that best fits this customer request.",),
        )
        return ask + " Reply with the label only.\nLabels: " + ", ".join(
            options
        ) + "\nMessage: " + text, dict(choice=label, options=options)
    raise ValueError(task)


def _follow(task, rng, index):
    if task in ("frames", "site", "history"):
        return _trace_follow(task, rng, index)
    if task in ("package", "dots", "import-map"):
        return _path_follow(task, rng, index)
    if task in ("owner", "ticket", "references", "camel"):
        return _judge_follow(task, rng, index)
    if task in ("outlook", "locations"):
        return _voice_follow(task, rng, index)
    return _translate_follow(task, rng, index)


def _trace_follow(task, rng, index):
    from tools import trace_questions as trace

    if task == "history":
        cities = rng.sample(slots._CITIES, 3)
        years = rng.sample(range(1510, 2026), 3)
        i = index % 3
        table = "\n".join(f"{n} | {y}" for n, y in zip(cities, years, strict=True))
        title, ask = _wording(
            index,
            (("Opened", "When did this site open in"),),
            (("Opening year", "What is the recorded year for"),),
        )
        return f"City | {title}\n{table}\n{ask} {cities[i]}? Reply with only the year.", dict(number=years[i])

    stems = (
        "beech clover clay drift feather grass grove hill iris leaf lemon mist orchid orange "
        "peak plum pond poppy rock sand sky star sun surf tide tulip violet water wheat wind"
    ).split()
    names = _pool("frame projects", tuple(stems), tuple(trace._SUFFIX))
    name = "".join(names[index]) if task == "frames" else "".join(names[index]) + "api"
    exc = tuple(trace._ERRORS)[index % len(trace._ERRORS)]
    root = trace._ROOTS[int(_unseen(index))]
    frames = []
    # Use non-overlapping line numbers above the range in the earlier TRACE collection.
    for i, action in enumerate(rng.sample(trace._ACTIONS, 2)):
        function = action + "_" + rng.choice(trace._OBJECTS)
        path = f"{name}/{rng.choice(trace._AREAS)}/{function}.py"
        line = (3200 if task == "frames" else 6000) + (index * 2 + i) * 317 % 2399
        frames.append((path, line, function))
    question = trace._trace(rng, name, frames, exc, root, tail=1)
    if task == "site":
        # The exception originates inside the project itself, with no trailing library frame.
        lines = question.splitlines()
        question = "\n".join(lines[:-4] + ["    return transform(payload)", lines[-1]])
    if _unseen(index):
        question = question.replace(
            "You triage Python tracebacks for a repair agent.",
            "Diagnose this Python failure for the project maintainer.",
        )
    return question, dict(path=path, line=line, category=trace._ERRORS[exc][0])


def _path_follow(task, rng, index):
    areas = tuple(
        "user app utils server tests tools scripts client ui common models modules api io tools2 run".split()
    )
    words = _pool("packages", areas, tuple(_VERBS), tuple(_NOUNS))
    if task == "package":
        files = [f"{area}/{verb}_{thing}.py" for area, verb, thing in words[4 * index : 4 * index + 4]]
        path = files[index % 4]
        query = _wording(
            index,
            ("Resolve this Python import to its repository file.",),
            ("Select the source that implements this import.",),
        )
        return (
            query
            + ' Return only JSON with the key "path".\nMention: '
            + path[:-3].replace("/", ".")
            + "\nCandidates:\n"
            + "\n".join("- " + name for name in files),
            dict(path=path),
        )
    area, verb, thing = words[504 * (4 if task == "dots" else 5) + index]
    module = f"{area}.{verb}_{thing}"
    if task == "dots":
        item = {"path": module}
        ask = _wording(
            index,
            ("Copy this JSON exactly. Output only JSON.",),
            ("Reproduce this JSON object without converting dotted names. Return JSON only.",),
        )
        return ask + "\n" + json.dumps(item), item
    # Require converting Python alias syntax to a module import request, not a file path.
    alias = rng.choice(_ADJECTIVES) + "_" + rng.choice(_NOUNS)
    ask = _wording(
        index,
        ("Convert this Python import into a JSON request.",),
        ("Extract the qualified module name and its alias as JSON.",),
    )
    return (
        ask + ' Use exactly {"path":"<dotted module>","alias":"<alias>"}. JSON only.\n'
        f"import {module} as {alias}",
        dict(path=module, alias=alias),
    )


def _judge_follow(task, rng, index):
    words = _pool("code", tuple(_VERBS), tuple(_ADJECTIVES), tuple(_NOUNS))
    if task == "ticket":
        owner, city = _pool("assignment", tuple(slots._GIVEN), tuple(slots._CITIES))[index]
        ticket = f"{city}-{(index * 37 + 115) % 997 + 100}"
        ask = _wording(
            index, (f"{owner} opened ticket {ticket}.",), (f"Ticket {ticket} was assigned to {owner}.",)
        )
        return (
            'Extract only the ticket ID. Reply with ONLY strict JSON: {"ticket":"<ID>"}\n' + ask,
            dict(ticket=ticket),
        )
    offset = ("owner", "references", "camel").index(task) * 504 + 2016
    name = "_".join(words[offset + index])
    if task == "owner":
        source, other = rng.sample(_NOUNS, 2)
        snippets = [
            f"--- {source}.py lines 10-11 ---\ndef {name}(item):\n    return item",
            f"--- {other}.py lines 30-31 ---\nfrom {source} import {name}\nresult = {name}(row)",
        ]
        if index % 2:
            snippets.reverse()
        query = _wording(index, ("Which file defines the function",), ("Where is the definition of",))
        return (
            "Answer with the file containing the function definition. Ignore imports and calls.\n"
            'Reply with ONLY strict JSON: {"decision":"answer","path":"<file>"}\n\n'
            f"Question: {query} `{name}`?\nEvidence:\n" + "\n".join(snippets),
            dict(decision="answer", path=source + ".py"),
        )
    if task == "references":
        query = _wording(
            index, ("Locate all references to the Python symbol",), ("Find every occurrence of the function",)
        )
        details = f"{query} `{name}` in this codebase."
        rule = "Use only the literal identifier."
    else:
        query = _wording(index, ("Find the class for",), ("Locate the class implementing",))
        details = query + " " + name.replace("_", " ") + "."
        name = name.title().replace("_", "")
        rule = (
            "Reconstruct the exact Python identifier from all the words in the description, using "
            "PascalCase (capitalize only each initial). Use only the literal name, without regex operators."
        )
    return (
        f"You write code-search regexes. {rule}\n"
        'Reply with ONLY strict JSON: {"pattern":"<identifier>"}\n\n' + details,
        dict(pattern=name),
    )


def _translate_follow(task, rng, index):
    from tools.family_sources import prompt

    city, count = _pool(task, tuple(slots._CITIES), tuple(range(5, 95)))[index]
    code = f"AB-{(index * 31 + 317) % 10000:04d}"
    if task == "orders":
        item = dict(order=code, units=count, destination=city)
        text = _wording(
            index,
            (f"Order {code} contains {count} units for {city}.",),
            (f"Destination: {city}. Order: {code}. Units: {count}.",),
        )
    elif task == "transit":
        item = dict(id=code, count=count)
        text = json.dumps(dict(reversed(item.items())) if _unseen(index) else item)
        return prompt("Translate to English.", text), dict(fenced_json=item)
    else:
        item = dict(code=code, quantity=count) if task == "numbers" else dict(city=city, total=count)
        text = json.dumps(dict(reversed(item.items())) if _unseen(index) else item)
        if task == "pairs":
            return text, dict(fenced_json=item)
    schema = dict(
        type="object",
        required=list(item),
        additionalProperties=False,
        properties={k: dict(type="string" if isinstance(v, str) else "integer") for k, v in item.items()},
    )
    return prompt(
        "Return data as a JSON object with the following schema:\n" + json.dumps(schema), text
    ), dict(fenced_json=item)


def _voice_follow(task, rng, index):
    if task == "locations":
        names = rng.sample(slots._GIVEN, 4)
        cities = rng.sample(slots._CITIES, 4)
        i = index % 4
        if _unseen(index):
            text = " ".join(f"{n} lives in {c}." for n, c in zip(names, cities, strict=True))
            ask = f"Where does {names[i]} live? Reply with just the city name."
        else:
            text = "\n".join(f"{n} works in {c}." for n, c in zip(names, cities, strict=True))
            ask = f"Which city does {names[i]} work in? Answer in one word."
        return text + "\n" + ask, dict(choice=cities[i], options=cities)
    dates = ("this weekend", "next week", "next month", "this week", *(f"this {d}" for d in slots._DAYS))
    if index < 24 or index >= 456:
        # Preserve the measured discovery prompts. The older MASSIVE weather
        # task also used some of these cities, so keep every one out of trials.
        city, date = _pool("outlook", tuple(n.lower() for n in slots._CITIES), dates)[index]
    else:
        cities = _OUTLOOK_CITIES[20:] if _unseen(index) else _OUTLOOK_CITIES[:20]
        local = 192 + index % 24 if index >= 408 else index - (216 if _unseen(index) else 24)
        city, date = _pool("weather cities", cities, dates)[local]
    query = _wording(
        index,
        ("will it rain in", "how is the weather in"),
        ("what is the forecast for", "is it going to snow in"),
    )
    return (
        "Parse the voice request into one JSON frame in mention order. "
        'Use {"intent":"...","slots":[{"type":"...","value":"..."}]}. '
        "Choose weather_query, alarm_set or calendar_set. Use place_name and date slots. "
        "Keep exact wording. Output only JSON.\n" + f"{query} {city} {date}",
        {
            "intent": "weather_query",
            "slots": [{"type": "place_name", "value": city}, {"type": "date", "value": date}],
        },
    )
