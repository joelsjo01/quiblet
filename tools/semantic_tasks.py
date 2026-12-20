"""Fresh training-only probes. Discovery never uses either qualification panel."""

import json
import random
import re
from functools import cache
from hashlib import sha256
from itertools import product
from pathlib import Path

from tools import fetch_specialization as fetch

VOICE_URL = (
    "https://huggingface.co/datasets/mikan-research/massive-distill/resolve/"
    "4afdbfd572cd01d00da676444f8366f423371b72/massive/golden.jsonl"
)
VOICE_FILE = Path(__file__).resolve().parents[1] / "data/cache/benchmarks/massive-golden-4afdbfd.jsonl"
VOICE_PIN = dict(bytes=562111, sha256="97c584147ddd8da7ff8501468991d128dcc12913a530da562f31db753cefc09f")
INTENTS = (
    "calendar_set",
    "play_music",
    "weather_query",
    "news_query",
    "email_sendemail",
    "datetime_query",
    "social_post",
    "cooking_recipe",
)
WORDS = (
    "red gold blue pink brown green cyan teal violet peach white black bronze silver lime gray "
    "navy plum olive tan mint ruby beige amber"
).split()
NAMES = (
    "Mary Jane Alex Peter Paul Susan Oliver Mia Adam Juan Chen Alexia Lucia Lucas Grace "
    "Isabelle Tomas Nina David Jorge Bob Charlie Emma Daniel Matt Julie Carlos Maya Arun Ravi Tom"
).split()


@cache
def voice():
    # Amazon MASSIVE (English, CC BY 4.0), reprompted from Mikan's public copy.
    fetch._verify(VOICE_FILE, VOICE_PIN)
    data = [json.loads(s) for s in VOICE_FILE.read_text().splitlines()]
    random.Random("voice-intents-20261220").shuffle(data)
    groups = {k: [] for k in INTENTS}
    used = set()
    for row in data:
        raw = row["text"].strip()
        key = " ".join(re.findall(r"\w+", raw.casefold()))
        if row["label"] in groups and key not in used and len(raw.split()) >= 3:
            groups[row["label"]].append(raw)
            used.add(key)
    if min(map(len, groups.values())) < 63:
        raise ValueError({k: len(v) for k, v in groups.items()})
    return groups


def second(index):
    return 216 <= index < 408 or 432 <= index < 456 or 480 <= index < 504


@cache
def shuffled(slug, task, values):
    values = list(values)
    random.Random(f"semantic/{slug}/{task}/v1").shuffle(values)
    return tuple(values)


# Fresh record questions reserve a non-overlapping slice per pilot target.
RECORD_SLUGS = (
    "evidence-judge-135",
    "evidence-judge-360",
    "search-hit-ranker-135",
    "trace-reindex",
    "translate-cross",
    "shisa",
    "enjp",
)


@cache
def record_pool(task):
    from tools.agent_tasks import _AREAS, _ITEMS, _VERBS

    payloads = tuple(product(_VERBS, _AREAS, _ITEMS))
    reserved = set()
    for slug in RECORD_SLUGS:
        order = shuffled(slug, task, payloads)
        reserved.update(order[:24])
        reserved.update(order[456:504])
    return [x for x in shuffled("record-trials", task, payloads) if x not in reserved]


@cache
def fresh_sums():
    # Keep every discovery question. Use the same one-digit addition domain
    # while excluding every equation that occurs in the weather case.
    from tools.constructed_tasks import example as controlled

    earlier = shuffled("numbers-v3", "more", tuple(product(range(12, 89), range(2, 10))))
    reserved = set(earlier[:24] + earlier[456:504])
    for i in range(504):
        a, op, b = controlled("weather-digits", "sums", i)[1]["equation"]
        if op == "+":
            reserved.add((a, b))
    values = tuple(x for x in product(range(10, 100), range(1, 10)) if x not in reserved)
    return shuffled("arithmetic-v4", "more", values)


def example(slug, task, i):
    if not 0 <= i < 504:
        raise ValueError("Out of range")
    rng = random.Random(f"semantic/{slug}/{task}/{i}")
    new = second(i)
    key = sha256(f"book/{slug}/{task}".encode()).hexdigest()[:4].upper() + f"-{(741 * i + 113) % 1009:04d}"
    name, other = rng.sample(NAMES, 2)
    if task in ("case-number", "parcel-code", "module-file", "find-hit"):
        if task in ("case-number", "parcel-code"):
            field = "ticket" if task == "case-number" else "tracking"
            prefix = rng.choice(("Mint", "Cocoa", "Lime", "Iron", "Jade", "Pearl", "Maple"))
            value = prefix + str(int(sha256(slug.encode()).hexdigest()[:3], 16) * 1000 + i)
            lead = f"My {field} is {value}." if not new else f"The {field} is {value}."
            return (
                f"Extract the {field} from the message. Return only a JSON object with a "
                f"single string field named {field}.\nMessage: {lead}",
                {field: value},
            )
        from tools.agent_tasks import _AREAS, _ITEMS, _VERBS

        a, b, c = shuffled(slug, task, tuple(product(_VERBS, _AREAS, _ITEMS)))[i]
        file = f"{b}_{c}.py"
        fn = f"{a}_{b}_{c}"
        if task == "module-file":
            heading = "# " + file if not new else "# File: " + file
            return (
                'Extract the source filename. Return only JSON {"path":"..."}.\n'
                f"{heading}\ndef {fn}(x): return x",
                dict(path=file),
            )
        ix = i % 2
        lines = [f"def {fn}(x): return x", f"print({fn}(data))"][:: 1 - 2 * ix]
        lead = "Select the definition." if not new else "Which hit defines this function?"
        return (
            lead + ' Reply with ONLY strict JSON: {"choice": <hit index>}\n'
            f"Symbol: {fn}\nHits:\n[0] {lines[0]}\n[1] {lines[1]}",
            dict(choice=ix),
        )
    if task in ("less", "times", "more"):
        op = dict(less="-", times="*", more="+")[task]
        values = tuple(product(range(12, 89), range(2, 10)))
        a, b = (
            fresh_sums()[i - 24]
            if task == "more" and 24 <= i < 456
            else shuffled("numbers-v3", task, values)[i]
        )
        lead = ("Compute", "Calculate", "Solve", "Evaluate")[i % 2 + 2 * new]
        return (
            f"{lead} {a} {op} {b}. Output just the result as an integer.",
            dict(equation=[a, op, b], result={"+": a + b, "-": a - b, "*": a * b}[op]),
        )
    if task in ("references", "camel", "function-key", "mapping", "event-log"):
        from tools.agent_tasks import _AREAS, _ITEMS, _VERBS

        a, b, c = shuffled(slug, task, tuple(product(_VERBS, _AREAS, _ITEMS)))[i]
        word = f"{a}_{b}_{c}"
        if task in ("references", "camel"):
            query = (
                f"Locate all references to the Python symbol `{word}` in this codebase."
                if not new
                else f"Find every use of `{word}` in this repository."
            )
            if task == "camel":
                query = f"Return the PascalCase Python class name for {a} {b} {c}."
                word = word.title().replace("_", "")
            return (
                "You write code-search regexes. Use only the literal identifier. "
                'Reply with ONLY strict JSON: {"pattern":"<identifier>"}\n\n' + query,
                {"pattern": word},
            )
        if task == "mapping":
            row = dict(name=word, file=f"{b}/{c}.py", tag=a)
        elif task == "event-log":
            row = dict(task=word, details=dict(event=a, area=b, outcome=c))
        else:
            row = dict(source=word, owner=name, retries=i % 3, done=bool(i % 2))
        ask = (
            "Copy this JSON object. Return JSON only."
            if not new
            else "Reproduce this record exactly, including all fields. Output JSON only."
        )
        return ask + "\n" + json.dumps(row), row
    if task == "weather":
        from tools.expansion_tasks import example as original

        return original(slug, task, i)
    if task in ("decide", "declaration", "source-file"):
        from tools.agent_tasks import _AREAS, _ITEMS, _VERBS

        verb, area, obj = shuffled(slug, task, tuple(product(_VERBS, _AREAS, _ITEMS)))[i]
        fn = "_".join((verb, area, obj))
        path = rng.choice((area, obj, verb)) + "_" + key[-4:] + ".py"
        line = f"def {fn}(value): return value"
        hint = "Which file defines" if not new else "Where is the definition of"
        if task == "source-file":
            return (
                f'{hint} {fn}? Respond only with JSON {{"path":"..."}}.\nFile: {path}\n{line}',
                {"path": path},
            )
        have = i % 2 == 0 or task == "declaration"
        if not have:
            line = f"print({fn}(data))"
        prompt = (
            f'{hint} {fn}? If defined, reply with only JSON {{"decision":"answer","path":"<file>"}}. '
            f'If there is only a call, reply with {{"decision":"continue"}}.\nEvidence:\n{path}: {line}'
        )
        return prompt, dict(decision="answer", path=path) if have else dict(decision="continue")
    if task in ("total", "subtract", "product"):
        # A task gets one partition for the whole queue. Each operand pair occurs once.
        op = dict(total="+", subtract="-", product="*")[task]
        values = tuple(product(range(11, 99), range(2, 10)))
        a, b = shuffled("arithmetic-v2", task, values)[i]
        lead = ("Calculate", "Compute", "Evaluate", "Solve")[i % 2 + 2 * new]
        return (
            f"{lead} {a} {op} {b}. Give just the result.",
            dict(equation=[a, op, b], result={"+": a + b, "-": a - b, "*": a * b}[op]),
        )
    if task in ("voice", "action", "intent-json"):
        label = INTENTS[i % len(INTENTS)]
        msg = voice()[label][i // len(INTENTS)]
        options = rng.sample(INTENTS, len(INTENTS))
        lead = (
            "Identify the intent of the following voice command."
            if not new
            else "Classify the spoken request by the action the user wants."
        )
        ask = lead + " Choose one of " + ", ".join(options) + ". "
        if task == "voice":
            return ask + "Return just the intent label.\n" + msg, dict(choice=label, options=options)
        if task == "intent-json":
            return (
                ask + 'Give JSON {"intent":"..."}, bare or in one JSON code block.\n' + msg,
                dict(fenced_json=dict(intent=label)),
            )
        return ask + 'Return only JSON {"intent":"..."}.\n' + msg, dict(intent=label)
    if task in ("owner", "object", "label-id", "invoice-id", "closed", "record", "fixed"):
        from tools.agent_tasks import _AREAS, _ITEMS, _VERBS

        if task in ("closed", "record", "fixed") and 24 <= i < 456:
            verb, area, obj = record_pool(task)[432 * RECORD_SLUGS.index(slug) + i - 24]
        else:
            verb, area, obj = shuffled(slug, task, tuple(product(_VERBS, _AREAS, _ITEMS)))[i]
        symbol = f"{verb}_{area}_{obj}"
        if task in ("owner", "object"):
            field = "path" if task == "owner" else "pattern"
            target = f"{area}_{obj}_{verb}.py" if task == "owner" else symbol
            snippet = (
                f"# {target}\ndef {symbol}(x): return x"
                if task == "owner"
                else f"def {symbol}(x):\n    return x"
            )
            what = "source filename" if task == "owner" else "function name"
            ask = "Extract the" if not new else "Read this snippet and give the"
            return (f'{ask} {what}. Return only JSON {{"{field}":"..."}}.\n{snippet}', {field: target})
        if task in ("label-id", "invoice-id"):
            code = str(int(sha256(slug.encode()).hexdigest()[:3], 16) * 1000 + i)
            field = "ticket" if task == "label-id" else "invoice"
            text = f"My {field} is {code}." if not new else f"Support desk: the {field} number is {code}."
            return (
                f"Extract the {field} from the message. Return only a JSON object with a "
                f"single string field named {field}.\nMessage: {text}",
                {field: code},
            )
        if task == "closed":
            record = {"closed": bool(i % 2), "slug": symbol}
        elif task == "fixed":
            record = {"item": area, "code": key}
        else:
            record = {"owner": name, "module": symbol}
        instruction = (
            "Copy this JSON record exactly. Return only JSON."
            if not new
            else "Reproduce the following JSON object without changes. Output JSON only."
        )
        return instruction + "\n" + json.dumps(record), record
    if task in ("add", "minus", "multiply"):
        op = dict(add="+", minus="-", multiply="*")[task]
        values = tuple(product(range(12, 89), range(2, 10)))
        a, b = shuffled(slug, task, values)[i]
        lead = ("Calculate", "Compute", "Evaluate", "Solve")[i % 2 + 2 * new]
        return (
            f"{lead} {a} {op} {b}. Output just the result.",
            dict(equation=[a, op, b], result={"+": a + b, "-": a - b, "*": a * b}[op]),
        )
    if task == "quantity":
        n = 100 + (i * 191 + 17) % 887
        word = rng.choice(("pens", "toys", "phones", "crates", "books", "cups", "notebooks", "boxes"))
        q = (
            f"{name} ordered {n} {word} and {other} ordered {n + 29} {word}."
            if not new
            else f"Orders received today\n{other} | {n + 29} {word}\n{name} | {n} {word}"
        )
        ask = rng.choice((name, other))
        return f"{q}\nHow many {word} did {ask} order? Give only the integer.", dict(
            number=n if ask == name else n + 29
        )
    if task in ("assign", "before", "location"):
        options = rng.sample(WORDS if task == "assign" else NAMES, 4)
        ix = rng.randrange(4)
        if task == "assign":
            people = rng.sample(NAMES, 4)
            terms = [
                (f"{who} wears {w}." if not new else f"{who}'s shirt is {w}.")
                for who, w in zip(people, options, strict=True)
            ]
            ask = "What color is " + people[ix] + "'s shirt?"
        elif task == "before":
            terms = [
                ("The finish order was " if not new else "Ranking from first to last: ")
                + ", ".join(options)
                + "."
            ]
            ix = rng.randrange(3)
            ask = (
                ("Who came just before " if not new else "Who finished immediately ahead of ")
                + options[ix + 1]
                + "?"
            )
        else:
            places = rng.sample(
                "Paris Oslo Rome Lima Cairo Vienna Milan Tokyo London Delhi Boston Berlin".split(), 4
            )
            terms = [
                (f"{who} lives in {place}." if not new else f"{place} is home to {who}.")
                for who, place in zip(options, places, strict=True)
            ]
            ask = f"Who lives in {places[ix]}?"
        return " ".join(terms) + " " + ask + " Answer in one word.", dict(choice=options[ix], options=options)
    if task == "passcode":
        text = f"Account for {name}: {key}" if not new else f"User {name}\nAccount ID = {key}"
        return text + "\nWhat is the account ID? Return only the ID.", dict(text=key)
    if task == "retain":
        vals = rng.sample(WORDS, 5)
        pos = rng.choice((0, -1))
        direction = "first" if pos == 0 else "last"
        q = (
            f"Give just the {direction} word from this list: " + ", ".join(vals)
            if not new
            else "Sequence: " + " | ".join(vals) + f"\nOutput only the {direction} term."
        )
        return q, dict(choice=vals[pos], options=vals)
    raise ValueError(task)
