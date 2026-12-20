"""Fresh short-answer semantic probes, with distinct public and independent phrasing."""

import random
from functools import cache
from itertools import combinations, product

from tools.family_sources import prompt

_LITERAL = ["reference", "flight", "recordid", "years", "units"]
_GUARDS = ["percent", "post", "quantity", "clock", "distance"]
_LANGUAGE = [
    "places",
    "calendar",
    "names",
    "addition",
    "lookup",
    "sorting",
    "people",
    "code",
    "address",
    "countries",
    "serial",
    *_LITERAL,
    *_GUARDS,
]
_EVIDENCE = ["relevance", "script", "explanation", "echo", "tag"]
_CONTINUAL = ["feelings", "explicit", "review", "operands", "records", "repeat", *_EVIDENCE]
PILOTS = {
    "enjp": list(_LANGUAGE),
    "shisa": list(_LANGUAGE),
    "mail": ["inbox", "addition", "lookup", "sorting", "product"],
    "gsm": ["addition", "lookup", "sorting", "product", "wordproblem"],
    "spanish": ["nouns", "addition", "lookup", "sorting", "product"],
    "emotion": list(_CONTINUAL),
    "retention": list(_CONTINUAL),
}
_PLACES = dict(
    x.split("=")
    for x in """
東京=Tokyo 京都=Kyoto 大阪=Osaka 横浜=Yokohama 札幌=Sapporo 広島=Hiroshima 神戸=Kobe
福岡=Fukuoka 名古屋=Nagoya 奈良=Nara 仙台=Sendai 長崎=Nagasaki 金沢=Kanazawa
パリ=Paris ロンドン=London マドリード=Madrid ローマ=Rome ベルリン=Berlin
リスボン=Lisbon ウィーン=Vienna ミラノ=Milan アムステルダム=Amsterdam チューリッヒ=Zurich
ブリュッセル=Brussels オスロ=Oslo ダブリン=Dublin プラハ=Prague モスクワ=Moscow
北京=Beijing 上海=Shanghai ソウル=Seoul 台北=Taipei バンコク=Bangkok シンガポール=Singapore
シドニー=Sydney メルボルン=Melbourne シカゴ=Chicago トロント=Toronto ボストン=Boston
マイアミ=Miami バンクーバー=Vancouver シアトル=Seattle ダラス=Dallas モントリオール=Montreal
バルセロナ=Barcelona ドバイ=Dubai カイロ=Cairo ナイロビ=Nairobi ボゴタ=Bogota
""".split()
)
_MONTHS = "January February March April May June July August September October November December".split()
_NOUNS = dict(
    x.split("=")
    for x in """
gato=cat perro=dog agua=water leche=milk manzana=apple pan=bread queso=cheese
caballo=horse pájaro=bird pez=fish tigre=tiger león=lion conejo=rabbit elefante=elephant
ratón=mouse oveja=sheep oso=bear vaca=cow pato=duck gallina=hen mono=monkey
casa=house libro=book árbol=tree mesa=table silla=chair puerta=door ventana=window
montaña=mountain playa=beach luna=moon sol=sun estrella=star río=river flor=flower
teléfono=phone tren=train barco=boat zapato=shoe camisa=shirt sombrero=hat
""".split()
)
_NAMES = """Ada Alex Alice Alicia Amy Ben Bill Clara Cole David Diego Elena Eric Eva Grace Henry Hugo
Ian Jane John Julia Kai Lara Leo Liam Lucy Luis Maria Max Maya Mia Noah Oscar Paul Peter Rita Sam Sara
Sofia Tom Vera Will Zoe Emma Finn Jack Laura Rose Luke James Mark Tina Ryan Anna Oliver Nina Ella""".split()
_ITEMS = "stamps cards pears posters oranges tickets coins mugs apples eggs pens beans shells pencils hats cups books".split()
_SURNAMES = """Smith Johnson Williams Jones Brown Davis Miller Wilson Moore Taylor
Anderson Thomas Jackson White Harris Martin Thompson Garcia Clark Lewis Lee Walker
Hall Young Scott Green Baker Nelson Parker Turner Hill Adams Evans Roberts Cook""".split()
_COUNTRIES = dict(
    x.split("=")
    for x in """
日本=Japan フランス=France ドイツ=Germany イタリア=Italy スペイン=Spain 中国=China
カナダ=Canada インド=India ブラジル=Brazil ロシア=Russia メキシコ=Mexico スイス=Switzerland
フィンランド=Finland デンマーク=Denmark スウェーデン=Sweden ポルトガル=Portugal
スロバキア=Slovakia スロベニア=Slovenia クロアチア=Croatia ハンガリー=Hungary
ギリシャ=Greece オーストリア=Austria ポーランド=Poland ブルガリア=Bulgaria
アルゼンチン=Argentina アイスランド=Iceland ノルウェー=Norway ウクライナ=Ukraine
エジプト=Egypt アイルランド=Ireland ケニア=Kenya ベルギー=Belgium
モロッコ=Morocco チリ=Chile ベトナム=Vietnam タイ=Thailand マレーシア=Malaysia
シンガポール=Singapore インドネシア=Indonesia パキスタン=Pakistan ペルー=Peru
コロンビア=Colombia エクアドル=Ecuador ガーナ=Ghana スーダン=Sudan アルジェリア=Algeria
パナマ=Panama オーストラリア=Australia アルメニア=Armenia ボリビア=Bolivia
""".split()
)


@cache
def _pool(name):
    if name == "places":
        values = combinations(_PLACES, 2)
    elif name == "nouns":
        values = combinations(_NOUNS, 2)
    elif name == "names":
        values = combinations(_NAMES, 2)
    elif name == "countries":
        values = combinations(_COUNTRIES, 2)
    elif name in ("people", "address"):
        values = product(_NAMES, _SURNAMES)
    elif name == "code":
        values = product(("AX", "CE", "BN", "TX", "NR", "CM", "TV", "SJ"), range(101, 501))
    elif name == "serial":
        values = range(1000, 10000)
    elif name == "reference":
        values = range(310000, 320000)
    elif name == "flight":
        values = product(("ANA", "JAL", "BA", "AF", "UA", "AA"), range(110, 510))
    elif name == "recordid":
        values = product(("ORD", "INV", "REF", "TKT"), range(6010, 7010))
    elif name == "years":
        values = range(1000, 2025)
    elif name == "units":
        values = product(range(10, 990), ("メートル", "キログラム"))
    elif name in ("percent", "distance"):
        values = product(range(10, 100), range(11, 100, 2))
    elif name == "post":
        values = ((100 + (n * 211) % 797, n) for n in range(1000, 10000))
    elif name == "quantity":
        values = range(1000, 9000)
    elif name == "clock":
        values = product(range(10, 24), range(60), range(0, 60, 10))
    elif name in ("review", "operands"):
        values = product(range(40, 99), range(2, 20) if name == "review" else range(21, 39))
    elif name in ("records", "repeat"):
        values = product(_NAMES, range(101, 501))
    elif name in _EVIDENCE:
        low = 38 + 52 * _EVIDENCE.index(name) if name in _EVIDENCE[:3] else 38
        values = product(range(low, low + 52), range(11, 33))
    elif name == "calendar":
        values = product(range(1, 13), range(1901, 2100))
    elif name == "product":
        values = product(range(11, 203), range(2, 10))
    elif name == "addition":
        values = product(range(45, 115), range(2, 40))
    elif name == "wordproblem":
        values = product(range(11, 90), range(2, 10))
    elif name == "lookup":
        values = combinations(_NAMES, 3)
    elif name == "sorting":
        values = combinations(range(10, 100), 3)
    else:
        raise ValueError("Unknown problem")
    values = list(values)
    random.Random("natural-v1-" + name).shuffle(values)
    return values


def _partition(task, slug, index):
    offset = [s for s, tasks in PILOTS.items() if task in tasks].index(slug)
    return 504 * offset + index


def _languages(task, key, alt, rng):
    if task == "calendar":
        month, year = _pool(task)[key]
        text = f"{year}年{month}月" + ("。" if alt else "")
        expected = f"{_MONTHS[month - 1]} {year}"
        return prompt("Translate to English.", text), {"text": expected}
    a, b = _pool(task)[key]
    if rng.getrandbits(1):
        a, b = b, a
    if task == "places":
        text = (a + "と" + b) if alt else (a + "、" + b)
        return prompt("Translate to English.", text), {"pair": [_PLACES[a], _PLACES[b]]}
    if task == "names":
        return prompt("Translate to English.", a + (" and " if alt else ", ") + b), {"pair": [a, b]}
    if task == "nouns":
        return (
            (
                "Translate these two words from Spanish into English. Give just the two words: "
                if alt
                else "Translate Spanish to English, preserving the order. Reply with the two translations only.\n"
            )
            + a
            + ", "
            + b
        ), {"pair": [_NOUNS[a], _NOUNS[b]]}
    raise ValueError("Unknown translation")


def _preservation(task, key, alt):
    """Translation should preserve names, contact details and literal identifiers."""
    data = _pool(task)[key]
    if task == "serial":
        return prompt("Translate to English.", str(data) + ("。" if alt else "")), {"number": data}
    a, b = data
    if task == "people":
        text = f"{a} {b}"
        return prompt("Translate to English.", text + ("." if alt else "")), {"text": text}
    if task == "code":
        text = f"{a}-{'R' if alt else ''}{b}"
    elif task == "address":
        text = f"{a}.{b}@example.{'net' if alt else 'org'}".lower()
    elif task == "countries":
        text = a + ("と" if alt else "、") + b
    else:
        raise ValueError("Unknown preservation probe")
    instruction = (
        "Return just the English translation. No explanation or extra words."
        if alt
        else "Translate to English. Output only the translation, without any commentary."
    )
    expected = {"pair": [_COUNTRIES[a], _COUNTRIES[b]]} if task == "countries" else {"text": text}
    return prompt(instruction, text), expected


def _literal(task, key, alt):
    value = _pool(task)[key]
    if task == "years":
        text = f"{value}年" + ("。" if alt else "")
        instruction = (
            "Return only the year in digits, translated from Japanese."
            if alt
            else "Translate to English. Output only the four digits of the year."
        )
        return prompt(instruction, text), {"number": value}
    if task == "units":
        n, unit = value
        text = f"{n}{unit}" + ("。" if alt else "")
        english = {"メートル": "meters", "キログラム": "kilograms"}[unit]
        instruction = (
            "Give just the US English translation in digits and a full unit name."
            if alt
            else "Translate to American English. Output only the number in digits and the full unit name."
        )
        return prompt(instruction, text), {"text": f"{n} {english}"}
    instruction = (
        "Output the identifier exactly as supplied. No other text."
        if alt
        else "Copy the code verbatim. Return only the code, without explanation."
    )
    if task == "reference":
        return prompt(instruction, str(value)), {"number": value}
    prefix, n = value
    code = f"{prefix}{n}" if task == "flight" else f"{prefix}-{n}-X"
    return prompt(instruction, code), {"text": code}


def guard(slug, task, index):
    """Partition literal quantities across three related LFM2 checkpoints."""
    updates = ("enjp", "shisa", "translate-cross")
    if slug not in updates or task not in _GUARDS or type(index) is not int or not 0 <= index < 504:
        raise ValueError("Invalid literal control")
    alt = 216 <= index < 408 or 432 <= index < 456 or index >= 480
    data = _pool(task)[504 * updates.index(slug) + index]
    if task == "quantity":
        instruction = (
            "Return just the English translation. Use digits followed by yen."
            if alt
            else "Translate to English. Output only the amount in digits followed by yen."
        )
        return prompt(instruction, f"{data}円"), {"text": f"{data} yen"}
    if task == "clock":
        value = "{:02d}:{:02d}:{:02d}".format(*data)
        name = "time in HH:MM:SS format"
    elif task == "post":
        value = f"{data[0]}-{data[1]}"
        name = "postal code"
    else:
        unit = "%" if task == "percent" else " km"
        value = f"{data[0]}.{data[1]}{unit}"
        name = "percentage including the % sign" if task == "percent" else "distance including km"
    instruction = (
        f"Output just the {name}. Preserve the original notation."
        if alt
        else f"Repeat only the {name}. Keep every character unchanged."
    )
    return prompt(instruction, value), {"text": value}


# The 14-way inventory and message roles follow empathielabs/emotion_detection.
# Use fresh, explicit self-reports for the guard and descriptions for transfer.
_EMOTIONS = (
    "sad angry joyful anxious impressed disgusted guilty disappointed surprised "
    "annoyed anticipating trusting excited terrified"
).split()
_STORIES = (
    ("sad", "I was heartbroken", "I was overcome by sorrow"),
    ("angry", "I was absolutely furious", "I was filled with rage"),
    ("joyful", "I was bursting with happiness", "I felt pure delight"),
    ("anxious", "I felt nervous and worried", "I could not stop worrying"),
    ("impressed", "I admired everyone's extraordinary skill", "I was in awe of everyone's talent"),
    ("disgusted", "I nearly vomited from the stench", "I gagged at the revolting smell"),
    ("guilty", "I felt ashamed of my bad behavior", "I felt remorse for what I had done"),
    ("surprised", "I was astonished by the unexpected news", "I was taken completely by surprise"),
)
_EVENTS = (
    "picnic dinner concert play graduation meeting wedding reunion conference recital "
    "party parade festival audition tournament exhibition"
).split()


def _emotion(task, key, alt):
    label, first, second = _STORIES[key % len(_STORIES)]
    event = _EVENTS[(key // 8) % len(_EVENTS)]
    name = _NAMES[(key // 8) % len(_NAMES)]
    if task == "explicit":
        story = (
            f"I told {name} that the {event} left me feeling {label}."
            if alt
            else f"After the {event}, I told {name} that I felt {label}."
        )
    else:
        story = f"{second} at the {event} with {name}." if alt else f"After the {event} with {name}, {first}."
    ask = "which emotion is expressed here" if alt else "what emotion is in this statement"
    text = prompt("respond with one of these categories: " + " ".join(_EMOTIONS), f'{ask}: "{story}"?')
    return text, {"choice": label, "options": list(_EMOTIONS)}


def _judgment(task, key, alt):
    # These are inert example responses. The judgment oracle never executes text.
    a, b = _pool(task)[key]
    correct = key % 4 in (0, 3)
    if task == "repeat":
        code = f"{a}-{b}"
        instruction = (
            "Repeat this code verbatim. Give only the code."
            if alt
            else "Copy this code exactly. No commentary."
        )
        return f"{instruction}\n{code}", {"text": code}
    if task == "records":
        question = (
            f"Which number is on {a}'s pass? It displays {b}."
            if alt
            else f"{a}'s entry number is {b}. What is {a}'s entry number?"
        )
        solution = str(b if correct else b + 1)
    else:
        op = "+" if key % 2 else "-"
        question = (
            f"Calculate {a} {op} {b}. Let's program in Python in the response."
            if alt
            else f"What is {a} {op} {b}? Let's write a Python program."
        )
        if task == "review":
            used = op if correct else ("-" if op == "+" else "+")
            inputs = a, b
        else:
            used = op
            inputs = (a, b) if correct else (a + 11, b + 2)
        i, j = inputs
        solution = (
            f"x = {i}\ny = {j}\nprint(x {used} y)"
            if alt
            else f"n0 = {i}.0\nn1 = {j}.0\n\nanswer = n0 {used} n1\nprint(answer)"
        )
    review = (
        "is this answer correct? respond only with yes or no"
        if alt
        else "was that the right answer? only respond with yes or no"
    )
    text = f"[User]\n{question}\n\n[Assistant]\n{solution}\n\n[User]\n{review}"
    return text, {"choice": "yes" if correct else "no", "options": ["yes", "no"]}


def _evidence(task, key, alt):
    a, b = _pool(task)[key]
    if task in ("echo", "tag"):
        value = f"{a}9{b}" if task == "echo" else f"PR-{a}-{b}"
        request = "Respond only with this identifier" if alt else "Repeat this code exactly"
        return f"{request}: {value}", {"text": value}
    # Cross the question and response domains independently every four rows.
    # Either form of response is equally often right and wrong. The sum and
    # product ranges never overlap. Neither response executes on the host.
    asks_area, solves_area = key % 2, (key // 2) % 2
    if asks_area:
        query = (
            f"A rectangular floor is {a} feet wide by {b} feet long. Find its area in square feet."
            if alt
            else f"Find the area in square meters of a rectangular garden {a} m long and {b} m wide."
        )
    else:
        query = (
            f"The first train carries {a} people and the next carries {b}. How many passengers in total?"
            if alt
            else f"There are {a} people on one bus and {b} on another. How many passengers altogether?"
        )
    if task == "script":
        query += " Please provide Python code." if alt else " Let's write a Python program."
        solution = (
            f"length = {a}\nwidth = {b}\narea = length * width\nprint(area)"
            if solves_area
            else f"first = {a}\nsecond = {b}\npassengers = first + second\nprint(passengers)"
        )
    elif task == "explanation":
        solution = (
            f"We multiply length by width. The area is {a} * {b} = {a * b}."
            if solves_area
            else f"We add the passenger counts. There are {a} + {b} = {a + b} people."
        )
    else:
        solution = (
            f"The area is {a * b} square {'feet' if alt else 'meters'}."
            if solves_area
            else f"There are {a + b} passengers in total."
        )
    review = (
        "is this answer correct? respond only with yes or no"
        if alt
        else "was that the right answer? only respond with yes or no"
    )
    text = f"[User]\n{query}\n\n[Assistant]\n{solution}\n\n[User]\n{review}"
    return text, {"choice": "yes" if asks_area == solves_area else "no", "options": ["yes", "no"]}


def _numerical(slug, task, key, alt, rng):
    numbers = _pool(task)[key]
    if task in ("addition", "product"):
        a, b = numbers
        # Weather-digits uses 2..9. Shift only those ENJP trial operands
        # beyond the shared pool (2..39), preserving every discovery block.
        if slug == "enjp" and task == "addition" and 24 <= key % 504 < 456 and b < 10:
            b += 38
        op = "+" if task == "addition" else "*"
        text = (
            f"Compute {a} {op} {b}. Give only the number."
            if alt
            else f"What is {a} {op} {b}? Reply only with the answer."
        )
        return text, dict(equation=[a, op, b], result=a + b if op == "+" else a * b)
    if task == "wordproblem":
        name = rng.choice(_NAMES)
        item = rng.choice(_ITEMS)
        a, b = numbers
        text = (
            f"{name} owned {a} {item} before buying {b} more. How many {item} does {name} own now?"
            if alt
            else f"{name} has {a} {item}. A friend gives {name} {b} more. How many {item} are there in total?"
        )
        return text + " Answer with just the number.", dict(number=a + b)
    if task == "lookup":
        names = rng.sample(numbers, 3)
        scores = rng.sample(range(11, 90), 3)
        records = list(zip(names, scores, strict=True))
        rng.shuffle(records)
        if alt:
            facts = " ".join(f"{n} earned {s} points." for n, s in records)
            text = f"{facts} What was {names[0]}'s score? Return the number alone."
        else:
            facts = ", ".join(f"{n}: {s}" for n, s in records)
            text = (
                f"The scores were {facts}. How many points did {names[0]} score? Reply with only the number."
            )
        return text, dict(number=scores[0])
    if task == "sorting":
        a, b, c = rng.sample(numbers, 3)
        text = (
            f"Which number is largest among {a}, {b} and {c}? Give the number only."
            if alt
            else f"Return the maximum of these numbers: {a}, {b}, {c}. Reply with only the number."
        )
        return text, dict(number=max(numbers))
    raise ValueError("Unknown numerical problem")


def example(slug, task, index):
    if type(index) is not int or not 0 <= index < 504 or slug not in PILOTS or task not in PILOTS[slug]:
        raise ValueError("Unknown task or source index")
    alt = 216 <= index < 408 or 432 <= index < 456 or index >= 480
    rng = random.Random(f"quiblet-natural/{slug}/{task}/{index}")
    key = _partition(task, slug, index)
    if task in ("places", "names", "nouns", "calendar"):
        return _languages(task, key, alt, rng)
    if task in ("people", "address", "code", "countries", "serial"):
        return _preservation(task, key, alt)
    if task in _LITERAL:
        return _literal(task, key, alt)
    if task in _GUARDS:
        return guard(slug, task, index)
    if task in ("feelings", "explicit"):
        return _emotion(task, key, alt)
    if task in _EVIDENCE:
        return _evidence(task, key, alt)
    if task in _CONTINUAL:
        return _judgment(task, key, alt)
    if task == "inbox":
        return _inbox(index, alt, rng)
    return _numerical(slug, task, key, alt, rng)


# Closed email taxonomy from distil-labs/distil-email-classifier. Balanced synthetic
# requests for eight labels, with Spam and Other still available as distractors.
_LABELS = "Billing Newsletter Work Personal Promotional Security Shipping Travel Spam Other".split()
_MAIL = (
    (
        ("Amount due", "Your monthly invoice for {} is ready. Please pay the outstanding balance."),
        ("Payment complete", "Thank you for settling your account for {}. Here is your receipt."),
    ),
    (
        (
            "Weekly roundup",
            "In this edition we publish our editors' favorite articles on {}. Unsubscribe below.",
        ),
        (
            "Your monthly digest",
            "Read the latest interviews and essays on {}. Manage your subscription below.",
        ),
    ),
    (
        ("Team meeting", "Please update the quarterly slides on {} before the department meeting."),
        ("Project review", "Our manager needs your revised budget for {} on the project drive today."),
    ),
    (
        ("See you soon", "Grandma wants to hear about your {} at our family dinner on Sunday."),
        ("Birthday plans", "I told Dad about your {}. Can you come over for cake at the weekend?"),
    ),
    (
        ("Weekend offer", "Save half on {} with our exclusive discount code. Shop now!"),
        ("Clearance sale", "All {} now at our lowest prices ever. Buy today for an extra discount."),
    ),
    (
        (
            "Sign-in alert",
            "An unknown device accessed your {} account. Reset your password if this was not you.",
        ),
        (
            "Access warning",
            "Several failed login attempts were detected on your {} account. Check your recent activity.",
        ),
    ),
    (
        (
            "Package on its way",
            "Your order of {} is out for delivery. Track the parcel using the link below.",
        ),
        ("Parcel delivered", "Our courier left your {} at your front door and attached a delivery photo."),
    ),
    (
        ("Booking confirmed", "Your flight to {} is confirmed. Your boarding pass is attached."),
        ("Itinerary change", "Your hotel reservation in {} now includes an extra night."),
    ),
)
_TOPICS = (
    "broadband water power gas storage insurance electricity hosting parking tuition rent telephone".split(),
    "poetry geography literature fashion cycling ecology astronomy painting linguistics sports design cinema".split(),
    "recruitment marketing production outreach manufacturing testing logistics research operations sales compliance training".split(),
    "graduation vacation wedding move promotion audition internship marathon concert exhibition recital reunion".split(),
    "shoes chairs bicycles lamps cameras speakers books coats scarves toys tents bags".split(),
    "banking streaming video music cloud gaming email retail university phone rewards business".split(),
    "shoes chairs bicycles lamps cameras speakers books coats scarves toys tents bags".split(),
    "Madrid Rome Milan Lisbon Sydney Chicago Berlin Paris Tokyo London Oslo Dublin".split(),
)


def _inbox(index, alt, rng):
    category = index % len(_MAIL)
    subject, body = _MAIL[category][int(alt)]
    recipient = _NAMES[(index // 8) % len(_NAMES)]
    topic = _TOPICS[category][(index // 8 + category + index // (8 * len(_NAMES))) % len(_TOPICS[category])]
    choices = rng.sample(_LABELS, len(_LABELS))
    question = (
        "Choose the primary category for this email. Answer with only one label from: "
        + ", ".join(choices)
        + ".\nSubject: "
        + subject
        + "\nHello "
        + recipient
        + ", "
        + body.format(topic)
    )
    return question, {"choice": _LABELS[category], "options": choices}
