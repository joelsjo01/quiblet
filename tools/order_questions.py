"""Two date contracts on disjoint orders plus article-disjoint reading and table tasks."""

import json
import random
from collections import Counter
from datetime import date
from hashlib import sha256
from itertools import islice, product

from tools import nq_guard, order_tables, path_questions as paths, reading_guard, record_questions

SEED = 2026121804
PACK = "orders"
SIZES = dict(normalize=144, literal=144, iso=144, year=384, lookup=256)
RESERVE = dict(normalize=36, literal=36, iso=36, year=64, lookup=48)
_INSTRUCTION = (
    "Extract the order from the text. Reply with one JSON object only, no Markdown, with exactly these keys: "
    '"customer" (string), "city" (string, as written), "quantity" (integer), "unit_price" (number), "date" '
)
_NORMALIZE = _INSTRUCTION + "(YYYY-MM-DD). Dates written with slashes or dots are day/month/year."
_LITERAL = (
    _INSTRUCTION
    + "(string, exactly as written, including punctuation and leading zeros). Do not reformat the date."
)
_NAMES = """Alma Arun Bianca Bob Carol Cora Cyrus Diego Ellen Emi Evan Finn Grace Hanna Henry Iris
Jack Jade Karim Kay Lana Leon Lin Maya Mina Nico Nina Omar Petra Robin Ruby Sam Sara Theo Vera Zara""".split()
_SURNAMES = """Adams Banks Berger Berry Bond Baker Clark Dale Davis Diaz Ellis Evans Fox Grant Hale Hill
Hughes Jensen Klein Koehler Khan Li Liu Martin Mills Nash Novak Park Reed Rose Singh Smith Turner Wood Wu Zee""".split()
_CITIES = """Bristol Durban Kyoto Glasgow Perth Leeds Helsinki Munich Phoenix Cape-Town Osaka Zurich
Nantes Canberra Porto Turin Manila Riyadh Bergen Lyon Krakow Belfast Valencia Tallinn Rotterdam""".split()
_TEMPLATES = (
    "Customer: {customer}. City: {city}. Date: {date}. Quantity: {quantity}. Unit price: {unit_price:.2f} EUR.",
    "{customer} in {city} ordered {quantity} units at {unit_price:.2f} EUR each on {date}.",
    "Order dated {date} for {customer}, {city}: {quantity} pieces at EUR {unit_price:.2f} each.",
)


def _identities(rng):
    # Every name and calendar date appears once, including held-out orders.
    names = [f"{a} {b}" for a, b in product(_NAMES, _SURNAMES)]
    dates = {True: [], False: []}
    for year, month, day in product(range(2036, 2050), range(1, 13), range(1, 29)):
        if day != month:
            dates[day <= 12].append(date(year, month, day))
    for pool in (names, *dates.values()):
        rng.shuffle(pool)
    return names, dates


def _orders(rng, identities, sizes):
    names, dates = identities
    for task in ("normalize", "literal", "iso"):
        # Balance each template, separator and whether day/month could be interchanged.
        for i in range(sizes[task]):
            template, separator, ambiguous = i % 3, (i // 3) % 2, (i // 6) % 2 == 0
            day = dates[ambiguous].pop()
            iso = day.isoformat()
            text = iso if task == "iso" else day.strftime(("%d/%m/%Y", "%d.%m.%Y")[separator])
            fields = dict(
                customer=names.pop(),
                city=rng.choice(_CITIES).replace("-", " "),
                quantity=rng.randint(10, 700),
                unit_price=rng.randint(150, 14500) / 100,
                date=text,
            )
            instruction = _LITERAL if task == "literal" else _NORMALIZE
            expected = dict(fields, date=text if task == "literal" else iso)
            yield dict(
                task=task,
                prompt=instruction + "\n" + _TEMPLATES[template].format(**fields),
                expected=expected,
                source=dict(
                    dataset="generated-orders",
                    row=fields["customer"],
                    date=iso,
                    template=template,
                    ambiguous=ambiguous,
                ),
            )


def _reading():
    rows = iter(nq_guard.rows(record_questions.NQ, paths.SQUAD, paths.WIKI))
    pilot = [r["source"]["question_id"] for r in islice(rows, nq_guard.PILOT_SIZE)]
    if sha256(json.dumps(pilot).encode()).hexdigest() != record_questions.PILOT:
        raise ValueError("Reading pilot changed")
    for row in rows:
        # The previous study took only two-year passages. Exclude that whole stratum.
        context, _ = row["prompt"].rsplit("\n", 1)
        n = len(set(reading_guard._YEAR.findall(context)))
        if 3 <= n <= 6:
            row["source"]["years"] = n
            yield row


def panels():
    rng = random.Random(SEED)
    identities = _identities(rng)
    reading, tables = _reading(), iter(order_tables.rows())
    catalog = {"public": [], "independent": []}
    for panel, rows in catalog.items():
        for split, sizes in (("development", SIZES), ("heldout", RESERVE)):
            group = list(_orders(rng, identities, sizes))
            group.extend(islice(reading, sizes["year"]))
            group.extend(islice(tables, sizes["lookup"]))
            if Counter(r["task"] for r in group) != sizes:
                raise ValueError("Insufficient independent questions")
            rng.shuffle(group)
            slots = paths._slots(panel, split, pack=PACK, seed=SEED)
            rows.extend(dict(r, family=k, id="item-" + k) for r, k in zip(group, slots, strict=False))
        rng.shuffle(rows)
    all_rows = catalog["public"] + catalog["independent"]
    if any(len({r[k] for r in all_rows}) != len(all_rows) for k in ("id", "family", "prompt")):
        raise ValueError("Repeated order study question")
    sources = [r["source"] for r in all_rows]
    if len({s["row"] for s in sources}) != len(sources) or len(
        {s["date"] for s in sources if "date" in s}
    ) != sum("date" in s for s in sources):
        raise ValueError("Repeated article, order identity or date")
    return catalog
