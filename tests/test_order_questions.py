"""Verify the order contract from the rendered text, using only synthetic guard sources."""

import re
from collections import Counter
from datetime import date
from hashlib import sha256
from itertools import product

import pytest

from tools import order_questions as q

_CUSTOMER = r"(?P<customer>[A-Za-z]+ [A-Za-z]+)"
_CITY = r"(?P<city>[A-Za-z]+(?: [A-Za-z]+)*)"
_DATE = r"(?P<date>[0-9./-]+)"
_QTY = r"(?P<quantity>[0-9]+)"
_PRICE = r"(?P<price>[0-9]+\.[0-9]{2})"
_PATTERNS = (
    rf"Customer: {_CUSTOMER}\. City: {_CITY}\. Date: {_DATE}\. Quantity: {_QTY}\. Unit price: {_PRICE} EUR\.",
    rf"{_CUSTOMER} in {_CITY} ordered {_QTY} units at {_PRICE} EUR each on {_DATE}\.",
    rf"Order dated {_DATE} for {_CUSTOMER}, {_CITY}: {_QTY} pieces at EUR {_PRICE} each\.",
)


def _check_order(row):
    task, source = row["task"], row["source"]
    instruction, text = row["prompt"].splitlines()
    ((template, match),) = [
        (i, m) for i, pattern in enumerate(_PATTERNS) if (m := re.fullmatch(pattern, text))
    ]
    assert template == source["template"]
    assert match["customer"] == source["row"] and source["dataset"] == "generated-orders"
    if task == "iso":
        separator = "-"
        day = date.fromisoformat(match["date"])
        assert day.isoformat() == match["date"]
    else:
        d, separator, month, year = re.fullmatch(
            r"([0-9]{2})([./])([0-9]{2})\2([0-9]{4})", match["date"]
        ).groups()
        day = date(int(year), int(month), int(d))
    assert 2036 <= day.year <= 2049 and day.day != day.month
    assert source["date"] == day.isoformat() and source["ambiguous"] == (day.day <= 12)
    if task == "literal":
        assert "exactly as written" in instruction and "Do not reformat" in instruction
    else:
        assert "YYYY-MM-DD" in instruction and "day/month/year" in instruction
    assert row["expected"] == dict(
        customer=match["customer"],
        city=match["city"],
        quantity=int(match["quantity"]),
        unit_price=float(match["price"]),
        date=match["date"] if task == "literal" else day.isoformat(),
    )
    assert type(row["expected"]["quantity"]) is int
    return template, separator, day.day <= 12


@pytest.fixture
def guards(monkeypatch):
    years = [
        dict(task="year", expected=1990, prompt=f"year {i}", source=dict(row=f"article {i}", years=3 + i % 4))
        for i in range(896)
    ]
    tables = [
        dict(
            task="lookup",
            expected={"value": i},
            prompt=f"lookup {i}",
            source=dict(row=f"table {i}", position=i % 4, rank=i // 4 % 4),
        )
        for i in range(608)
    ]
    monkeypatch.setattr(q, "_reading", lambda: iter(years))
    monkeypatch.setattr(q.order_tables, "rows", lambda: iter(tables))
    return years, tables


def test_disjoint_reproducible_panels_and_rendered_ground_truth(guards):
    catalog = q.panels()
    assert catalog == q.panels() and set(catalog) == {"public", "independent"}
    all_rows = catalog["public"] + catalog["independent"]
    for key in ("id", "family", "prompt"):
        assert len({r[key] for r in all_rows}) == len(all_rows)
    assert len({r["source"]["row"] for r in all_rows}) == len(all_rows)
    assert len({r["source"]["date"] for r in all_rows if "date" in r["source"]}) == 1080
    for rows in catalog.values():
        groups = {True: [], False: []}
        for row in rows:
            assert row["id"] == "item-" + row["family"]
            lottery = sha256(("quiblet-dev-v1/orders/" + row["family"]).encode()).digest()
            groups[int.from_bytes(lottery[:4], "big") % 3 == 0].append(row)
        for active, group in groups.items():
            sizes = (
                dict(normalize=144, literal=144, iso=144, year=384, lookup=256)
                if active
                else dict(normalize=36, literal=36, iso=36, year=64, lookup=48)
            )
            assert Counter(r["task"] for r in group) == sizes
            slots = Counter(
                (r["source"]["position"], r["source"]["rank"]) for r in group if r["task"] == "lookup"
            )
            assert slots == dict.fromkeys(product(range(4), repeat=2), sizes["lookup"] // 16)
            for task in ("normalize", "literal", "iso"):
                counts = Counter(_check_order(r) for r in group if r["task"] == task)
                strata = list(product(range(3), "-" if task == "iso" else "/.", (True, False)))
                assert counts == dict.fromkeys(strata, sizes[task] // len(strata))


@pytest.mark.parametrize("index", [0, 1])
def test_last_partition_requires_full_guard_supply(guards, index):
    guards[index].pop()
    with pytest.raises(ValueError, match="Insufficient independent questions"):
        q.panels()


@pytest.mark.parametrize("collision", ["source", "date"])
def test_repeated_identity_rejected_even_on_different_prompts(guards, monkeypatch, collision):
    if collision == "source":
        years, tables = guards
        tables[-1]["source"]["row"] = years[0]["source"]["row"]
    else:
        identities = q._identities

        def duplicate(rng):
            names, dates = identities(rng)
            dates[True][-540] = dates[True][-1]
            return names, dates

        monkeypatch.setattr(q, "_identities", duplicate)
    with pytest.raises(ValueError, match="Repeated article"):
        q.panels()


def test_prior_pilot_and_two_year_passages_excluded(monkeypatch):
    contexts = [
        "1980 1990 2000",
        "1980 1990 1980",
        "1980 1990 2000 2000",
        "1980 1990 1991 1992 1993 1994",
        "1980 1990 1991 1992 1993 1994 1995",
    ]
    data = [
        dict(task="year", prompt=text + "\nWhen after 1970?", expected=1990, source=dict(question_id=str(i)))
        for i, text in enumerate(contexts)
    ]
    monkeypatch.setattr(q.nq_guard, "rows", lambda *_: iter(data))
    monkeypatch.setattr(q.nq_guard, "PILOT_SIZE", 1)
    monkeypatch.setattr(q.record_questions, "PILOT", sha256(b'["0"]').hexdigest())
    assert [(r["source"]["question_id"], r["source"]["years"]) for r in q._reading()] == [("2", 3), ("3", 6)]
    data[0]["source"]["question_id"] = "changed"
    with pytest.raises(ValueError, match="Reading pilot"):
        list(q._reading())
