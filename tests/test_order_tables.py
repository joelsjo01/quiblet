"""Verify sampling on synthetic projections without requiring local benchmark data."""

import json
import random
from hashlib import sha256
from itertools import product

import pytest

from tools import order_tables as guard


def _row(page, offset, *, first=None):
    cells = [f"{name} | {offset + i}" for i, name in enumerate(("Ann", "Bob", "Cam", "Dan"))]
    if first:
        cells[0] = first
    position = page % 4
    label, number = cells[position].split(" | ")
    ask = f'What is the Score for "{label}"? Reply with only the integer.'
    return dict(
        family=f"family-{page}",
        prompt="\n".join(["Player | Score", *cells, ask]),
        expected=int(number),
        source=dict(page_id=str(page), table_id=f"1-{page}-0", row=f"page {page}", position=position),
    )


def _history(monkeypatch):
    mixed = [_row(i, 100 + 4 * i) for i in range(24)]
    years = [_row(i, 1000 + i) for i in range(24, 56)]
    # Each bucket has one unused page at its beginning.
    groups = {p: [_row(56 + p + 4 * i, 1100 + p + 4 * i) for i in range(199)] for p in range(4)}
    old = mixed + years + [r for g in groups.values() for r in g[1:]]
    digest = sha256(json.dumps(sorted(r["source"]["page_id"] for r in old)).encode()).hexdigest()
    monkeypatch.setattr(guard, "_BLOCKED_SHA256", digest)
    monkeypatch.setattr(guard.paths, "_years", lambda: groups)
    return mixed, years, groups


def test_prior_page_identity_covers_pilots_and_both_path_panels(monkeypatch):
    mixed, years, groups = _history(monkeypatch)
    tables = mixed + [_row(900, 3000)] + years + [r for g in groups.values() for r in g]
    expected = {str(i) for i in range(852)} - {"56", "57", "58", "59"}
    assert guard._prior_pages(tables) == expected
    groups[0].pop()
    with pytest.raises(ValueError, match="Prior WikiSQL pages"):
        guard._prior_pages(tables)


def test_pilot_prompt_shuffle_balance_and_no_shared_cells(monkeypatch):
    mixed, years, groups = _history(monkeypatch)
    invalid = [_row(901, 1), _row(902, 2900, first="aNN | 100"), _row(903, 2910, first="ann | 1104")]
    fresh = []
    for i in range(1200):
        offset = 3000 + 8 * i
        fresh.append(_row(1000 + i, offset))
        # A distractor alone must be enough to exclude this next table.
        fresh.append(_row(3000 + 4 * i + 1, offset + 4, first=f"ANN | {offset}"))
    tables = mixed + years + invalid + fresh + [r for g in groups.values() for r in g[1:]]
    monkeypatch.setattr(guard.table_guard, "rows", lambda *_: iter(tables))
    data = list(guard.rows())
    assert data == list(guard.rows())
    assert len(data) >= 608 and len({r["source"]["page_id"] for r in data}) == len(data)
    accepted = {r["source"]["page_id"]: r for r in fresh[::2]}
    for start in range(0, len(data), 16):
        slots = {(r["source"]["position"], r["source"]["rank"]) for r in data[start : start + 16]}
        assert slots == set(product(range(4), repeat=2))
    for row in data:
        source = row["source"]
        original = accepted[source["page_id"]]
        assert source["table_id"] == original["source"]["table_id"]
        header, *cells, prompt = original["prompt"].splitlines()
        random.Random(original["family"]).shuffle(cells)
        ask = (
            prompt.split("?")[0]
            + '? Return a JSON object with the key "value" and an integer value. A single json code block is allowed.'
        )
        assert row["prompt"] == "\n".join([header, *cells, ask])
        assert row["task"] == "lookup" and row["expected"] == {"value": original["expected"]}
        values = [int(c.split(" | ")[1]) for c in cells]
        assert values[source["position"]] == sorted(values)[source["rank"]] == original["expected"]
