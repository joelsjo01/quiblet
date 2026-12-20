"""Fresh four-row lookups from WikiSQL train (source and license in table_guard)."""

import json
import random
from hashlib import sha256
from itertools import islice, product

from tools import path_questions as paths, table_guard

_BLOCKED_SHA256 = "243738c4f9795126fffc82f11b71e0566508b275af8c39a53f98286189792932"


def _cells(row):
    head, *lines, question = row["prompt"].splitlines()
    cells = [(label, int(number)) for label, number in (line.split(" | ") for line in lines)]
    return head, cells, question


def _prior_pages(tables):
    # Reconstruct both pilots, then the path study's two panels including reserves.
    years = (r for r in tables[24:] if all(1000 <= n <= 2026 for _, n in _cells(r)[1]))
    pages = {r["source"]["page_id"] for r in tables[:24] + list(islice(years, 32))}
    for group in paths._years().values():
        pages.update(r["source"]["page_id"] for r in group[-198:])
    if sha256(json.dumps(sorted(pages)).encode()).hexdigest() != _BLOCKED_SHA256:
        raise ValueError("Prior WikiSQL pages changed")
    return pages


def _pairs(cells):
    return {(label.casefold(), n) for label, n in cells}


def rows():
    """Every full block of 16 covers all displayed positions × ascending ranks, zero-based."""
    tables = list(table_guard.rows(paths.WIKI, paths.SQUAD))
    blocked = _prior_pages(tables)
    seen = set()
    for row in tables:
        if row["source"]["page_id"] in blocked:
            seen.update(_pairs(_cells(row)[1]))

    buckets = {key: [] for key in product(range(4), repeat=2)}
    for row in tables:
        if row["source"]["page_id"] in blocked:
            continue
        head, cells, question = _cells(row)
        pairs = _pairs(cells)
        numbers = sorted(n for _, n in cells)
        if numbers == [1, 2, 3, 4] or seen.intersection(pairs):
            continue
        seen.update(pairs)
        # Keep the original question and answer. Shuffle independently before balancing.
        random.Random(row["family"]).shuffle(cells)
        answer = row["expected"]
        position = [n for _, n in cells].index(answer)
        rank = numbers.index(answer)
        ask = (
            question.split("?")[0]
            + '? Return a JSON object with the key "value" and an integer value. A single json code block is allowed.'
        )
        lines = [head, *(f"{label} | {n}" for label, n in cells), ask]
        buckets[position, rank].append(
            dict(
                task="lookup",
                prompt="\n".join(lines),
                expected={"value": answer},
                source=dict(row["source"], position=position, rank=rank),
            )
        )

    rng = random.Random("quiblet-order-tables-v1")
    for block in zip(*buckets.values(), strict=False):
        batch = list(block)
        rng.shuffle(batch)
        yield from batch
