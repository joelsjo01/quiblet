"""Qualify a traceback specialist and test whether a uniform blend repairs two losses."""

import random
from collections import Counter
from itertools import islice

from tools import (
    catalog_endpoints,
    catalog_inputs,
    fetch_specialization as fetch,
    grade_trace,
    order_tables,
    path_questions as paths,
    trace_questions as questions,
)

LABELS = dict(
    id="train-trace",
    kind="natural",
    family="smollm2",
    lineage="smollm2-360m-instruct",
    mechanism="agent-subroutine-specialization",
    split="train",
)
SIZES = dict(questions.SIZES, lookup=192)
RESERVE = dict(questions.RESERVE, lookup=32)
# Require exact preservation when either regression has too few correct updated answers.
CONTRACT = catalog_inputs.contract(
    "locate", loss_limits={"quote": 0, "lookup": 0}, guard_floors={"numeric": 0.70, "arithmetic": 0.70}
)


def panels():
    data = questions.panels()
    # The order study consumed 256 measured and 48 reserved pages per panel.
    tables = islice(order_tables.rows(), 2 * (256 + 48), None)
    for name, rows in data.items():
        for split, sizes in (("development", SIZES), ("heldout", RESERVE)):
            slots = paths._slots(name, split, pack=questions.PACK, seed=questions.SEED + 1)
            for row in islice(tables, sizes["lookup"]):
                key = next(slots)
                prompt, _ = row["prompt"].rsplit("? Return a JSON object", 1)
                row["source"]["group"] = str(row["source"]["position"])
                rows.append(
                    dict(
                        row,
                        family=key,
                        id="item-" + key,
                        prompt=prompt + '? Return only JSON with the key "value" and an integer value.',
                    )
                )
        if Counter(r["task"] for r in rows) != Counter(SIZES) + Counter(RESERVE):
            raise ValueError("Unexpected trace panel sizes")
        random.Random(f"{questions.SEED}/{name}").shuffle(rows)
    return data


def qualify(session, prompt_hash):
    rows = catalog_endpoints.records(session, prompt_hash, grade_trace.grade)
    return catalog_endpoints.summarize(rows, SIZES, CONTRACT, lambda r: r["source"]["group"])


def retrieve():
    paths.models(download=True, manifest=questions.PINS)
    fetch.fetch_file(paths.SQUAD, paths.reading_guard.SQUAD_URL, fetch.SQUAD)
    fetch.fetch_file(
        paths.WIKI,
        paths.table_guard.WIKISQL_URL,
        {"bytes": 26164664, "sha256": paths.table_guard.WIKISQL_SHA256},
    )


STUDY = catalog_inputs.Study(
    labels=LABELS,
    rules=CONTRACT,
    pack=questions.PACK,
    grader=grade_trace,
    max_tokens=96,
    seed=questions.SEED,
    sizes=SIZES,
    reserve=RESERVE,
    panels=panels,
    retrieve=retrieve,
    checkpoints=questions.models,
    qualify=qualify,
    dependencies=(
        __file__,
        questions,
        questions.PINS,
        order_tables,
        paths,
        paths.PINS,
        fetch.MANIFEST,
        paths.reading_guard,
        paths.table_guard,
    ),
)


if __name__ == "__main__":
    catalog_inputs.main(__doc__, STUDY)
