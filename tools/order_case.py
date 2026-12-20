"""Measure order extraction, literal date preservation and cross-task interference."""

from collections import Counter

from tools import (
    arithmetic_screen,
    catalog_endpoints,
    catalog_inputs,
    fetch_specialization as fetch,
    grade_orders,
    nq_guard,
    order_models,
    order_questions as questions,
    order_tables,
    path_questions as paths,
    reading_guard,
    record_questions,
    table_guard,
)

LABELS = dict(
    id="train-orders",
    kind="natural",
    family="qwen3",
    lineage="qwen3-06b",
    mechanism="order-extraction-lora",
    split="train",
)
CONTRACT = catalog_inputs.contract(
    "normalize", loss_limits={"literal": 0, "year": 0.15}, guard_floors={"iso": 0.60, "lookup": 0.60}
)


def retrieve():
    order_models.retrieve()
    for path, url, pin in (
        (paths.SQUAD, reading_guard.SQUAD_URL, fetch.SQUAD),
        (paths.WIKI, table_guard.WIKISQL_URL, {"bytes": 26164664, "sha256": table_guard.WIKISQL_SHA256}),
        (record_questions.NQ, nq_guard.NQ_URL, nq_guard.NQ),
    ):
        fetch.fetch_file(path, url, pin)


def _group(row):
    source = row["source"]
    if row["task"] == "year":
        return f"years-{source['years']}"
    if row["task"] == "lookup":
        return f"position-{source['position']}"
    return f"template-{source['template']}"


def qualify(session, prompt_hash):
    rows = list(catalog_endpoints.records(session, prompt_hash, grade_orders.grade))
    result = catalog_endpoints.summarize(rows, questions.SIZES, CONTRACT, _group)
    # Sensitivity diagnostics only. Never feed these secondary counts to the scorer.
    details = Counter()
    for row, original, updated in rows:
        if row["task"] == "lookup":
            for key, record in (("original", original), ("updated", updated)):
                if record["grade"]["correct"] and record["answer"].lstrip().startswith("```"):
                    details[f"{key}_correct_fenced"] += 1
        if original["grade"]["correct"] and not updated["grade"]["correct"]:
            if row["task"] == "year" and str(row["expected"]) in updated["answer"]:
                details["year_loss_contains_answer"] += 1
            if row["task"] == "literal" and updated["finish"] == "stop":
                converted = dict(row["expected"], date=row["source"]["date"])
                if grade_orders.grade(converted, updated["answer"])["correct"]:
                    details["literal_loss_only_date_normalized"] += 1
    return {**result, "diagnostic_counts": details}


STUDY = catalog_inputs.Study(
    labels=LABELS,
    rules=CONTRACT,
    pack=questions.PACK,
    grader=grade_orders,
    max_tokens=96,
    seed=questions.SEED,
    sizes=questions.SIZES,
    reserve=questions.RESERVE,
    panels=questions.panels,
    retrieve=retrieve,
    stage_models=order_models.stage,
    qualify=qualify,
    dependencies=(
        __file__,
        arithmetic_screen,
        nq_guard,
        order_models,
        order_models.PINS,
        order_models.BASE_PINS,
        questions,
        order_tables,
        paths,
        reading_guard,
        record_questions,
        table_guard,
    ),
)


if __name__ == "__main__":
    catalog_inputs.main(__doc__, STUDY)
