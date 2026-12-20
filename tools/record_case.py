"""Qualify a specialist on fresh module records and an independent reading task."""

from functools import partial

from tools import (
    catalog_endpoints,
    catalog_inputs,
    grade_records,
    nq_guard,
    path_questions,
    record_questions,
    repair_actions,
)


def contract(questions):
    return catalog_inputs.contract(
        questions.GAIN, loss_limits={"copy": questions.COPY_LOSS}, guard_floors={"year": questions.YEAR_FLOOR}
    )


def qualify(session, prompt_hash, questions):
    def group(row):
        source = row["source"]
        return source.get("package") or f"position-{source['position']}"

    pairs = catalog_endpoints.records(session, prompt_hash, grade_records.grade)
    return catalog_endpoints.summarize(pairs, questions.SIZES, contract(questions), group)


def study(questions):
    labels = dict(
        id="train-" + questions.PACK,
        kind="natural",
        lineage="smollm2-360m-instruct",
        family="smollm2",
        mechanism="agent-subroutine-specialization",
        split="train",
    )
    dependencies = (
        __file__,
        questions,
        questions.PINS,
        path_questions,
        path_questions.PINS,
        path_questions.fetch.MANIFEST,
        path_questions.reading_guard,
        path_questions.table_guard,
    )
    if questions is record_questions:
        dependencies += (repair_actions, nq_guard)
    return catalog_inputs.Study(
        labels=labels,
        rules=contract(questions),
        pack=questions.PACK,
        grader=grade_records,
        max_tokens=questions.MAX_TOKENS,
        seed=questions.SEED,
        sizes=questions.SIZES,
        reserve=questions.RESERVE,
        panels=questions.panels,
        retrieve=questions.retrieve,
        checkpoints=questions.models,
        qualify=partial(qualify, questions=questions),
        dependencies=dependencies,
    )


if __name__ == "__main__":
    catalog_inputs.main(__doc__, variants={"paths": study(path_questions), "json": study(record_questions)})
