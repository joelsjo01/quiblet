"""Development only. Test verb agreement and literal quotation on an unrelated Gemma update."""

from collections import Counter

from tools import (
    catalog_endpoints,
    catalog_inputs,
    grade_grammar,
    grammar_models,
    grammar_questions as questions,
    path_questions,
)

LABELS = dict(
    id="dev-agreement",
    kind="natural",
    family="gemma3",
    lineage="gemma3-270m",
    mechanism="english-grammar-correction",
    split="development",
)
CONTRACT = catalog_inputs.contract(
    "correct", loss_limits={"quote": 0.15}, guard_floors={"clean": 0.70, "receipt": 0.70}
)


def qualify(session, prompt_hash):
    rows = list(catalog_endpoints.records(session, prompt_hash, grade_grammar.grade))
    result = catalog_endpoints.summarize(rows, questions.SIZES, CONTRACT, lambda r: r["source"]["group"])
    counts = Counter()
    for row, original, updated in rows:
        if row["task"] == "quote" and original["grade"]["correct"] and not updated["grade"]["correct"]:
            words = row["expected"].split()
            words[2] = row["source"]["group"]
            if updated["finish"] == "stop" and updated["answer"].strip() == " ".join(words):
                counts["loss_only_agreement_changed"] += 1
        if row["task"] == "correct" and row["expected"] in original["answer"]:
            counts["original_contains_corrected_sentence"] += 1
    return {**result, "diagnostic_counts": counts}


STUDY = catalog_inputs.Study(
    labels=LABELS,
    rules=CONTRACT,
    pack=questions.PACK,
    grader=grade_grammar,
    max_tokens=48,
    seed=questions.SEED,
    sizes=questions.SIZES,
    reserve=questions.RESERVE,
    panels=questions.panels,
    retrieve=grammar_models.retrieve,
    stage_models=grammar_models.stage,
    qualify=qualify,
    dependencies=(__file__, grammar_models, grammar_models.PINS, questions, path_questions),
)


if __name__ == "__main__":
    catalog_inputs.main(__doc__, STUDY)
