"""Descriptive milestones for verified, unaided development attempts."""

from quiblet.harness_metrics import trace_metrics
from tools.paired_sft.evaluation import _workflow


def summarize(session, grade):
    """Report one-based turns. A rejected test call counts as an attempt.

    The first Python file may be exploratory. Only a later valid test confirms
    an executable repair program with the same saved Python files.
    """
    metrics = trace_metrics(session)
    first = metrics["first"]
    generations = session.get("generations", [])

    def milestone(name, *, before=False):
        if event := first[name]:
            return event["turn"] if before else event["turn"] + 1
        return None

    def total(key):
        if generations and all(g.get(key) is not None for g in generations):
            return sum(g[key] for g in generations)
        return None

    return dict(
        _workflow(session, grade),
        turns=metrics["turns"],
        turns_before_first_python=milestone("python_source", before=True),
        turns_before_first_tested_program=milestone("tested_source", before=True),
        first_test_turn=milestone("test"),
        first_valid_test_turn=milestone("valid_test"),
        execution_errors=sum(c["status"] == "execution_error" for c in session["commands"]),
        output_tokens=total("recorded_generation_tokens"),
        generation_seconds=total("total_seconds"),
    )
