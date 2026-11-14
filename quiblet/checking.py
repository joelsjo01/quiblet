"""Independent, prediction-only diagnostics for a checkpoint update.

Cohorts are fixed by the reference and updated predictions, never by a repair.
``observed_pareto_improvement`` describes only the supplied check examples: it
is not an application usefulness threshold, a causal explanation, or a claim of
transfer to other models. Wilson intervals describe binomial sampling uncertainty
within each cohort, assuming independent examples; they do not account for shared
model lineage or correlated examples. The caller owns the independent data split,
candidate selection, resource checks, and reset/replay verification.
"""

from math import sqrt
from statistics import NormalDist


_Z_95 = NormalDist().inv_cdf(0.975)


def _wilson95(successes: int, total: int) -> list[float] | None:
    if total == 0:
        return None
    proportion = successes / total
    z_squared = _Z_95 * _Z_95
    denominator = 1 + z_squared / total
    center = (proportion + z_squared / (2 * total)) / denominator
    radius = (
        _Z_95
        * sqrt(proportion * (1 - proportion) / total + z_squared / (4 * total**2))
        / denominator
    )
    return [max(0.0, center - radius), min(1.0, center + radius)]


def _paired_change(before: list[bool], after: list[bool]) -> dict:
    gained = sum(not old and new for old, new in zip(before, after))
    lost = sum(old and not new for old, new in zip(before, after))
    return {
        "gained_correct": gained,
        "lost_correct": lost,
        "net_correct": gained - lost,
        "accuracy_delta": (gained - lost) / len(before),
    }


def score_case(
    labels: list[int],
    reference: list[int],
    updated: list[int],
    candidate: list[int],
    *,
    intervened: bool = True,
) -> dict:
    """Score one task on matched examples without accessing models or policies.

    ``intervened`` records an actual weight or serving change; an attempted edit
    may leave predictions unchanged. An abstention must reproduce ``updated``.
    ``healthy_control`` means the two endpoint prediction lists are identical,
    not that their checkpoints are identical or that every example is correct.
    Empty cohorts have null proportions and null intervals.
    """
    if type(intervened) is not bool:
        raise TypeError("intervened must be a boolean")
    total = len(labels)
    if total == 0:
        raise ValueError("check examples must not be empty")
    for name, values in (
        ("labels", labels),
        ("reference", reference),
        ("updated", updated),
        ("candidate", candidate),
    ):
        if len(values) != total:
            raise ValueError(f"{name} length does not match labels")
        if any(type(value) is not int for value in values):
            raise TypeError(f"{name} must contain integers, excluding booleans")

    prediction_changes = sum(old != new for old, new in zip(updated, candidate))
    if not intervened and prediction_changes:
        raise ValueError("an abstention must retain the updated predictions")

    reference_correct = [prediction == label for prediction, label in zip(reference, labels)]
    updated_correct = [prediction == label for prediction, label in zip(updated, labels)]
    candidate_correct = [prediction == label for prediction, label in zip(candidate, labels)]
    cohort_indices = {"regression": [], "gain": [], "both_correct": [], "both_wrong": []}
    cohort_names = {
        (True, False): "regression",
        (False, True): "gain",
        (True, True): "both_correct",
        (False, False): "both_wrong",
    }
    for index, endpoints in enumerate(zip(reference_correct, updated_correct)):
        cohort_indices[cohort_names[endpoints]].append(index)

    cohorts = {}
    for name, indices in cohort_indices.items():
        size = len(indices)
        correct = sum(candidate_correct[index] for index in indices)
        cohorts[name] = {
            "size": size,
            "candidate_correct": correct,
            "candidate_wrong": size - correct,
            "candidate_accuracy": correct / size if size else None,
            "candidate_accuracy_wilson95": _wilson95(correct, size),
        }

    correct_counts = {
        "reference": sum(reference_correct),
        "updated": sum(updated_correct),
        "candidate": sum(candidate_correct),
    }
    recovered = cohorts["regression"]["candidate_correct"]
    gain_losses = cohorts["gain"]["candidate_wrong"]
    both_correct_losses = cohorts["both_correct"]["candidate_wrong"]
    return {
        "n": total,
        "intervened": intervened,
        "abstained": not intervened,
        "healthy_control": all(old == new for old, new in zip(reference, updated)),
        "no_observed_regressions": cohorts["regression"]["size"] == 0,
        "prediction_changes": prediction_changes,
        "correct_counts": correct_counts,
        "accuracies": {name: count / total for name, count in correct_counts.items()},
        "cohorts": cohorts,
        "recovery_fraction": cohorts["regression"]["candidate_accuracy"],
        "retained_gain_fraction": cohorts["gain"]["candidate_accuracy"],
        "gain_losses": gain_losses,
        "both_correct_losses": both_correct_losses,
        "paired_accuracy_changes": {
            "updated_vs_reference": _paired_change(reference_correct, updated_correct),
            "candidate_vs_reference": _paired_change(reference_correct, candidate_correct),
            "candidate_vs_updated": _paired_change(updated_correct, candidate_correct),
        },
        "observed_pareto_improvement": (
            intervened and recovered > 0 and gain_losses == 0 and both_correct_losses == 0
        ),
    }
