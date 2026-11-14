"""Exact conservative search within a one-rule endpoint confidence-gate family.

Fit on discovery observations only; all selection must preserve their updated-
correct answers. Grouped independent checking happens after one rule is frozen.
A stronger repair primitive is a conventional baseline, not investigator learning.
"""


def investigate(api):
    unchanged = {"kind": "weights", "alpha": 1.0, "blocks": {}}
    description = api.describe()
    if description["updated"]["no_observed_regressions"]:
        return unchanged
    count, size = description["n_examples"], description["observation_page_size"]
    rows = []
    for start in range(0, count, size):
        observed = api.evaluate(unchanged, indices=list(range(start, min(start + size, count))))
        rows.extend(zip(observed["reference_confidence"], observed["updated_confidence"],
                        observed["reference_predictions"], observed["updated_predictions"], observed["labels"]))
    disagreements = [r for r in rows if r[2] != r[3]]
    best, rank = unchanged, (0, 0)
    label_options = [None, *sorted({r[2] for r in disagreements})]
    for label in label_options:
        selected = [r for r in disagreements if label is None or r[2] == label]
        # Every attainable lower-confidence cut is represented at an observed value.
        for minimum in sorted({r[0] for r in selected}):
            eligible = [r for r in selected if r[0] >= minimum]
            forbidden = min((r[1] for r in eligible if r[3] == r[4]), default=float('inf'))
            recovered_rows = [r for r in eligible if r[2] == r[4] and r[1] < forbidden]
            if not recovered_rows:
                continue
            # Smallest upper cut recovering every admissible regression for this
            # lower cut. Equality at a forbidden point is explicitly excluded.
            maximum = max(r[1] for r in recovered_rows)
            routed = sum(r[1] <= maximum for r in eligible)
            proposed_rank = (len(recovered_rows), -routed)
            if proposed_rank > rank:
                best = {"kind": "gate", "min_reference_confidence": minimum,
                        "max_updated_confidence": maximum, "reference_label": label}
                rank = proposed_rank
    return best
