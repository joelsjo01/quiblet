"""Exact finite threshold sweep over the updated binary model's dev outputs.

One target evaluation supplies all observations. Renormalize each binary pair
using Python floats so the 0.5 decision agrees with the original argmax even
when float32 softmax outputs do not sum to exactly one. Midpoints between consecutive
distinct probabilities, including boundary intervals inside (0, 1), represent
each attainable prediction pattern; 0.5 is also considered. Preserve every
updated-correct example and maximize recovered regression examples. Ties prefer
the threshold closest to 0.5, then the smaller threshold. No recovery abstains.
The independent checker receives only the selected threshold, not these labels.
"""


def investigate(api):
    unchanged = {"kind": "weights", "alpha": 1.0, "blocks": {}}
    observation = api.evaluate(unchanged)
    if "probabilities" not in observation:
        total, size = observation["n"], observation["observation_page_size"]
        pages = [api.evaluate(unchanged, indices=list(range(start, min(start + size, total))))
                 for start in range(0, total, size)]
        observation = {key: [value for page in pages for value in page[key]]
                       for key in ("probabilities", "labels", "reference_predictions", "updated_predictions")}
    positives = [row[1] / (row[0] + row[1]) for row in observation["probabilities"]]
    rows = list(zip(positives, observation["labels"],
                    observation["reference_predictions"], observation["updated_predictions"]))
    boundaries = sorted({0.0, 1.0, *positives})
    thresholds = {0.5}
    for lower, upper in zip(boundaries, boundaries[1:]):
        threshold = lower + (upper - lower) / 2
        if threshold == upper:
            threshold = lower  # Adjacent floats: ties predict 0, so lower is valid.
        if 0 < threshold < 1:
            thresholds.add(threshold)

    best = unchanged
    best_rank = (0, 0.0)
    for threshold in sorted(thresholds):
        recovered = 0
        for probability, label, reference, updated in rows:
            correct = int(probability > threshold) == label
            if updated == label and not correct:
                break
            recovered += reference == label and updated != label and correct
        else:
            rank = (recovered, -abs(threshold - 0.5))
            if rank > best_rank:
                best = {"kind": "threshold", "threshold": threshold}
                best_rank = rank
    return best
