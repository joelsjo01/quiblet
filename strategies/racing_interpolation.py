"""The same eleven interpolation coefficients, with counterexample-first checks.

Endpoint observations are cached by the controller. Every interior coefficient
must preserve all updated-correct discovery examples; a single observed loss
rejects it. Prior counterexamples are checked first, followed by other protected
examples and then the remaining examples. Surviving candidates cover every
example exactly once. Selection is identical to exhaustive interpolation:
maximize recovered regressions, then prefer the coefficient nearest one.

This is finite discovery-set checking, not proof of population preservation.
The independent checker is never queried. Endpoint pages respect the raw-
observation limit; candidate pages contain at most 128 examples and need only
predictions. Rejection occurs after the first page with a preservation failure.
"""


def investigate(api):
    description = api.describe()
    total = description["n_examples"]
    if type(total) is not int or total <= 0:
        raise ValueError("Expected a positive discovery example count")
    endpoint_page_size = description.get("observation_page_size", 128)
    if type(endpoint_page_size) is not int or endpoint_page_size <= 0:
        raise ValueError("Expected a positive observation page size")
    endpoint_page_size = min(128, endpoint_page_size)
    candidate_page_size = 128
    unchanged = {"kind": "weights", "alpha": 1.0, "blocks": {}}
    if description["updated"]["cohorts"]["regression"]["size"] == 0:
        return unchanged

    def observe(candidate, indices):
        observation = api.evaluate(candidate, indices=indices)
        if observation.get("indices", indices) != indices:
            raise ValueError("Observation indices do not match the requested page")
        if len(observation["predictions"]) != len(indices):
            raise ValueError("Incomplete candidate prediction page")
        return observation

    labels, reference, updated = [], [], []
    for start in range(0, total, endpoint_page_size):
        indices = list(range(start, min(start + endpoint_page_size, total)))
        observation = observe(unchanged, indices)
        for destination, field in (
            (labels, "labels"),
            (reference, "reference_predictions"),
            (updated, "updated_predictions"),
        ):
            if len(observation[field]) != len(indices):
                raise ValueError("Incomplete endpoint observation page")
            destination.extend(observation[field])
        if observation["predictions"] != observation["updated_predictions"]:
            raise ValueError("Unchanged predictions differ from the updated endpoint")

    protected = [index for index in range(total) if updated[index] == labels[index]]
    remaining = [index for index in range(total) if updated[index] != labels[index]]
    regressions = {index for index in remaining if reference[index] == labels[index]}
    # Rollback is known to fail exactly on the gain cohort. These are legitimate
    # first counterexamples, obtained from the same cached endpoints as the grid.
    counterexamples = {index for index in protected if reference[index] != labels[index]}
    best, best_rank = unchanged, (0, 1.0)
    if not counterexamples and regressions:
        best = {"kind": "weights", "alpha": 0.0, "blocks": {}}
        best_rank = (len(regressions), 0.0)

    for step in range(1, 10):
        candidate = {"kind": "weights", "alpha": step / 10, "blocks": {}}
        # These three lists partition the discovery set. The cache is only
        # extended after a failure, at which point this candidate is abandoned.
        phases = (sorted(counterexamples),
                  [index for index in protected if index not in counterexamples],
                  remaining)
        recovered = 0
        rejected = False
        for indices in phases:
            for start in range(0, len(indices), candidate_page_size):
                batch = indices[start:start + candidate_page_size]
                observation = observe(candidate, batch)
                failures = []
                for index, prediction in zip(batch, observation["predictions"]):
                    if updated[index] == labels[index] and prediction != labels[index]:
                        failures.append(index)
                    recovered += index in regressions and prediction == labels[index]
                if failures:
                    counterexamples.update(failures)
                    rejected = True
                    break
            if rejected:
                break
        if not rejected:
            rank = (recovered, candidate["alpha"])
            if rank > best_rank:
                best, best_rank = candidate, rank
    return best
