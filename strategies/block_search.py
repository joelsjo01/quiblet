"""Bounded adaptive coordinate search over interpolation coefficients.

Evaluate the 11-point global grid, then at most 28 distinct block moves. Each
pass visits every block before trying the next coefficient in (0, 0.5, 1).
Anchor selection alternates recovery-minus-loss penalties (0.5, 1, 2), retaining
infeasible observations so a useful path can cross a preservation violation.
Only a strictly preserved repair may be returned. This is a finite heuristic,
not a guarantee of finding every feasible combination. At most 40 RPCs include
describe; the controller remains responsible for independent resource limits.
"""


def investigate(api):
    description = api.describe()
    blocks = description["blocks"]
    best = {"kind": "weights", "alpha": 1.0, "blocks": {}}
    if description["updated"]["cohorts"]["regression"]["size"] == 0:
        return best
    best_rank = (0, 1.0, 1.0, 0)
    observations = []
    seen = set()

    def coefficients(candidate):
        return tuple(candidate["blocks"].get(name, candidate["alpha"]) for name in blocks)

    def unchanged_proximity(candidate):
        values = coefficients(candidate)
        return sum(values) / len(values) if values else candidate["alpha"]

    def evaluate(candidate):
        nonlocal best, best_rank
        score = api.evaluate(candidate)
        recovered = score["cohorts"]["regression"]["candidate_correct"]
        losses = score["gain_losses"] + score["both_correct_losses"]
        proximity = unchanged_proximity(candidate)
        observations.append((candidate, recovered, losses, proximity))
        seen.add(coefficients(candidate))
        rank = (recovered, proximity, candidate["alpha"], -len(candidate["blocks"]))
        if losses == 0 and rank > best_rank:
            best, best_rank = candidate, rank

    for step in range(11):
        evaluate({"kind": "weights", "alpha": step / 10, "blocks": {}})

    for value in (0.0, 0.5, 1.0):
        for name in blocks:
            if len(observations) >= 39:
                return best
            penalty = (0.5, 1.0, 2.0)[(len(observations) - 11) % 3]
            anchor = max(
                observations,
                key=lambda item: (item[1] - penalty * item[2], item[1], -item[2], item[3]),
            )[0]
            overrides = dict(anchor["blocks"])
            if value == anchor["alpha"]:
                overrides.pop(name, None)
            else:
                overrides[name] = value
            candidate = {"kind": "weights", "alpha": anchor["alpha"], "blocks": overrides}
            if coefficients(candidate) not in seen:
                evaluate(candidate)
    return best
