"""Eleven-point endpoint probability mixture, requiring both models at serving.

The controller accounts for the two-model cost. No recovery means abstaining,
so an unnecessary ensemble is never selected merely for an equal score.
"""


def investigate(api):
    best = {"kind": "weights", "alpha": 1.0, "blocks": {}}
    best_rank = (0, 1.0)
    for step in range(11):
        candidate = {"kind": "ensemble", "alpha": step / 10}
        score = api.evaluate(candidate)
        if score["gain_losses"] or score["both_correct_losses"]:
            continue
        rank = (score["cohorts"]["regression"]["candidate_correct"], candidate["alpha"])
        if rank > best_rank:
            best, best_rank = candidate, rank
    return best
