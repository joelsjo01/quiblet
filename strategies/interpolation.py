"""Eleven-point weight interpolation; select only preserved development gains.

alpha=0 is the reference and alpha=1 is the updated checkpoint. Selection uses
development observations only; the controller independently checks the result.
"""


def investigate(api):
    best = {"kind": "weights", "alpha": 1.0, "blocks": {}}
    best_rank = (0, 1.0)
    for step in range(11):
        candidate = {"kind": "weights", "alpha": step / 10, "blocks": {}}
        score = api.evaluate(candidate)
        if score["gain_losses"] or score["both_correct_losses"]:
            continue
        rank = (score["cohorts"]["regression"]["candidate_correct"], candidate["alpha"])
        if rank > best_rank:
            best, best_rank = candidate, rank
    return best
