"""Verify one fit-frozen portfolio using different batch orders.

All completed verification modes apply the same finite-set preservation rule.
Only the fit-only ablation ignores verification. Cached analytic interventions
are fully observed for free; costly survivors must cover every batch exactly
once. This strategy selects an intervention, not an independent-check outcome.
"""

import math
import random


def investigate(api):
    description = api.describe()
    mode = description["mode"]
    if mode not in {"fit_only", "full", "uniform", "contrast", "density",
                    "counterexample", "predictor", "transfer"}:
        raise ValueError("Unknown contrast verification mode")
    count, batches = description["n_candidates"], description["n_batches"]
    if any(type(value) is not int or value <= 0 for value in (count, batches)):
        raise ValueError("Expected positive candidate and batch counts")
    unchanged_id = description["unchanged_id"]
    if type(unchanged_id) is not int or not 0 <= unchanged_id < count:
        raise ValueError("Invalid unchanged candidate index")
    expert_order = description["expert_order"]
    if (len(expert_order) != batches or any(type(i) is not int for i in expert_order)
            or set(expert_order) != set(range(batches))):
        raise ValueError("Expert order must include each batch exactly once")
    order_basis = expert_order
    if mode == "density":
        order_basis = description.get("protected_order")
        if (not isinstance(order_basis, list) or len(order_basis) != batches
                or any(type(i) is not int for i in order_basis)
                or set(order_basis) != set(range(batches))):
            raise ValueError("Protected order must include each batch exactly once")
    sizes = description["batch_sizes"]
    if len(sizes) != batches or any(type(size) is not int or size <= 0 for size in sizes):
        raise ValueError("Invalid verification batch sizes")

    candidates = {}
    # Both local and transferred risk arrays travel in metadata. Eight records
    # keep the 150-batch study bound below the controller's 64 KiB message limit.
    for start in range(0, count, 8):
        requested = list(range(start, min(start + 8, count)))
        entries = api.examples(requested)["examples"]
        seen = []
        for entry in entries:
            index = entry["index"]
            if type(index) is not int or index not in requested or index in candidates:
                raise ValueError("Invalid or duplicate candidate metadata index")
            candidates[index] = entry
            seen.append(index)
        if set(seen) != set(requested):
            raise ValueError("Incomplete candidate metadata page")

    def counts(summary):
        recovered, losses = summary["recovered"], summary["losses"]
        if any(type(value) is not int or value < 0 for value in (recovered, losses)):
            raise ValueError("Outcome counts must be nonnegative integers")
        return recovered, losses

    best, best_rank = candidates[unchanged_id]["candidate"], None
    counterexamples = set()
    for index in range(count):
        entry = candidates[index]
        recovered, losses = counts(entry["fit"])
        if losses or index == unchanged_id:
            continue
        if mode != "fit_only":
            if entry["analytic"]:
                extra, losses = counts(entry["verification"])
                recovered += extra
            else:
                order = list(order_basis)
                if mode == "full":
                    pages = [list(range(batches))]
                else:
                    if mode == "uniform":
                        order = list(range(batches))
                        random.Random(1729 + index).shuffle(order)
                    elif mode == "counterexample":
                        order = ([batch for batch in order if batch in counterexamples]
                                 + [batch for batch in order if batch not in counterexamples])
                    elif mode in {"predictor", "transfer"}:
                        field = "transfer_risk" if mode == "transfer" else "risk"
                        if field not in entry:
                            raise ValueError("Missing batch risk estimates")
                        risk = entry[field]
                        if (len(risk) != batches
                                or any(type(value) not in (int, float) or not math.isfinite(value)
                                       or value < 0 for value in risk)):
                            raise ValueError("Invalid batch risk estimates")
                        # Risk is already expected harm per example. Stable ties
                        # follow expert order, with no second size normalization.
                        order.sort(key=lambda batch: -risk[batch])
                    pages = [[batch] for batch in order]
                for page in pages:
                    observed = api.evaluate({"id": index}, indices=page)
                    extra, losses = counts(observed)
                    recovered += extra
                    bad = observed["bad_batches"]
                    if (any(type(batch) is not int or batch not in page for batch in bad)
                            or len(bad) != len(set(bad)) or bool(bad) != bool(losses)):
                        raise ValueError("Invalid failing-batch observation")
                    if losses:
                        counterexamples.update(bad)
                        break
        if not losses and recovered > 0:
            rank = (recovered, *entry["tie"])
            if best_rank is None or rank > best_rank:
                best, best_rank = entry["candidate"], rank
    return best
