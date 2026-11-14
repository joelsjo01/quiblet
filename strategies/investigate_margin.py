"""Numerical acquisition: low-margin protections, then observed counterexamples."""

import math


def investigate(api):
    description = api.describe()
    regressions, protected = description["regression_ids"], description["protected_ids"]
    selected, best = description["unchanged_id"], (0, 0.0)
    if not regressions:
        return {"patch_id": selected}
    records = {}
    for start in range(0, description["n_fit"], 16):
        for row in api.examples(list(range(start, min(start + 16, description["n_fit"]))))["examples"]:
            records[row["index"]] = row
    ordered = sorted(regressions, key=lambda i: (-records[i]["updated_signed_margin"], i))
    protection_order = sorted(protected, key=lambda i: (records[i]["updated_signed_margin"], i))
    initial = protection_order[:max(1, math.ceil(len(protected) / 10))]
    targets = [ordered] + [[i] for i in ordered]
    fits_left, verifies_left = description["budgets"]["fits"], description["budgets"]["verifies"]
    for repair in targets:
        protection = set(initial)
        while fits_left:
            fits_left -= 1
            fitted = api.evaluate({"op": "fit", "repair_ids": repair, "protect_ids": sorted(protection)})
            if fitted["patch_id"] is None:
                break
            if fitted["fit_loss_ids"]:
                additions = set(fitted["fit_loss_ids"]) - protection
                if not additions:
                    break
                protection.update(additions)
                continue
            if verifies_left:
                verifies_left -= 1
                observed = api.evaluate({"op": "verify", "patch_id": fitted["patch_id"]})
                recovery = observed["fit"]["recovered"] + observed["verification"]["recovered"]
                key = (recovery, -observed["patch_norm"])
                if not observed["fit"]["losses"] and not observed["verification"]["losses"] and recovery > 0 and key > best:
                    selected, best = observed["patch_id"], key
            break
        if not fits_left:
            break
    return {"patch_id": selected}
