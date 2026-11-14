"""Full FIT constraint baseline: joint repair and every single regression."""


def investigate(api):
    description = api.describe()
    regressions = description["regression_ids"]
    selected, best = description["unchanged_id"], (0, 0.0)
    if not regressions:
        return {"patch_id": selected}
    for repair in [regressions] + [[i] for i in regressions]:
        fitted = api.evaluate({"op": "fit", "repair_ids": repair,
                               "protect_ids": description["protected_ids"]})
        if fitted["patch_id"] is None or fitted["fit"]["losses"]:
            continue
        observed = api.evaluate({"op": "verify", "patch_id": fitted["patch_id"]})
        if observed["verification"]["losses"]:
            continue
        recovery = observed["fit"]["recovered"] + observed["verification"]["recovered"]
        key = (recovery, -observed["patch_norm"])
        if recovery > 0 and key > best:
            selected, best = observed["patch_id"], key
    return {"patch_id": selected}
