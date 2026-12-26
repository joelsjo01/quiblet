"""Shared learning assessment test data and builders."""

from quiblet_fixtures.checkpoints import suite_data


def grades(recovered=24, gains_kept=24, stable_losses=0):
    return [
        {
            "id": f"{kind}-{i}",
            "family": f"{kind}-{i}",
            "behavior": kind,
            "reference": kind != "gain",
            "updated": kind != "regression",
            "proposed": {"gain": i < gains_kept, "regression": i < recovered, "guard": i >= stable_losses}[
                kind
            ],
        }
        for kind in ("regression", "gain", "guard")
        for i in range(24)
    ]


def rules(*, guard="guard"):
    contract = suite_data()["contract"]
    contract["behaviors"][guard] = {
        **contract["behaviors"]["regression"],
        "role": "guard",
        "min_recovery": 0.0,
    }
    return contract
