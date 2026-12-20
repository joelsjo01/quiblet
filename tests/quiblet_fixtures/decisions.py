"""Shared decision battery test data and builders."""

from tools import decision_battery as battery

TOTALS = {"case": {"lost": 10, "gains": 10, "stable": 10}}


def trial(fixed, utility, success, *, status="graded", kept=8, damage=0):
    return dict(
        total_recovered=fixed,
        total_retained=kept,
        stable=10,
        damaged=damage,
        utility=utility,
        success=success,
        status=status,
        total_correct=fixed + kept + 10 - damage,
    )


def build(**programs):
    return battery.build({"case": {"public_trials": programs}}, TOTALS)
