"""Admission and packaging of fresh, offline teaching data. No optimizer execution."""

from pathlib import Path

from quiblet import investigator as gen
from quiblet.continuity import _test_counts
from quiblet.learning import batches
from quiblet.learning.rollout import tokenizer_for
from quiblet.learning.teacher import teacher_example
from tools.edit_study import data


def retention_reason(fit, verify):
    return f"Kept {fit[0]} of {fit[1]} new gains on fit and {verify[0]} of {verify[1]} on verify."


def _public(split, panel):
    """Use public per-behavior denominators, never pooled fixes on unrelated tasks."""
    rules = panel["contract"]["behaviors"]
    if split["by_behavior"].keys() != rules.keys() or panel["max_stable_damage"] != 0.05:
        raise ValueError("Unexpected public behavior groups or damage limit")
    # Screen observable proportions, including item losses on each task.
    # Independent replay still applies the full family-level uncertainty tests.
    viable = True
    metrics = {}
    for name, rule in sorted(rules.items()):
        role = rule["role"]
        row = split["by_behavior"][name]
        n, updated = row["questions"], row["updated_correct"]
        if not n:
            return None
        viable &= row["newly_wrong"] <= updated * rule["max_loss"]
        viable &= row["candidate_correct"] >= n * rule["min_updated_accuracy"]
        if role == "gain":
            viable &= row["candidate_correct"] - row["reference_correct"] >= n * rule["min_change"]
        if role == "guard":
            continue
        key, threshold, minimum = {
            "regression": ("recovered", "min_recovery", 0.3),
            "gain": ("gains_kept", "min_gain_retention", 0.7),
        }[role]
        if rule[threshold] != minimum:
            raise ValueError("Unexpected public screening threshold")
        metrics[name] = (key, _test_counts(split["by_behavior"][name])[key])
    totals = _test_counts(split["totals"])
    metrics["stable"] = ("stable_broken", totals["stable_broken"])
    # This is what a compacted history actually shows. A demonstrator
    # cannot resolve a tie from a more detailed, unobserved table.
    visible = [totals[key] for key in ("recovered", "gains_kept", "stable_broken")]
    visible_margins = [
        20 * n - 6 * d if i == 0 else 20 * n - 14 * d if i == 1 else d - 20 * n
        for i, (n, d) in enumerate(visible)
    ]
    if any(not (0 <= n <= d and d > 0) for _, (n, d) in metrics.values()):
        return None
    # Positive margins favor the candidate. A stop needs an obvious miss
    # (at least five percentage points) even before considering uncertainty.
    margins = []
    for key, (n, d) in metrics.values():
        if key == "stable_broken":
            margins.append((d - 20 * n, d))
        else:
            margins.append((20 * n - (6 if key == "recovered" else 14) * d, d))
    return dict(
        metrics=metrics,
        visible=[n if i < 2 else -n for i, (n, _) in enumerate(visible)],
        gains=totals["gains_kept"],
        passes=viable and all(m >= 0 for m, _ in margins) and min(visible_margins) >= 0,
        clear_miss=any(m <= -d for m, d in margins)
        and any(d and m <= -d for m, (_, d) in zip(visible_margins, visible, strict=True)),
        utility=[m for m, _ in margins],
    )


def _screen(record, panel):
    measured = {}
    for row in record["turns"]:
        if not row["actions"] or row["actions"][0]["action"] != "test":
            continue
        obs = row["observations"][0]
        if not obs.get("valid"):
            continue
        splits = [_public(obs["development"]["scores"][s], panel) for s in ("fit", "verify")]
        if None in splits:
            return {}
        measured[obs["test"]] = splits
    return measured


def _justified_stop(measured):
    return set(measured) == set(range(6)) and all(
        len(splits) == 2 and all(s["clear_miss"] for s in splits) for splits in measured.values()
    )


def _choice(measured, action):
    """Require a plausible public choice even when the independent replay passed."""
    chosen = action["test"]
    if chosen not in measured or not all(s["passes"] for s in measured[chosen]):
        return "weak_public_choice"
    if "reason" in action and action["reason"] != retention_reason(*(s["gains"] for s in measured[chosen])):
        return "incorrect_gain_counts"
    values = {i: [n for s in splits for n in s["utility"]] for i, splits in measured.items()}
    visible = {i: [n for s in splits for n in s["visible"]] for i, splits in measured.items()}
    for i, scores in values.items():
        if i == chosen:
            continue
        if all(a >= b for a, b in zip(visible[i], visible[chosen], strict=True)):
            return "dominated_or_tied_choice"
        if not all(split["passes"] for split in measured[i]):
            continue
        # Both candidates pass. Never make an arbitrary tradeoff a training label.
        pairs = list(zip(scores, values[chosen], strict=True))
        if all(a >= b for a, b in pairs):
            return "dominated_or_tied_choice"
        if any(a > b for a, b in pairs):
            return "ambiguous_tradeoff"
    return "admitted"


def _stop_row(job, result, record, model):
    # A stop is never a successful repair. Keep the standard reward path unchanged.
    checked, grade = batches.admitted(result)
    if (
        checked != record
        or record["learning"]["actor"] != "teacher"
        or not grade["assisted"]
        or record["phase"] != "stopped"
        or record["termination"] != "model_stop"
        or grade["status"] != "failed"
        or grade["success"]
        or grade["replayed"]
        or grade["submitted"]
        or grade["eligible_for_rl"]
        or grade["reward"] != 0
    ):
        raise ValueError("Only a voluntary uncredited teacher stop can supply a stop label")
    data._check_script(record, job["teacher"])
    tests = record["tests"]
    if (
        len(tests) != 6
        or not all(t["valid"] and not t["validation"]["empty"] for t in tests)
        or len({t["patch_sha256"] for t in tests}) != 6
        or not all(batches._usable(t) for t in record["turns"])
    ):
        return [], "unusable_comparison"
    row, generation = record["turns"][-1], record["generations"][-1]
    if (
        job["labels"] != [row["turn"]]
        or row["actions"][0]["action"] != "stop"
        or generation["finish_reason"] != "stop"
        or generation["status"] != "response_ready"
    ):
        raise ValueError("Incomplete stop or extra labels")
    folder = Path(row["generation"]).parent
    example = teacher_example(gen.read(row["protocol"]), generation["final_response"], tokenizer_for(model))
    if any(
        example[key] != gen.read(folder / name)
        for key, name in (("prompt", "prompt-tokens.json"), ("tokens", "response-tokens.json"))
    ):
        raise ValueError("Changed stop decision")
    return [
        dict(
            example,
            generation=row["generation_sha256"],
            case=grade["case_sha256"],
            assessment=result["grade_sha256"],
            turn=row["turn"],
        )
    ], "justified_stop"


def select(job, result, record, model, panel):
    actions = data.lesson_actions(job["teacher"])
    if actions[-1]["action"] == "stop":
        if not _justified_stop(_screen(record, panel)):
            return [], "insufficient_stop_evidence"
        return _stop_row(job, result, record, model)

    rows, status = data._admit(job, result, record, model)
    if not rows:
        return [], status
    measured = _screen(record, panel)
    if len(measured) != len(record["tests"]) - int(bool(job["initial_error"])):
        return [], "incomplete_public_evidence"
    status = _choice(measured, actions[-1])
    if status != "admitted":
        return [], status
    # A probe returning no examples has no instructional value.
    rows = [
        r
        for r in rows
        if actions[r["turn"]]["action"] != "scores"
        or record["turns"][r["turn"]]["observations"][0].get("examples")
    ]
    return rows, status
