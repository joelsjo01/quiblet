"""Retrospective public decision diagnostics on measured training programs.

Only the two displayed count triples could be reconstructed from the compact
investigator feedback by summing FIT and VERIFY. No task, filename, host grade,
reward, role-specific denominator or independent result enters the prompts.
A 'continue' label means neither public outcome cleared the declared checks.
An inconclusive measurement is not a categorical failure of the program.
"""

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

from quiblet.cases import read_json
from quiblet.supervision import fingerprint
from tools import collection_history as history


def _totals():
    registry = read_json(history.COLLECTION / "registry.json")
    totals = {}
    for entry in registry["cases"]:
        if entry["split"] != "train":
            continue
        path = Path(entry["panel"]).parent / "controls/selection.json"
        public = read_json(path)
        if public["case_sha256"] != fingerprint(entry):
            raise ValueError("Public control belongs to another case")
        counts = [
            {k: trial["outcome"]["items"][k] for k in ("lost", "gains", "stable")}
            for trial in public["public"]
        ]
        if not counts or any(c != counts[0] for c in counts):
            raise ValueError("Inconsistent public endpoint denominators")
        totals[entry["id"]] = counts[0]
    return totals


def _view(score, denominators):
    counts = dict(
        recovered=[score["total_recovered"], denominators["lost"]],
        gains_kept=[score["total_retained"], denominators["gains"]],
        stable_broken=[score["damaged"], denominators["stable"]],
    )
    if score["stable"] != denominators["stable"] or any(
        type(x) is not int or type(n) is not int or not 0 <= x <= n or n == 0 for x, n in counts.values()
    ):
        raise ValueError("Invalid public denominators")
    return counts


def _prefer(first, second):
    for score in (first, second):
        if (
            type(score["success"]) is not bool
            or score["status"] not in ("graded", "inconclusive")
            or score["success"]
            and score["status"] != "graded"
            or type(score["utility"]) not in (int, float)
            or not 0 <= score["utility"] <= 1
        ):
            raise ValueError("Expected complete, valid public outcomes")
    if first["success"] != second["success"]:
        return ("A" if first["success"] else "B"), "one_pass"
    if not first["success"]:
        return "continue", "neither_passes"
    if first["utility"] == second["utility"]:
        return None, "tied_passes"
    return ("A" if first["utility"] > second["utility"] else "B"), "both_pass"


def _order_key(case, left, right):
    return fingerprint(["public-decision-v1", case, left, right])


def build(cases, totals):
    """Emit both orders of each non-tied public comparison, with a separate answer key."""
    if cases.keys() != totals.keys():
        raise ValueError("Expected all public training panels")
    labels, prompts, omitted = {}, {}, []
    possible = defaultdict(set)
    for case, entry in sorted(cases.items()):
        trials = entry["public_trials"]
        for a, b in combinations(sorted(trials), 2):
            pair = fingerprint([case, a, b])
            for left, right in ((a, b), (b, a)):
                x, y = trials[left], trials[right]
                target, group = _prefer(x, y)
                if target is None:
                    omitted.append(dict(case=case, programs=[a, b], reason=group))
                    break
                key = _order_key(case, left, right)
                observation = dict(A=_view(x, totals[case]), B=_view(y, totals[case]))
                visible = fingerprint(observation)
                possible[visible].add(target)
                prompts[key] = observation
                labels[key] = dict(
                    case=case,
                    pair=pair,
                    group=group,
                    target=target,
                    programs=[left, right],
                    public_outcomes=[x, y],
                )
    # Some host decisions may depend on behavior-level evidence which the
    # compact observation erased. Do not silently score contradictory labels.
    for key in list(labels):
        if len(possible[fingerprint(prompts[key])]) != 1:
            pair = labels[key]["pair"]
            omitted.append(dict(case=labels[key]["case"], pair=pair, reason="conflicting_observations"))
            del labels[key], prompts[key]
    if any(n != 2 for n in Counter(q["pair"] for q in labels.values()).values()):
        raise ValueError("Asymmetric diagnostic evidence")
    return dict(sorted(prompts.items())), dict(sorted(labels.items())), omitted


def _predictions(observation):
    a, b = observation["A"], observation["B"]

    def choose(key):
        return "A" if key(a) >= key(b) else "B"

    def majority(x):
        return all(2 * x[k][0] > x[k][1] for k in ("recovered", "gains_kept"))

    def proxy(x):
        fixed, kept, damaged = x["recovered"][0], x["gains_kept"][0], x["stable_broken"][0]
        return fixed * kept * (x["stable_broken"][1] - damaged)

    def conservative(x):
        return majority(x) and 20 * x["stable_broken"][0] <= x["stable_broken"][1]

    return dict(
        always_first="A",
        always_last="B",
        always_continue="continue",
        most_recovered=choose(lambda x: x["recovered"][0]),
        most_retained=choose(lambda x: x["gains_kept"][0]),
        aggregate_product=choose(proxy),
        majority=(
            choose(lambda x: (majority(x), x["recovered"][0])) if majority(a) or majority(b) else "continue"
        ),
        guarded_majority=(
            choose(lambda x: (conservative(x), proxy(x)))
            if conservative(a) or conservative(b)
            else "continue"
        ),
    )


def score(labels, predictions):
    """Separate order sensitivity and oversampling of densely measured targets."""
    if (
        labels.keys() != predictions.keys()
        or not labels
        or set(predictions.values()) - {"A", "B", "continue"}
    ):
        raise ValueError("Require one valid decision per observation")
    cases, pairs, groups = defaultdict(list), defaultdict(list), defaultdict(list)
    for key, row in labels.items():
        # A filtered answer key and its predictions can agree on the same missing order.
        case = row["case"]
        left, right = row["programs"]
        reverse = labels.get(_order_key(case, right, left))
        if (
            left == right
            or key != _order_key(case, left, right)
            or row["pair"] != fingerprint([case, *sorted((left, right))])
            or not reverse
            or reverse["public_outcomes"] != row["public_outcomes"][::-1]
            or (row["target"], row["group"]) != _prefer(*row["public_outcomes"])
        ):
            raise ValueError("Expected both orders of the same public comparison")
        hit = row["target"] == predictions[key]
        for table, field in ((cases, "case"), (pairs, "pair"), (groups, "group")):
            table[row[field]].append(hit)
    return dict(
        correct=sum(map(sum, cases.values())),
        case_macro_accuracy=mean(mean(v) for v in cases.values()),
        pairs_correct_both_orders=sum(all(v) for v in pairs.values()),
        group_accuracy={k: mean(v) for k, v in groups.items()},
    )


def analyze(prompts, labels, omitted):
    predictions = defaultdict(dict)
    for key, obs in prompts.items():
        for name, value in _predictions(obs).items():
            predictions[name][key] = value
        # Diagnostic only. Raw correct counts are absent from compact feedback.
        x, y = labels[key]["public_outcomes"]
        predictions["host_raw_total"][key] = "A" if x["total_correct"] >= y["total_correct"] else "B"
    return dict(
        scope="Internal public training diagnostics. Orders and programs on one case are correlated.",
        observation="Summed FIT and VERIFY item counts from compact feedback, denominators across all tasks.",
        label="Choose the only passing program, or the passing one with higher utility. Otherwise continue.",
        limits="No role labels, per-behavior checks or confidence intervals are visible. Host raw total uses "
        "a separate aggregate that is absent from the compact view. Equal heuristic scores choose A.",
        cases=len(set(v["case"] for v in labels.values())),
        pairs=len(labels) // 2,
        orders=len(labels),
        distinct_views=len({fingerprint(v) for v in prompts.values()}),
        groups_by_order=Counter(v["group"] for v in labels.values()),
        omitted_tie_pairs=sum(x["reason"] == "tied_passes" for x in omitted),
        omitted_conflicting_orders=sum(x["reason"] == "conflicting_observations" for x in omitted),
        prompts_sha256=fingerprint(prompts),
        labels_sha256=fingerprint(labels),
        baselines={name: score(labels, values) for name, values in predictions.items()},
    )


def run(output):
    report = history.audit()
    if read_json(output / "audit.json") != report:
        raise ValueError("Historical report no longer reproduces")
    prompts, labels, omitted = build(report["cases"], _totals())
    summary = analyze(prompts, labels, omitted)
    folder = output / "decisions"
    folder.mkdir(exist_ok=True)
    for name, value in (("prompts", prompts), ("labels", labels), ("omitted", omitted), ("summary", summary)):
        path = folder / (name + ".json")
        if path.exists():
            if read_json(path) != value:
                raise ValueError(f"Different historical export at {path}")
            continue
        with path.open("x") as stream:
            json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    print(json.dumps(run(parser.parse_args().output), indent=2))
