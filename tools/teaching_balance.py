"""Weight verified decisions and measure concentration and selection shortcuts."""

import math
from collections import Counter, defaultdict

from tools.edit_study import data

_CASE_LIMIT = 0.15
_CALL_LIMIT = 0.03


def _allocate(weights, limits, budget):
    """Proportional allocation with upper bounds, preserving the original order."""
    free = set(range(len(weights)))
    result = [0.0] * len(weights)
    while free:
        scale = budget / math.fsum(weights[i] for i in free)
        capped = {i for i in free if weights[i] * scale > limits[i]}
        if not capped:
            for i in free:
                result[i] = weights[i] * scale
            break
        for i in capped:
            result[i] = limits[i]
        budget -= math.fsum(result[i] for i in capped)
        free -= capped
    return result


def balance(groups, entries):
    """Discount repeated answers, correlated tasks and sparsely supported outliers."""
    cases = [k for k in groups if groups[k]]
    if not cases:
        return []
    counts = {key: Counter(entries[k][key] for k in cases) for key in ("family", "lineage", "mechanism")}
    scores = []
    for k in cases:
        # A long one-off script is still one answer. Average the three related
        # multiplicities geometrically so identical groupings count only once.
        unique = len({tuple(row["tokens"]) for row in groups[k]})
        related = math.prod(freq[entries[k][key]] for key, freq in counts.items()) ** (1 / 3)
        scores.append(math.sqrt(unique / related))

    # A case cannot absorb more than the sum of its individual limits.
    # On a tiny or very uneven surviving subset, relax only infeasible bounds.
    size = sum(len(groups[k]) for k in cases)
    call = _CALL_LIMIT if size * _CALL_LIMIT >= 1 else 1.0
    case = _CASE_LIMIT if len(cases) * _CASE_LIMIT >= 1 else 1.0
    limits = [min(case, call * len(groups[k])) for k in cases]
    capacity = min(1.0, math.fsum(limits))
    budgets = _allocate(scores, [v / capacity for v in limits], 1.0)
    items = []
    for k, budget in zip(cases, budgets, strict=True):
        rows = data._balance([groups[k]], discount_repeats=True)
        weights = _allocate([r["weight"] for r in rows], [call / capacity] * len(rows), budget)
        items.extend(dict(r, weight=w) for r, w in zip(rows, weights, strict=True))
    return items


def _comparisons(admitted, entries):
    # Deliberately fit and score this lookup on the same examples. It measures
    # available memorization shortcuts, never transfer or actual student choices.
    appearances, wins = Counter(), Counter()
    contests = []
    won, lost = set(), set()
    pairs = defaultdict(set)
    for r in admitted:
        # A student's generated programs do not share an algorithm just
        # because their provenance has the same placeholder name.
        if "selected" not in r or "student" in r["methods"]:
            continue
        case = r["case"]
        family = entries[case]["family"]
        methods = r["methods"]
        winner = methods[r["selected"]]
        # An execution failure is a useful context but never a competing repair.
        competitors = [m for i, m in enumerate(methods) if "tests" not in r or r["tests"][i] is not None]
        appearances.update((family, m) for m in competitors)
        wins[family, winner] += 1
        if len(competitors) < 2:
            continue
        contests.append((family, competitors, winner))
        won.add((case, winner))
        for other in competitors:
            if other != winner:
                lost.add((case, other))
                pairs[family, winner, other].add(case)
    correct = 0.0
    ties = 0
    for family, methods, winner in contests:
        rates = {m: wins[family, m] / appearances[family, m] for m in methods}
        best = max(rates.values())
        tied = sum(value == best for value in rates.values())
        ties += tied > 1
        if rates[winner] == best:
            correct += 1 / tied
    flips = []
    for (family, a, b), left in sorted(pairs.items()):
        right = pairs.get((family, b, a))
        if a < b and right and len(left | right) >= 2:
            flips.append(dict(family=family, methods=[a, b], winners=[sorted(left), sorted(right)]))
    return dict(
        family_method_shortcut=dict(eligible=len(contests), expected_correct=correct, ties=ties),
        relative_winners=[dict(case=k, method=m) for k, m in sorted(won & lost)],
        within_family_flips=flips,
    )


def diagnostics(items, review, entries):
    """Summarize actual objective coefficients, independent of script length or count."""
    admitted = {r["assessment"]: r for r in review.values() if r.get("turns")}
    fields = ("family", "lineage", "mechanism", "case", "action", "scenario", "edit_method")
    mass = {key: Counter() for key in fields}
    selections = Counter()
    choice = multi = 0.0
    for row in items:
        r = admitted[row["assessment"]]
        case = r["case"]
        weight = row["weight"]
        for key in ("family", "lineage", "mechanism"):
            mass[key][entries[case][key]] += weight
        mass["case"][case] += weight
        mass["action"][row["action"]] += weight
        mass["scenario"][row["scenario"]] += weight
        if row["action"] == "test":
            mass["edit_method"][row["method"]] += weight
        if row["action"] == "finish":
            # The optimizer divides the row's mass equally among labelled tokens.
            if not 0 < row["choice_fraction"] <= 1:
                raise ValueError("Missing or invalid choice tokens")
            value = weight * row["choice_fraction"]
            choice += value
            if sum(t is not None for t in r.get("tests", r["methods"])) > 1:
                multi += value
                selections[str(r["selected"])] += value
    return dict(
        **{key + "_weight": dict(counter) for key, counter in mass.items()},
        max_call_weight=max((r["weight"] for r in items), default=0.0),
        effective_calls=1 / math.fsum(r["weight"] ** 2 for r in items) if items else 0.0,
        choice_token_weight=choice,
        multi_test_choice_token_weight=multi,
        multi_test_choice_token_weight_by_index=dict(selections),
        **_comparisons(admitted.values(), entries),
    )
