"""Rebuild a separate, balanced SFT candidate from verified training evidence. Never train."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from quiblet import investigator as gen
from quiblet.learning import journal, study
from quiblet.learning.rollout import tokenizer_for
from quiblet.learning.teacher import teacher_example
from quiblet.supervision import fingerprint
from tools import (
    anchored_transfer,
    early_lessons,
    lesson_trials as trials,
    precision_edits,
    protected_retry,
    repair_followup,
    teaching_balance,
    teaching_data,
)
from tools.edit_study import collection, design, inputs, optimizer, runner


def _restore(current):
    root = current.root
    reg = gen.read(root / "registration.json")
    jobs = current.plan["jobs"]
    if reg["plan"] != current.plan or reg["base"] != current.base or (root / "extensions.json").exists():
        raise ValueError("Unexpected lesson registration")
    current.registration = reg
    current.identity = fingerprint(reg)
    current.guard()
    journal._verify_history(root, reg, jobs)
    current.results = gen.read(root / "study.json")["results"]
    if set(current.results) != {"base", *(j["id"] for j in jobs)}:
        raise ValueError("Incomplete lesson collection")
    return current


def _read_trial(original, tag, seed, jobs, source):
    paths = [Path(trials.__file__), Path(source)]
    plan = trials._plan(original, jobs, paths, tag, seed)
    current = _restore(trials.Trials(plan, design.output(f"repair-{tag}-1")))
    review = current.review()
    if review != gen.read(current.root / "review.json"):
        raise ValueError("Changed trial review")
    # Trials independently grades each script. Rejoin the matched arms
    # from the reconstructed plan only after verifying the stored verdict.
    by_id = review["review"]
    return current, {j["id"]: dict(by_id[j["id"]], pair=j["pair"]) for j in plan["jobs"]}


def _paired_finishes(rows, review):
    """Match the actual index-token coefficients in each order reversal."""
    finishes = {r["job"]: r for r in rows if r["action"] == "finish"}
    for key, row in finishes.items():
        a = review[key]
        if a["scenario"] not in ("order-0", "order-1"):
            continue
        mate = a["paired"]
        other = finishes.get(mate)
        if (
            not other
            or review[mate].get("paired") != key
            or row["case"] != other["case"]
            or row["choice_fraction"] != other["choice_fraction"]
        ):
            raise ValueError("Mismatched order reversal")
        if a["scenario"] == "order-0":
            if not teaching_data._paired(a, review[mate], reversal=True):
                raise ValueError("Changed comparison evidence")
            row["weight"] = other["weight"] = (row["weight"] + other["weight"]) / 2


def prioritize(items, review):
    """Keep opening choices and case/action totals fixed while prioritizing later corrections."""
    groups = defaultdict(list)
    for row in items:
        groups[row["case"], row["action"], row["turn"] == 0].append(row)
    indexed = {}
    for group in groups.values():
        values = [
            r["weight"] * (0.5 if r["outperformed"] else 1) * (2 if r["scenario"] == "correction" else 1)
            for r in group
        ]
        mass = math.fsum(r["weight"] for r in group)
        weights = teaching_balance._allocate(values, [teaching_balance._CALL_LIMIT] * len(group), mass)
        if not math.isclose(math.fsum(weights), mass, abs_tol=1e-12):
            raise ValueError("Unallocated lesson weight")
        for r, w in zip(group, weights, strict=True):
            indexed[r["job"], r["turn"]] = dict(r, weight=w)
    out = [indexed[r["job"], r["turn"]] for r in items]
    _paired_finishes(out, review)
    return out


def _features(rows):
    first, methods = Counter(), Counter()
    for r in rows:
        if r["turn"] == 0:
            first[r["action"]] += r["weight"] / len(r["tokens"])
        if r["action"] == "test":
            methods[r["method"]] += r["weight"]
    return dict(
        weaker_edit_weight=math.fsum(r["weight"] for r in rows if r["outperformed"]),
        real_correction_weight=math.fsum(r["weight"] for r in rows if r["scenario"] == "correction"),
        replayed_opening_weight=math.fsum(r["weight"] for r in rows if r["scenario"] == "early"),
        opening_test_token_share=first["test"] / math.fsum(first.values()),
        max_weight=max(r["weight"] for r in rows),
        edit_weight=dict(methods),
        effective_calls=1 / math.fsum(r["weight"] ** 2 for r in rows),
    )


def _dominated(screens):
    return {
        (case, patch)
        for case, results in screens.items()
        for patch, measured in results.items()
        if any(
            collection._choice({0: alt, 1: measured}, {"test": 0}) == "admitted"
            for key, alt in results.items()
            if key != patch
        )
    }


def _admitted_rows(current, info, key, tok):
    """The registered verdict admits turns. Re-encode the exact observed prompts and actions."""
    result = current.results[key]
    grade = result["grade"]
    record = inputs._read(
        current.root / "jobs" / key / "attempt/session/session.json", grade["session_sha256"]
    )
    entry = current.cases[info["case"], "train"]
    if (
        result["grade_sha256"] != info["assessment"]
        or fingerprint(entry) != grade["case_sha256"]
        or any(info[k] != v for k, v in teaching_data._evidence(record).items())
        or not grade["assisted"]
        or grade["eligible_for_rl"]
    ):
        raise ValueError("Changed case, assessment or evidence")
    panel = inputs._read(Path(entry["panel"]), entry["panel_sha256"])
    measured = collection._screen(record, panel)
    selected = info.get("selected")
    if selected is not None:
        if (
            not grade["replayed"]
            or not grade["success"]
            or grade["test"] != selected
            or info["tests"][selected]["patch"] != grade["patch_sha256"]
            or collection._choice(measured, dict(test=selected)) != "admitted"
        ):
            raise ValueError("Expected a verified public choice")
    elif info["status"] != "justified_stop" or grade["submitted"] or not collection._justified_stop(measured):
        raise ValueError("Unverified stop")
    rows = []
    for i in info["turns"]:
        turn = record["turns"][i]
        [action] = turn["actions"]
        kind = action["action"]
        protocol = inputs._read(Path(turn["protocol"]), turn["protocol_sha256"])
        generation = record["generations"][i]
        if "teacher" not in generation or i < record["learning"]["start_turn"]:
            raise ValueError("Student action cannot supply a supervised target")
        row = teacher_example(protocol, generation["final_response"], tok)
        expected = inputs._read(
            Path(turn["generation"]).parent / "response-tokens.json", generation["response_tokens_sha256"]
        )
        if (
            turn["prompt_tokens_sha256"] != fingerprint(row["prompt"])
            or row["tokens"] != expected
            or (kind == "test" and turn["observations"][0]["test"] != selected)
            or (kind == "finish" and action["test"] != selected)
        ):
            raise ValueError("Changed prompt or unselected repair")
        if info["scenario"] == "early":
            opening = [t["actions"][0] for t in record["turns"][:i]]
            tools = [m["name"] for m in protocol["messages"] if m["role"] == "tool"]
            if fingerprint(opening) != info["origin"]["actions"] or tools != [a["action"] for a in opening]:
                raise ValueError("Missing or altered student lead-in")
        if info["pair"] == "details":
            details = [json.loads(m["content"]) for m in protocol["messages"] if m.get("name") == "scores"]
            if len(details) != 2 or any(
                d.get("test") != j
                or d.get("split") != "verify"
                or d.get("patch_sha256") != info["tests"][j]["patch"]
                or d.get("by_behavior")
                != record["tests"][j]["development"]["scores"]["verify"]["summary"]["by_behavior"]
                for j, d in enumerate(details)
            ):
                raise ValueError("Per-behavior evidence missing from the actual prompt")
        row.update(
            generation=turn["generation_sha256"],
            case=grade["case_sha256"],
            assessment=info["assessment"],
            turn=i,
            job=key,
            action=kind,
            scenario=info["scenario"],
            method=info["methods"][selected] if kind == "test" else None,
            choice_fraction=teaching_data._choice_fraction(tok, row, selected) if kind == "finish" else 0,
        )
        rows.append(row)
    return rows, measured.get(selected)


def _check_archive(rows, archive):
    """Reconstruct every original target before filtering or reweighting any of them."""

    def identity(r):
        return r["assessment"], r["turn"]

    rebuilt = {identity(r): r for r in rows}
    if len(rebuilt) != len(rows) or len(archive) != len(rows):
        raise ValueError("Missing or repeated original lesson")
    for saved in archive:
        actual = rebuilt.pop(identity(saved), None)
        if actual is None or any(actual[k] != v for k, v in saved.items() if k != "weight"):
            raise ValueError("Original lesson changed during reconstruction")


def _prepare(sources, entries, tok):
    seen, histories, review, rows = set(), set(), {}, {}
    screens = defaultdict(dict)
    reports = defaultdict(set)
    for current, decisions in sources:
        detail_jobs = [k for k, x in decisions.items() if x.get("pair") == "details"]
        if detail_jobs and (
            len(detail_jobs) != 4 or any(not decisions[k].get("candidate_turns") for k in detail_jobs)
        ):
            raise ValueError("Missing or rejected detailed comparison")
        for key, x in decisions.items():
            turns = x.get("turns", x.get("candidate_turns"))
            if not turns:
                continue
            if key in review:
                raise ValueError("Overlapping trial names")
            info = review[key] = dict(x, turns=turns)
            rows[key], measured = _admitted_rows(current, info, key, tok)
            if measured:
                patch = info["tests"][info["selected"]]["patch"]
                reports[info["case"]].add(info["tests"][info["selected"]]["scores"])
                if screens[info["case"]].setdefault(patch, measured) != measured:
                    raise ValueError("Public outcomes changed for the same patch")
            for row in rows[key]:
                history = trials.history_key(info, row["turn"])
                prompt = fingerprint(row["prompt"])
                if prompt in seen or history in histories:
                    raise ValueError("Duplicate or conflicting prompt")
                seen.add(prompt)
                histories.add(history)
        if current.root == repair_followup.PARENT:
            _check_archive(
                [r for k in decisions for r in rows.get(k, [])],
                inputs._read(current.root / "decisions.json", repair_followup.PINS["decisions"]),
            )
    # A pooled score hides why these two comparisons favor one repair. Keep
    # their edits but teach the final preference only with the detailed view.
    held = []
    for key in ("trial-048", "trial-049", "followup-008", "followup-009"):
        held.extend([dict(job=key, turn=r["turn"]) for r in rows[key] if r["action"] == "finish"])
        rows[key] = [r for r in rows[key] if r["action"] != "finish"]
    if len(held) != 4:
        raise ValueError("Changed tradeoff comparisons")
    details = {k: v for k, v in review.items() if v["pair"] == "details"}
    teaching_data._match(details, rows)
    if any(not v.get("paired") for v in details.values()):
        raise ValueError("Incomplete detailed comparison")
    weaker = _dominated(screens)
    groups = defaultdict(list)
    for key, group in rows.items():
        x = review[key]
        for row in group:
            row["outperformed"] = (
                row["action"] == "test" and (x["case"], x["tests"][x["selected"]]["patch"]) in weaker
            )
            groups[x["case"]].append(row)
    base = teaching_balance.balance(groups, entries)
    chosen = prioritize(base, review)
    return chosen, dict(
        held_finishes=held,
        before=_features(base),
        after=_features(chosen),
        labels_considered=len(seen),
        cases={
            c: dict(
                decisions=len(groups[c]),
                patches=len(screens[c]),
                public_reports=len(reports[c]),
                weight=math.fsum(r["weight"] for r in chosen if review[r["job"]]["case"] == c),
                edits=Counter(r["method"] for r in groups[c] if r["action"] == "test"),
                weaker_edits=sum(r["outperformed"] for r in groups[c]),
            )
            for c in entries
        },
    )


def build(*, early):
    trials.previous()
    original = repair_followup.parent_study()
    first = _restore(repair_followup.Followup(original, trials.FIRST))
    sources = [
        (original, gen.read(original.root / "mixture.json")["review"]),
        (first, gen.read(first.root / "review.json")["review"]),
        _read_trial(original, "precision", 5101, trials.precision_jobs(), precision_edits.__file__),
        _read_trial(original, "guarded", 5301, protected_retry.jobs(), protected_retry.__file__),
        _read_trial(original, "transfer", 5401, anchored_transfer.jobs(), anchored_transfer.__file__),
    ]
    if early:
        sources.append(
            _read_trial(original, "early", 5201, early_lessons.jobs(original), early_lessons.__file__)
        )
    entries = {c["id"]: c for c in original.plan["cases"]["cases"]}
    chosen, report = _prepare(sources, entries, tokenizer_for(original.model))
    items = [
        {k: r[k] for k in ("prompt", "tokens", "mask", "generation", "case", "assessment", "turn", "weight")}
        for r in chosen
    ]
    optimizer.validate(study.update_job(original.plan, "sft", original.results["base"], items))
    report.update(
        sources={
            s.root.name: gen.sha(s.root / ("report.json" if s is original else "review.json"))
            for s, _ in sources
        },
        code=gen.sha(Path(__file__)),
        items_sha256=fingerprint(items),
        decisions=len(items),
        tokens=sum(len(r["tokens"]) for r in items),
        actions=Counter(r["action"] for r in chosen),
        scripts=len({tuple(r["tokens"]) for r in chosen if r["action"] == "test"}),
        weights=[
            dict(job=r["job"], turn=r["turn"], weight=r["weight"], weaker_edit=r["outperformed"])
            for r in chosen
        ],
    )
    for s, _ in sources:
        s.guard()
    trials.previous()
    return items, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--early", action="store_true", help="Include the completed early-recovery trials")
    args = parser.parse_args()
    items, report = build(early=args.early)
    root = design.output("candidate-" + fingerprint(report)[:16])
    root.mkdir(mode=0o700, exist_ok=True)
    with journal.locked_output(root):
        runner._bind(root / "decisions.json", items)
        runner._bind(root / "audit.json", report)
    print(root)
    print(json.dumps({k: v for k, v in report.items() if k not in ("weights", "cases")}, indent=2))
