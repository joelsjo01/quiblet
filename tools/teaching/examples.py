"""Verify corrections and matched decisions before balancing the supervised batch."""

from collections import Counter, defaultdict
from pathlib import Path

from quiblet.cases import verified_json
from quiblet.learning import batches, study
from quiblet.learning.rollout import tokenizer_for
from quiblet.supervision import fingerprint
from tools.edit_study import data, optimizer
from tools.teaching import admission, balance
from tools.teaching.curriculum import EXTRA


def _correction(job, result, record, model, panel):
    """Use only the scripted suffix after a sealed student history."""
    start = record["learning"]["start_turn"]
    if not result["grade"]["success"]:
        return [], "independent_check_failed"
    rows, _ = batches.supervised([result], model)
    actions = data.lesson_actions(job["teacher"])
    suffix = record["turns"][start:]
    data.check_script(
        dict(
            turns=[dict(t, turn=i) for i, t in enumerate(suffix)], generations=record["generations"][start:]
        ),
        job["teacher"],
    )
    if (
        start <= 0
        or len(record["tests"]) != len(job["methods"])
        or any(t.get("teacher") for t in record["generations"][:start])
        or [r["turn"] for r in rows] != [start + i for i in job["labels"]]
        or result["grade"]["test"] != actions[-1]["test"]
        or record["tests"][result["grade"]["test"]]["validation"]["empty"]
    ):
        raise ValueError("Invalid student correction")
    measured = admission.screen(record, panel)
    if len(measured) != sum(bool(t["valid"]) for t in record["tests"]):
        return [], "incomplete_public_evidence"
    status = admission.choice(measured, actions[-1])
    return (rows if status == "admitted" else []), status


def _evidence(record):
    """Bind the whole public score breakdown and patch, not just aggregate accuracy."""
    tests = []
    for t in record["tests"]:
        if t["valid"]:
            scores = t["development"]["scores"]
            tests.append(
                dict(
                    patch=t["patch_sha256"],
                    scores=fingerprint(scores),
                    correct=sum(
                        scores[s]["summary"]["totals"]["candidate_correct"] for s in ("fit", "verify")
                    ),
                )
            )
        else:
            tests.append(None)
    return dict(
        opening=record["turns"][0]["prompt_tokens_sha256"],
        history=[fingerprint(t["actions"]) for t in record["turns"][:-1]],
        tests=tests,
    )


def _paired(a, b, *, reversal):
    if (
        a["opening"] != b["opening"]
        or len(a["history"]) != len(b["history"])
        or any(t is None for t in a["tests"] + b["tests"])
    ):
        return False
    differences = sum(x != y for x, y in zip(a["history"], b["history"], strict=True))
    if reversal:
        return (
            differences == 2
            and len(a["tests"]) == 2
            and a["tests"] == b["tests"][::-1]
            and (a["selected"], b["selected"]) == (0, 1)
        )
    return (
        differences == 1
        and len(a["tests"]) == len(b["tests"]) == 6
        and [i for i in range(6) if a["tests"][i] != b["tests"][i]] == [a["selected"]]
    )


def _match(review, rows):
    admitted = {}
    for key, row in review.items():
        if not rows.get(key) or row["scenario"] not in {"order-0", "order-1", "reconsider", "decline"}:
            continue
        identity = row["case"], row.get("pair"), row["scenario"]
        if identity in admitted:
            raise ValueError(f"Duplicate side of a teaching comparison: {identity}")
        admitted[identity] = key
    for case, pair in {(c, p) for c, p, _ in admitted}:
        for left, right in (("order-0", "order-1"), ("reconsider", "decline")):
            first, second = admitted.get((case, pair, left)), admitted.get((case, pair, right))
            if not (first or second):
                continue
            if first and second and _paired(review[first], review[second], reversal=left == "order-0"):
                review[first]["paired"] = second
                review[second]["paired"] = first
                continue
            # A useful stand-alone submission remains valid if a proposed
            # refusal lacked evidence. A lone order example can teach position.
            for k in (first, second):
                if k and review[k]["scenario"] != "reconsider":
                    review[k]["status"] = "unmatched_comparison"
                    rows.pop(k)


TECHNIQUES = {
    "attention": "component",
    "mlp": "component",
    "depth": "depth-dependent interpolation",
    "blend": "global interpolation",
    "calibrated": "fit-calibrated interpolation",
    "sparse": "element selection",
    "shrink": "element selection",
    "columns": "channel selection",
    "channels": "channel selection",
    "contrast": "output-margin correction",
    "margin": "output-margin correction",
    "residual": "output-margin correction",
    "first": "output-margin correction",
    "anchored": "output-margin correction",
    "protected": "protected projection",
    "distill": "hidden-state transfer",
    "regmean": "sequential regression",
    "cycles": "row realignment",
}


def _summary(items, review, entries):
    by_action, by_kind, by_method = Counter(), Counter(), Counter()
    method_mass = Counter()
    seen, patches, programs, positions = set(), set(), set(), Counter()
    num_late = direct = shortcut = comparisons = 0
    long_tests = late_tests = 0
    for row in items:
        name, prior = row["action"], row["prior"]
        by_action[name] += 1
        if name == "test":
            programs.add(fingerprint(row["tokens"]))
            direct += prior == "test"
            long_tests += len(row["prompt"]) >= 7000
            late_tests += row["turn"] >= 8
        num_late += row["turn"] >= 8
    for r in review.values():
        if not r.get("turns"):
            continue
        entry = entries[r["case"]]
        seen.add(r["case"])
        by_kind[entry["kind"]] += 1
        if "selected" not in r:
            continue
        i = r["selected"]
        patches.add((r["case"], r["tests"][i]["patch"]))
        by_method[r["method"]] += 1
        method_mass[r["method"]] += r["mass"]
        valid = [index for index, t in enumerate(r["tests"]) if t is not None]
        n = len(valid)
        i = valid.index(i)
        if n > 1:
            positions["first" if i == 0 else "last" if i == n - 1 else "middle"] += 1
        if 1 < n < 6:
            comparisons += 1
            shortcut += i == (0 if r["inspected"] else n - 1)
    scenarios = Counter(r["scenario"] for r in review.values() if r.get("turns"))
    reversals = {r["case"] for r in review.values() if r.get("paired") and r["scenario"] == "order-0"}
    lower = {r["case"] for r in review.values() if r.get("turns") and r.get("lower_total")}
    secondary = {r["case"] for r in review.values() if r.get("turns") and r["scenario"] == "alternative"}
    gaps = []
    for ok, reason in (
        (len(items) >= 80, "fewer than 80 decisions"),
        (by_action["test"] >= 30, "fewer than 30 edit decisions"),
        (len(seen) >= 11 and len(by_method) >= 7, "limited task or program coverage"),
        (late_tests >= 5 and long_tests >= 5, "limited late or long-context edits"),
        (direct >= 8, "limited direct changes of approach"),
        (len(reversals) >= 3 and positions["middle"] >= 2, "insufficient position counterexamples"),
        (lower, "no verified choice over a higher-total alternative"),
        (by_action["stop"] >= 2, "few supported refusals at exhaustion"),
        (scenarios["correction"] >= 2, "few real student corrections"),
        (secondary & {"train-" + k for k in EXTRA}, "no new qualified checkpoint pair"),
    ):
        if not ok:
            gaps.append(reason)
    return dict(
        decisions=len(items),
        tokens=sum(len(r["tokens"]) for r in items),
        cases=sorted(seen),
        scenarios=dict(scenarios),
        families=sorted({entries[k]["family"] for k in seen}),
        lineages=sorted({entries[k]["lineage"] for k in seen}),
        by_action=dict(by_action),
        distinct_program_families=sorted({TECHNIQUES[k] for k in by_method if k != "student"}),
        submission_trajectory_weight=dict(method_mass),
        investigations_by_kind=dict(by_kind),
        submitted_methods=dict(by_method),
        distinct_edit_programs=len(programs),
        distinct_case_patches=len(patches),
        direct_revisions=direct,
        late_calls=num_late,
        late_edits=late_tests,
        long_context_edits=long_tests,
        selection=dict(positions),
        reversed_pairs=sorted(reversals),
        lower_total_wins=sorted(lower),
        inspection_shortcut=dict(correct=shortcut, eligible=comparisons),
        gaps=gaps,
        review=review,
    )


def _choice_fraction(tokenizer, row, selected):
    """Measure loss assigned to the answer digit at its actual token boundary."""
    answer = tokenizer.decode(row["tokens"], skip_special_tokens=False)
    before, marker, after = answer.partition("<parameter=test>\n")
    value = str(selected)
    if not marker or not after.startswith(value + "\n</parameter>"):
        raise ValueError("Missing selected test in target")
    prefix = tokenizer.encode(before + marker, add_special_tokens=False)
    choice = tokenizer.encode(value, add_special_tokens=False)
    if row["tokens"][: len(prefix) + len(choice)] != prefix + choice:
        raise ValueError("Test index crosses a token boundary")
    return len(choice) / len(row["tokens"])


def _curate(proposed, review):
    """Keep distinct states for the same program, without copying identical lessons.

    A test after a student's own work, a real recovery, and a clean start teach
    different decisions. Varying the foil after a test cannot change its value.
    Never remove the matched final choice. That turn sees the actual alternatives.
    """
    seen = set()
    for key, rows in proposed.items():
        info = review[key]
        for row in rows:
            if row["action"] == "test":
                if info["scenario"] == "correction":
                    situation = "live"
                elif info["scenario"] == "open":
                    situation = "opening"
                else:
                    # Preserve both an immediate retry and one after a score
                    # check. Long contexts have different failure modes.
                    situation = (info["selected"] > 0, row["turn"] >= 8, row["prior"])
                identity = (info["case"], tuple(row["tokens"]), situation)
                if identity in seen:
                    info.setdefault("redundant_edits", []).append(row["turn"])
                    continue
                seen.add(identity)
            yield key, row


def assemble(current):
    entries = {c["id"]: c for c in current.plan["cases"]["cases"]}
    proposed, review = {}, {}
    tokenizer = tokenizer_for(current.model)
    for spec in current.plan["jobs"]:
        if spec["kind"] != "teach":
            continue
        key = spec["id"]
        case, result = spec["case"], current.results[key]
        if key in review or current.cases[case, "train"] != entries[case]:
            raise ValueError("Duplicated lesson or different training case")
        info = review[key] = dict(case=case, scenario=spec["scenario"], pair=spec["pair"])
        job = current.resolve(spec)
        if job is None:
            if result.get("skipped") != "No eligible student continuation":
                raise ValueError("Inconsistent skipped lesson")
            info.update(status=result["skipped"])
            continue
        record = current._verified_attempt(job, result)
        entry = entries[case]
        panel = verified_json(Path(entry["panel"]), entry["panel_sha256"])
        select = _correction if "prefix" in job else admission.select
        rows, status = select(job, result, record, current.model, panel)
        info.update(status=status, assessment=result["grade_sha256"], methods=job["methods"])
        if not rows:
            continue
        info.update(_evidence(record))
        if status == "admitted":
            i = result["grade"]["test"]
            info.update(
                selected=i,
                method=job["methods"][i].split("-")[0],
                inspected=any(a["action"] == "python" for t in record["turns"] for a in t["actions"]),
                lower_total=any(t and t["correct"] > info["tests"][i]["correct"] for t in info["tests"]),
            )
        start = record["learning"]["start_turn"]
        for row in rows:
            n = row["turn"]
            if n - start not in job["labels"] or row["case"] != fingerprint(entry):
                raise ValueError("Unregistered label or case")
            name = record["turns"][n]["actions"][0]["action"]
            last = record["turns"][n - 1]["actions"] if n else []
            row.update(
                action=name,
                prior=last[0]["action"] if last else None,
                scenario=job["scenario"],
                method=job["methods"][info["selected"]] if name == "test" else None,
                choice_fraction=_choice_fraction(tokenizer, row, info["selected"]) if name == "finish" else 0,
            )
        proposed[key] = rows
    _match(review, proposed)
    groups = defaultdict(list)
    seen = set()
    for key, row in _curate(proposed, review):
        h = fingerprint(row["prompt"])
        if h in seen:
            raise ValueError("Duplicate or conflicting native prompt")
        seen.add(h)
        groups[review[key]["case"]].append(row)
        review[key].setdefault("turns", []).append(row["turn"])
    weighted = balance.balance(groups, entries)
    diagnostics = balance.diagnostics(weighted, review, entries)
    items = [
        {
            k: v
            for k, v in row.items()
            if k not in ("action", "prior", "method", "scenario", "choice_fraction")
        }
        for row in weighted
    ]
    if items:
        optimizer.validate(study.update_job(current.plan, "sft", current.results["base"], items))
    mass = Counter()
    for r in items:
        mass[r["assessment"]] += r["weight"]
    for info in review.values():
        info["mass"] = mass[info.get("assessment")]
    report = _summary(weighted, review, entries)
    report.update(diagnostics, items_sha256=fingerprint(items))
    if len(report["within_family_flips"]) < 2 or len(report["relative_winners"]) < 3:
        report["gaps"].append("insufficient changes in the best relative choice")
    if len(report["distinct_program_families"]) < 6:
        report["gaps"].append("limited intervention families")
    return items, report
