"""Public observations for ranking already matched training pairs.

The qualitative content and phenomenon tags are expert annotations. Historical
tags were assigned retrospectively. Neither utility nor any counts are drawn
from independent checks. Valid-wrong counts only stopped responses passing the
original format parser. Extra fields, mistyped values and free text may count,
so these are not estimates of incorrect knowledge. A blend failure requires
explicit graded failures at every tested fraction. An inconclusive result does
not qualify. Damage counts any shown program, including the rejected one.
"""

from pathlib import Path

from quiblet.cases import read_json
from quiblet.learning.assessment import score_outcomes
from quiblet.supervision import fingerprint
from tools import collection_history as history, content_grade, grade_expansion


def _losses(public, contract):
    roles = contract["behaviors"]
    errors = [
        after
        for q, before, after in public.values()
        if roles[q["task"]]["role"] == "regression"
        and before["grade"]["correct"]
        and not after["grade"]["correct"]
    ]
    if not errors:
        raise ValueError("No measured public regression")
    return dict(
        lost=len(errors), valid_wrong=sum(r["finish"] == "stop" and r["grade"]["valid"] for r in errors)
    )


def _comparison(shown, selected, blends):
    if (
        len(shown) not in (1, 2)
        or type(selected) is not int
        or selected not in range(len(shown))
        or not shown[selected]["success"]
        or shown[selected]["status"] != "graded"
        or not blends
    ):
        raise ValueError("Invalid public selection")
    winning = shown[selected]
    return dict(
        selected=selected,
        has_choice=len(shown) == 2,
        both_pass=len(shown) == 2 and all(r["success"] for r in shown),
        lower_total=len(shown) == 2 and winning["total_correct"] < shown[1 - selected]["total_correct"],
        shows_damage=any(r["damaged"] > 0 for r in shown),
        blend_fails=all(r["status"] == "graded" and not r["success"] for r in blends),
        public_utility=float(winning["utility"]),
    )


def _trial(path, trial, public, panel, grader):
    """Regrade each proposed answer against the same pinned public endpoints."""
    history._pin(path, trial["public_sha256"])
    raw = read_json(path)
    if raw["answers"].keys() != public.keys() or raw["patch"]["sha256"] != trial["patch_sha256"]:
        raise ValueError("Changed patch or public question set")
    records = []
    for key, (question, before, after) in public.items():
        row = raw["answers"][key]
        answer = row["proposed"]
        expected = grader.grade(question["expected"], answer["answer"])
        if answer["finish"] != "stop":
            expected["correct"] = False
        if (
            row["reference"] != before
            or row["updated"] != after
            or answer["id"] != key
            or answer["split"] != "development"
            or answer["role"] != "repaired"
            or answer["finish"] not in ("stop", "length")
            or answer["grade"] != dict(id=key, task=question["task"], **expected)
        ):
            raise ValueError("Changed public answers or grade")
        records.append(
            dict(
                id=key,
                behavior=question["task"],
                family=before["family"],
                critical=key in panel["contract"].get("critical_ids", []),
                reference=before["grade"]["correct"],
                updated=after["grade"]["correct"],
                proposed=expected["correct"],
            )
        )
    score = score_outcomes(records, panel["contract"], max_stable_damage=panel["max_stable_damage"])
    if score != trial["outcome"]:
        raise ValueError("Public trial outcome disagrees with answers")
    return history._summary(score, trial["reference_fraction"])


def _new(folder, pair, receipts, public, panel, grader):
    comparison = folder / "public-comparison"
    path = comparison / "choice.json"
    history._pin(path, read_json(folder / "lesson-intent.json")["choice_sha256"])
    choice = read_json(path)
    baseline = folder / "controls/selection.json"
    history._pin(baseline, choice["selection_sha256"])
    controls = read_json(baseline)
    tests, selected = choice["tests"], pair["selected"]
    if (
        len(tests) != 2
        or selected != choice["selected"]
        or selected not in (0, 1)
        or tests[selected]["method"] != choice["method"]
        or tests[selected]["patch_sha256"] != choice["patch_sha256"]
        or any(r["case_sha256"] != pair["case_sha256"] for r in (choice, controls))
    ):
        raise ValueError("Unrelated public lesson")
    rows = controls["public"][2:]
    if [r["reference_fraction"] for r in rows] != read_json(baseline.parent / "registration.json")[
        "fractions"
    ]:
        raise ValueError("Incomplete public blend comparison")
    blends = [
        _trial(baseline.parent / f"candidate-{i}/public.json", row, public, panel, grader)
        for i, row in enumerate(rows, 2)
    ]
    shown = []
    for test in tests:
        candidates = [row for row in choice["candidates"] if all(row[k] == v for k, v in test.items())]
        if len(candidates) != 1 or Path(test["strategy"]).name != test["strategy"]:
            raise ValueError("Unidentified displayed strategy")
        trial = candidates[0]
        directory = comparison / Path(test["strategy"]).stem
        history._pin(directory / "source" / test["strategy"], test["source_sha256"])
        if read_json(directory / "result.json") != trial:
            raise ValueError("Changed public trial")
        shown.append(_trial(directory / "public.json", trial, public, panel, grader))
    for arm, receipt in receipts.items():
        session = Path(pair["study"]) / "jobs" / pair[arm] / "attempt/session/session.json"
        history._pin(session, receipt["session"])
        record = read_json(session)
        if (
            record["selection"]["test"] != selected
            or record["selection"]["patch_sha256"] != choice["patch_sha256"]
        ):
            raise ValueError("Teacher chose a different public result")
        for actual, test, outcome in zip(record["tests"], tests, shown, strict=True):
            if (
                any(actual[k] != test[k] for k in ("strategy", "patch_sha256"))
                or history._summary(history._score_trial(actual, public, panel), test["reference_fraction"])
                != outcome
            ):
                raise ValueError("Displayed public outcome changed on replay")
    return dict(
        winner=choice["method"],
        shown=[t["method"] for t in tests],
        totals=[s["total_correct"] for s in shown],
        damaged=[s["damaged"] for s in shown],
        **_comparison(shown, selected, blends),
    )


def _old(prior, pair):
    if any(prior[k] != v for k, v in pair.items()):
        raise ValueError("Historical matched pair changed")
    trials = prior["public_trials"]
    shown = [trials[key] for key in prior["shown"]]
    blends = [r for r in trials.values() if r["reference_fraction"] is not None]
    name = prior["shown"][pair["selected"]]
    winner = "blend" if trials[name]["reference_fraction"] is not None else Path(name).stem
    return dict(
        winner=winner,
        shown=[
            "blend" if x["reference_fraction"] is not None else Path(k).stem
            for x, k in zip(shown, prior["shown"], strict=True)
        ],
        totals=[s["total_correct"] for s in shown],
        damaged=[s["damaged"] for s in shown],
        **_comparison(shown, pair["selected"], blends),
    )


def features(root: Path, summary: dict, registry: dict, audit: dict) -> dict:
    """Supply the combined matched export and the result of collection_history.audit()."""
    recipes = read_json(Path(root) / "collection.json")["recipes"]
    entries = [e for e in registry["cases"] if e["split"] == "train"]
    if (
        summary["registry_sha256"] != fingerprint(registry)
        or len(entries) != len(summary["pairs"])
        or {e["id"]: fingerprint(e) for e in entries}
        != {k: v["case_sha256"] for k, v in summary["pairs"].items()}
    ):
        raise ValueError("Require one matched pair per registered training case")
    result = {}
    for entry in entries:
        key = entry["id"]
        pair = summary["pairs"][key]
        slug = key.removeprefix("train-")
        prior = audit["cases"].get(key)
        panel_path, private = Path(entry["panel"]), Path(entry["directory"]) / "private.json"
        history._pin(panel_path, entry["panel_sha256"])
        history._pin(private, entry["private_sha256"])
        panel, screen = read_json(panel_path), read_json(private)["screen"]
        grader = grade_expansion if prior or slug == "banking" else content_grade
        public = history._screen(Path(screen["directory"]), screen["manifest_sha256"], repair_grader=grader)
        if prior:
            comparison = _old(prior, pair)
            content, phenomenon = history.PHENOMENA[slug]
        else:
            (recipe,) = [r for r in recipes if r["slug"] == slug]
            content, phenomenon = recipe["content"], recipe["phenomenon"]
            receipts = {}
            for arm in ("clean", "correction"):
                (receipts[arm],) = [r for r in summary[arm]["lessons"] if r["case"] == key]
            comparison = _new(Path(root) / slug, pair, receipts, public, panel, grader)
        result[key] = dict(
            **{k: entry[k] for k in ("id", "kind", "lineage", "family", "mechanism")},
            case_sha256=pair["case_sha256"],
            content=content,
            phenomenon=phenomenon,
            **comparison,
            **_losses(public, panel["contract"]),
        )
    return result
