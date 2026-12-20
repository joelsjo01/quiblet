"""Recompute the evidence behind the 12 completed pairs. Never run a policy or load weights."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean

from quiblet import checkpoint_screen as screen
from quiblet.cases import digest, read_json
from quiblet.learning.assessment import score_outcomes
from quiblet.supervision import fingerprint
from tools import grade_boxes, grade_expansion, grade_orders, grade_trace

ROOT = Path(__file__).resolve().parents[1]
COLLECTION = ROOT / "artifacts/expansion-20261219/collection-v2"
SNAPSHOT = ROOT / "artifacts/diversity-20261220/review/source-snapshot"
PLAN = "cf10f6b6a80ea792330da020133528f7f7f7d7c2fdce3c866ac9b251cb75790a"
EXPORT = "a204e6eb6e2f46e0ea6aac7d6c9b68ac04067a4b179224c5320f0047693f2da4"
PROGRESS = "403d23a156de1c336bff3af0db0c6d0f92c2b6acc84237b8f33fe0f78a556b57"
GRADERS = {"orders": grade_orders, "arithmetic": grade_boxes, "trace": grade_trace, "repair": grade_expansion}

# Qualitative review of the declared regression, not a new correct/incorrect label.
# An omitted field does not prove that the underlying knowledge was lost.
PHENOMENA = {
    "carry": ("substantive", "Incorrect numerical sums after multiplication tuning"),
    "orders": ("mixed", "Changes to literal dates plus wrong answers on year questions"),
    "trace": ("mixed", "Line number types plus extra fields and incorrect lookup answers"),
    "search-query-gen-135": ("format", "Quoted inventory counts"),
    "extract": ("format", "Unrequested shipment metadata, often truncated"),
    "granite-json": ("mixed", "Malformed lookup replies and omitted numbers"),
    "sql": ("format", "Trailing punctuation on correct equations"),
    "jp-fields": ("format", "Codes embedded in unrequested contact records"),
    "fewnerd": ("mixed", "Omitted inventory count field"),
    "action-router-135": ("format", "Boolean fields split across two records"),
    "trace-localizer-135": ("format", "Nested object flattened into sibling fields"),
    "action-router-360": ("format", "Quoted Boolean values"),
}


def _pin(path, expected):
    if path.is_symlink() or digest(path) != expected:
        raise ValueError(f"Changed historical file: {path}")


def verify_sources(directory, pins):
    """Verify one complete source tree as data without importing code from it."""
    directory = Path(directory).absolute()
    if not pins or directory.resolve() != directory:
        raise ValueError("Missing or linked collection sources")
    for name, checksum in pins.items():
        path = directory / name
        if (
            Path(name).is_absolute()
            or path.resolve() != path
            or not path.is_file()
            or digest(path) != checksum
        ):
            raise ValueError(f"Changed archived dependency: {name}")


def _records(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def _screen(folder, checksum, *, repair_grader=grade_expansion):
    """Read only measured development answers using the original input, grade and output pins."""
    _pin(folder / "manifest.json", checksum)
    manifest = read_json(folder / "manifest.json")
    (pack,) = manifest["profile"]["packs"]
    spec = manifest["profile"]["packs"][pack]
    module = repair_grader if pack == "repair" else GRADERS[pack]
    pins = manifest["sources"][pack]
    _pin(Path(module.__file__), pins["grading.py"])
    path = folder / spec["path"] / "inputs.jsonl"
    _pin(path, pins["inputs.jsonl"])
    ids = manifest["endpoints"]["original"]
    if not spec["require_stop"] or ids.keys() != manifest["endpoints"]["updated"].keys():
        raise ValueError("Unexpected endpoint coverage or completion requirement")
    questions = {q["id"]: q for q in _records(path) if q["id"] in ids}
    rows = {}
    for row in read_json(folder / "rendered-inputs.json"):
        if row["split"] != "development":
            continue
        key = row["id"]
        question = questions.pop(key)
        ends = []
        for role in ("original", "updated"):
            file = screen.answerfile(folder, role, row)
            _pin(file, manifest["endpoints"][role][key])
            answer = read_json(file)
            grade = module.grade(question["expected"], answer["answer"])
            if answer["finish"] != "stop":
                grade["correct"] = False
                if "single_box" in grade:
                    grade["single_box"] = False
            if (
                answer["role"] != role
                or answer["split"] != "development"
                or answer["grade"] != dict(id=key, task=question["task"], **grade)
            ):
                raise ValueError("Endpoint grade changed")
            ends.append(answer)
        rows[key] = (question, *ends)
    if questions or rows.keys() != ids.keys():
        raise ValueError("Missing or repeated measured question")
    return rows


def _markers(q, wrong):
    """Overlapping descriptive counts, never replacements for grades."""
    expected = q["expected"]
    task, text = q["task"], wrong["answer"].strip()
    marks = Counter(n=1)
    if wrong["finish"] == "length":
        marks["capped"] += 1
    if isinstance(expected, str):
        if expected in text:
            marks["answer_in_text"] += 1
        if task == "plain" and re.findall(r"\d+", text) == [expected]:
            marks["sole_number_correct"] += 1
    if type(expected) is int:
        if wrong["grade"]["valid"]:
            marks["valid_wrong_number"] += 1
        if str(expected) in re.findall(r"\d+", text):
            marks["number_in_text"] += 1
    if not isinstance(expected, dict):
        return marks
    if (
        "equation" in expected
        and text.endswith(".")
        and grade_expansion.grade(expected, text[:-1])["correct"]
    ):
        marks["final_period"] += 1
    if task == "bool" and re.fullmatch(r'\{"id":"\d+"\}\{"paid":"(true|false)"\}', text):
        joined = text.replace("}{", ",").replace('"true"', "true").replace('"false"', "false")
        if grade_expansion.grade(expected, joined)["correct"]:
            marks["two_objects_quoted_boolean"] += 1
    if task in ("symbol", "ticket-string") and next(iter(expected.values())) in text:
        marks["sole_value_in_text"] += 1
    if set(expected) == {"units"} and str(expected["units"]) in re.findall(r"\d+", text):
        marks["number_in_text"] += 1
    if match := re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL):
        if grade_expansion.grade(expected, match[1])["correct"]:
            marks["first_fence_correct"] += 1
    try:
        obj = json.loads(
            text, object_pairs_hook=grade_expansion._unique, parse_constant=grade_expansion._reject
        )
    except (ValueError, RecursionError):
        return marks
    if not isinstance(obj, dict):
        return marks
    if task == "stock" and "count" not in obj:
        marks["count_absent"] += 1
    for field in ("count", "paid", "line", "value"):
        if field in obj and field in expected:
            if str(obj[field]).lower() == str(expected[field]).lower() and type(obj[field]) is not type(
                expected[field]
            ):
                if grade_expansion._same({**obj, field: expected[field]}, expected):
                    marks["type_only"] += 1
    if task in ("normalize", "literal") and obj.keys() == expected.keys():
        if obj["date"] != expected["date"] and dict(obj, date=expected["date"]) == expected:
            marks["date_field_only"] += 1
    if task == "nested" and obj == dict(
        status=expected["status"], address=expected["address"]["name"], zone=expected["address"]["zone"]
    ):
        marks["flattened"] += 1
    return marks


def _evidence(public, independent, roles):
    def shape(q):
        return q["task"], re.sub(r"\d+", "#", " ".join(q["prompt"].split()))

    seen = {shape(q) for q, _, _ in public.values()}
    overlap = sum(shape(q) in seen for q, _, _ in independent.values())
    counts = {task: Counter() for task in roles}
    for q, a, b in independent.values():
        task = q["task"]
        if a["grade"]["correct"] == b["grade"]["correct"]:
            continue
        if roles[task] == "regression" and a["grade"]["correct"]:
            counts[task].update(_markers(q, b))
        if roles[task] == "gain" and b["grade"]["correct"]:
            counts[task].update(_markers(q, a))

    def total(role):
        return sum((counts[t] for t in counts if roles[t] == role), Counter())

    return dict(
        loss_diagnostics=total("regression"),
        gain_diagnostics=total("gain"),
        diagnostics_by_task=counts,
        template_overlap=overlap / len(independent),
        overlap_questions=overlap,
        independent_questions=len(independent),
    )


def _summary(score, fraction=None):
    f = score["items"]
    return dict(
        success=score["success"],
        status=score["status"],
        utility=score["objective"]["utility"],
        reference_fraction=fraction,
        total_correct=f["proposed"],
        total_retained=f["retained"],
        total_recovered=f["recovered"],
        **{k: score["objective"][k] for k in ("lost", "recovered", "gains", "retained", "stable", "damaged")},
    )


def _score_trial(test, public, panel):
    evidence = test["development"]["inference"]
    remaining = dict(public)
    records = []
    for split in ("fit", "verify"):
        for reply in evidence[split]["examples"]:
            key = reply["id"]
            q, before, after = remaining.pop(key)
            records.append(
                dict(
                    id=key,
                    family=q["family"],
                    behavior=q["task"],
                    critical=key in panel["contract"].get("critical_ids", []),
                    reference=before["grade"]["correct"],
                    updated=after["grade"]["correct"],
                    proposed=reply["grade"]["correct"],
                )
            )
    if remaining:
        raise ValueError("Teacher omitted measured public examples")
    return score_outcomes(records, panel["contract"], max_stable_damage=panel["max_stable_damage"])


def _arms(root, summary):
    arms = {}
    for arm in ("clean", "correction"):
        report = summary[arm]
        file = root / "matched" / (arm + ".jsonl")
        _pin(file, report["sha256"])
        receipts = {r["case"]: r for r in report["lessons"]}
        if len(receipts) != len(report["lessons"]) or receipts.keys() != summary["pairs"].keys():
            raise ValueError("Unexpected lesson receipts")
        examples = list(_records(file))
        if len(examples) != report["decisions"]:
            raise ValueError("Missing or repeated supervision")
        for key, pair in summary["pairs"].items():
            receipt = receipts[key]
            job = Path(pair["study"]) / "jobs" / pair[arm] / "attempt"
            file = job / "session/session.json"
            _pin(file, receipt["session"])
            _pin(job / "grade/assessment.json", receipt["assessment"])
            grade = read_json(job / "grade/assessment.json")
            rows = [r for r in examples if r["case"] == pair["case_sha256"]]
            start = receipt["start_turn"]
            if (
                not grade["success"]
                or not grade["replayed"]
                or grade["eligible_for_rl"]
                or grade["split"] != "train"
                or grade["case_sha256"] != pair["case_sha256"]
                or grade["session_sha256"] != receipt["session"]
                or grade["test"] != pair["selected"]
                or len(rows) != receipt["decisions"]
                or sum(sum(r["mask"]) for r in rows) != receipt["labels"]
                or start != (0 if arm == "clean" else 4)
                or any(
                    r["turn"] != i
                    or r["assessment"] != receipt["assessment"]
                    or r["weight"] != 1.0 / len(receipts) / len(rows)
                    for i, r in enumerate(rows, start)
                )
            ):
                raise ValueError("Invalid pair or supervision attribution")
            targets = [
                fingerprint([t for t, m in zip(r["tokens"], r["mask"], strict=True) if m]) for r in rows
            ]
            arms.setdefault(key, {})[arm] = (file, grade, targets, receipt["labels"])
    return arms


def _case(entry, pair, arms):
    panel_file = Path(entry["panel"])
    private_file = Path(entry["directory"]) / "private.json"
    _pin(panel_file, entry["panel_sha256"])
    _pin(private_file, entry["private_sha256"])
    panel = read_json(panel_file)
    screen_info = read_json(private_file)["screen"]
    tasks = {k: v["role"] for k, v in panel["contract"]["behaviors"].items()}
    public = _screen(Path(screen_info["directory"]), screen_info["manifest_sha256"])
    independent = _screen(Path(panel["screen"]), panel["screen_identity"]["manifest"])
    evidence = _evidence(public, independent, tasks)
    clean, grade, targets, labels = arms["clean"]
    correction, corrected, alt, alt_labels = arms["correction"]
    if (
        fingerprint(entry) != pair["case_sha256"]
        or targets != alt
        or labels != alt_labels
        or _summary(grade) != _summary(corrected)
        or grade["patch_sha256"] != corrected["patch_sha256"]
        or evidence["loss_diagnostics"]["n"] != grade["objective"]["lost"]
        or evidence["gain_diagnostics"]["n"] != grade["objective"]["gains"]
    ):
        raise ValueError("Different tasks or outcomes across matched arms")
    session = read_json(clean)
    followup = read_json(correction)
    opening = followup["turns"][:4]
    errors = sum(o.get("status") == "execution_error" for t in opening for o in t["observations"])

    folder = panel_file.parent
    controls = read_json(folder / "controls/controls.json")
    path = folder / "controls/selection.json"
    _pin(path, controls["selection_sha256"])
    baseline = read_json(path)
    if baseline["case_sha256"] != pair["case_sha256"] or controls["case_sha256"] != pair["case_sha256"]:
        raise ValueError("Unrelated control evidence")
    trials = {}
    names = {}
    for row in baseline["public"][2:]:
        fraction = row["reference_fraction"]
        key = "blend_" + str(fraction).replace(".", "_") + ".py"
        names[row["patch_sha256"]] = key
        trials[key] = _summary(row["outcome"], fraction)
    choice = folder / "public-comparison/choice.json"
    if choice.exists():
        _pin(choice, read_json(folder / "lesson-intent.json")["choice_sha256"])
        for row in read_json(choice)["candidates"]:
            if row["method"] != "blend" and "outcome" in row:
                trials[row["strategy"]] = _summary(row["outcome"])
    shown = []
    for test, replay in zip(session["tests"], followup["tests"], strict=True):
        if any(test[k] != replay[k] for k in ("strategy", "patch_sha256")):
            raise ValueError("Different strategies across arms")
        key = names[test["patch_sha256"]] if test["strategy"] == "blend.py" else test["strategy"]
        actual = _summary(_score_trial(test, public, panel), trials.get(key, {}).get("reference_fraction"))
        if trials.setdefault(key, actual) != actual:
            raise ValueError(f"Different public outcomes on teacher replay: {entry['id']} {key}")
        shown.append(key)
    selected = shown[pair["selected"]]
    fraction = trials[selected]["reference_fraction"]
    blend = controls["results"]["blend"]
    name = entry["id"].removeprefix("train-")
    content, phenomenon = PHENOMENA[name]
    return dict(
        **{k: entry[k] for k in ("id", "kind", "lineage", "family", "mechanism", "split")},
        **pair,
        content=content,
        phenomenon=phenomenon,
        tasks=tasks,
        **evidence,
        teacher=_summary(grade, fraction),
        blend=_summary(blend, blend["reference_fraction"]),
        winner="blend" if fraction is not None else Path(selected).stem,
        fraction=fraction,
        shown=shown,
        public_trials=trials,
        decisions=len(targets),
        labels=labels,
        targets=targets,
        opening_errors=errors,
    )


def _totals(cases):
    rows = list(cases.values())
    counts = Counter(token for r in rows for token in r["targets"])
    choices = [r for r in rows if len(r["shown"]) == 2]
    wins = [r["public_trials"][r["shown"][r["selected"]]] for r in choices]
    others = [r["public_trials"][r["shown"][1 - r["selected"]]] for r in choices]
    return dict(
        cases=len(rows),
        lineages=Counter(r["lineage"] for r in rows),
        content=Counter(r["content"] for r in rows),
        winners=Counter(r["winner"] for r in rows),
        decisions=counts.total(),
        distinct=len(counts),
        labels=sum(r["labels"] for r in rows),
        repeated_weight=mean(sum(counts[t] > 1 for t in r["targets"]) / r["decisions"] for r in rows),
        questions=sum(r["independent_questions"] for r in rows),
        masked_matches=sum(r["overlap_questions"] for r in rows),
        teacher_utility=mean(r["teacher"]["utility"] for r in rows),
        blend_utility=mean(r["blend"]["utility"] for r in rows),
        blend_pass=sum(r["blend"]["success"] for r in rows),
        with_opening_errors=sum(bool(r["opening_errors"]) for r in rows),
        two_test_pairs=len(choices),
        first_wins=sum(r["selected"] == 0 for r in choices),
        both_pass=sum(x["success"] and y["success"] for x, y in zip(wins, others, strict=True)),
        show_damage=sum(x["damaged"] + y["damaged"] > 0 for x, y in zip(wins, others, strict=True)),
        higher_total_correct=sum(
            x["total_correct"] > y["total_correct"] for x, y in zip(wins, others, strict=True)
        ),
        higher_total_retained=sum(
            x["total_retained"] > y["total_retained"] for x, y in zip(wins, others, strict=True)
        ),
    )


def audit(root=COLLECTION):
    """Audit the original locked dependencies. Additional unrelated files are ignored."""
    root = Path(root)
    _pin(root / "collection.json", PLAN)
    _pin(root / "matched/summary.json", EXPORT)
    _pin(root / "progress.json", PROGRESS)
    plan = read_json(root / "collection.json")
    # This is a read-only audit. The original code may have moved into the
    # retained snapshot. Graders used to rescore answers are also pinned in _screen.
    verify_sources(SNAPSHOT if SNAPSHOT.exists() or SNAPSHOT.is_symlink() else ROOT, plan["sources"])
    registry = read_json(root / "registry.json")
    summary = read_json(root / "matched/summary.json")
    entries = {e["id"]: e for e in registry["cases"] if e["split"] == "train"}
    if (
        fingerprint(registry) != summary["registry_sha256"]
        or len(entries) != plan["goal"]
        or entries.keys() != summary["pairs"].keys()
    ):
        raise ValueError("Unexpected completed history")
    arms = _arms(root, summary)
    cases = {k: _case(e, summary["pairs"][k], arms[k]) for k, e in entries.items()}
    original = {e["id"] for e in plan["base"]["cases"] if e["split"] == "train"}
    return dict(
        collection_sha256=PLAN,
        export_sha256=EXPORT,
        cases=cases,
        overall=_totals(cases),
        initial=_totals({k: v for k, v in cases.items() if k in original}),
        expansion=_totals({k: v for k, v in cases.items() if k not in original}),
    )


def _discovery(artifacts):
    """Describe discovery as originally scored. Repeated questions across pilots are not pooled."""
    from quiblet.causal_answers import correct

    def path_match(text, expected):
        try:
            return json.loads(text)["path"] == expected
        except (ValueError, KeyError, TypeError):
            return text.strip() == expected

    catalogs = {}
    for pattern in (
        "learning-candidates-20261218/pilot/evidence*.json",
        "path-discovery-20261218/*/results.json",
        "order-discovery-20261218/*/results.json",
        "qualification-review-20261218/*/results.json",
        "trace-discovery-20261219/guards/*.json",
        "trace-discovery-20261219/math/*.json",
        "expansion-20261219/*/*/results.json",
    ):
        for path in sorted(artifacts.glob(pattern)):
            raw = read_json(path)
            name = str(path.relative_to(artifacts))
            if name.startswith("expansion"):
                catalogs[name] = dict(sha256=digest(path), **raw)
                continue
            tasks = {}
            for q in raw:
                if "check" in q:
                    hits = {
                        k: correct(q["check"], q[k]) for k in q.keys() - {"task", "prompt", "check", "source"}
                    }
                elif "hit" in q:
                    hits = {path.stem: q["hit"]}
                elif name.startswith("path-"):
                    hits = {k: path_match(q[k], q["expected"]) for k in ("original", "updated")}
                else:
                    hits = {k.removesuffix("_hit"): v for k, v in q.items() if k.endswith("_hit")}
                if not hits or not all(type(v) is bool for v in hits.values()):
                    raise ValueError(f"Unknown exploratory score in {name}")
                tasks.setdefault(q["task"], Counter()).update(n=1, **hits)
            catalogs[name] = dict(sha256=digest(path), tasks=tasks)
    return catalogs


def _prior(root):
    """Account for admissions, rejected and unattempted cases separately."""
    artifacts = root.parent.parent
    plan, progress = read_json(root / "collection.json"), read_json(root / "progress.json")
    records = {r["slug"]: r for r in progress["results"]}
    expansion = {}
    for slug, pin in plan["registrations"].items():
        folder = root / slug
        _pin(folder / "registration.json", pin)
        if slug not in records:
            expansion[slug] = {"status": "unused"}
            continue
        row = read_json(folder / "result.json")
        if row != records[slug]:
            raise ValueError(f"Changed outcome for {slug}")
        result = expansion[slug] = dict(status=row["status"], seconds=row["seconds"])
        if row["status"] != "matched":
            result["endpoint"] = read_json(folder / "public-qualification.json")["details"]
            if row["status"] == "no-public-pair":
                # These are failed or inconclusive public trials, never successful demonstration labels.
                trials = read_json(folder / "public-comparison/choice.json")["candidates"]
                trials += read_json(folder / "controls/selection.json")["public"][2:]
                result["trials"] = {
                    r.get("strategy", str(r["reference_fraction"])): dict(
                        **_summary(r["outcome"]),
                        checks={k: v for k, v in r["outcome"]["checks"].items() if v != "pass"},
                    )
                    for r in trials
                    if "outcome" in r
                }
    first = {}
    for name in (
        "json-specialization-20261218",
        "path-qualification-20261218",
        "records-qualification-20261218",
        "records-practice-20261219",
        "qwen3-arithmetic-20261218",
        "carry-qualification-20261218",
        "order-qualification-20261218",
        "trace-qualification-20261219",
        "grammar-development-20261219",
    ):
        folder = artifacts / name
        raw = read_json(folder / "result.json")
        report = first[name] = {
            k: v
            for k, v in raw.items()
            if k
            in ("qualification", "public", "independent", "eligible_for_training", "scope", "wall_seconds")
        }
        report["sha256"] = digest(folder / "result.json")
        if name.startswith("json-"):
            report["behaviors"] = read_json(folder / "cases/update/qualification-result.json")["result"][
                "behaviors"
            ]
        elif name.startswith(("path-", "records-qualification")):
            report["behaviors"] = read_json(folder / "public-qualification.json")["details"]
        elif name.startswith("qwen3-"):
            report["arithmetic"] = {k: s["correct"] for k, s in raw["arithmetic"]["results"].items()}
    broad = {}
    paths = sorted(artifacts.glob("*-screen-20261218/*/screen/report.json"))
    for path in [*paths, artifacts / "qwen3-arithmetic-20261218/result.json"]:
        broad[path.relative_to(artifacts).parts[0]] = {
            k: {
                name: value
                for name, value in task.items()
                if name in ("questions", "families", "metric", "before_mean", "after_mean", "gains", "losses")
            }
            for k, task in read_json(path)["tasks"].items()
        }
    return dict(expansion=expansion, earlier=first, general_screens=broad, pilots=_discovery(artifacts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    folder = parser.parse_args().output
    result = audit()
    prior = _prior(COLLECTION)
    folder.mkdir(exist_ok=True, parents=True)
    for name, report in (("audit", result), ("prior", prior)):
        path = folder / (name + ".json")
        if path.exists():
            if read_json(path) != report:
                raise ValueError(f"Different report already exists at {path}")
            continue
        with path.open("x") as stream:
            json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
    print(json.dumps(result["overall"], indent=2))
