"""Run a precommitted, offline cohort through real screening, repair and matched replay."""

import argparse
import fcntl
import json
import shutil
import tempfile
import time
import traceback
from collections import Counter
from itertools import chain
from pathlib import Path

from quiblet.cases import digest, publish_json, read_json, write_json
from quiblet.learning import cases, comparison
from quiblet.supervision import fingerprint
from quiblet.team_investigator import ROOT, _sources as runtime_sources
from tools import (
    catalog_study,
    collection_history as history,
    diverse_selection as selection,
    diversity_catalog as catalog,
    diversity_portfolio as portfolio,
    diversity_regrade,
    expansion_cases,
    expansion_history,
    expansion_lessons as lessons,
)

PRIOR = history.COLLECTION
BANK = PRIOR / "banking"


def sources():
    files = [
        *ROOT.glob("requirements*.lock"),
        *ROOT.glob("configs/*.json"),
        *ROOT.glob("tools/*.py"),
        *ROOT.glob("tools/repair_programs/*.py"),
        *ROOT.glob("tools/diversity_programs/*.py"),
        ROOT / "tools/paired_sft/examples.py",
    ]
    return {**runtime_sources(), **{str(p.relative_to(ROOT)): digest(p) for p in files}}


def check_plan(recipes, original):
    seen = {e["id"] for e in original["cases"]}
    if not recipes:
        raise ValueError("Empty queue")
    for r in recipes:
        if set(r) != {"slug", "source", "tasks", "alternatives", "seed", "first", "content", "phenomenon"}:
            raise ValueError("Unexpected recipe fields")
        methods = r["alternatives"]
        target = catalog.labels(r)
        if (
            target["id"] in seen
            or not isinstance(methods, list)
            or not methods
            or len(methods) != len(set(methods))
            or not set(methods) <= selection.EXTRA | selection.METHODS
            or ("contrast" in methods and target["family"] != "smollm2")
            or ("residual" in methods and target["family"] not in {"qwen3", "lfm2", "granite"})
            or type(r["first"]) is not bool
            or type(r["seed"]) is not int
            or not 1 <= r["seed"] < 2**32
            or r["content"] not in portfolio.CONTENT
            or not r["phenomenon"].strip()
            or r["slug"] != Path(r["slug"]).name
            or not isinstance(r["tasks"], list)
            or len(r["tasks"]) != 3
            or not all(isinstance(s, str) and s for s in r["tasks"])
        ):
            raise ValueError("Incompatible or duplicated case recipe")
        expansion_cases.contract(*r["tasks"])
        for method in methods:
            selection.program(method)
        seen.add(target["id"])


def _identities(registry, pilots):
    seen = set()
    for entry in registry["cases"]:
        if entry["split"] == "final":
            continue
        private = cases._private(entry)
        tokenizer = read_json(Path(private["bundle"]) / "case.json")["files"]["updated/tokenizer.json"]
        for directory in (private["screen"]["directory"], read_json(entry["panel"])["screen"]):
            for keys in cases._screen_partitions(Path(directory), tokenizer).values():
                seen.update(keys)
    for path in PRIOR.glob("*/catalog-*/pack/inputs.jsonl"):
        if path.parents[2] != BANK:
            seen.update(
                cases._prompt_key(json.loads(line)["prompt"]) for line in path.read_text().splitlines()
            )
    for path in chain(pilots, PRIOR.parent.rglob("pilot.json")):
        data = read_json(path)
        seen.update(cases._prompt_key(q["prompt"]) for q in data["questions"].values())
    return seen


def _controls_copy(source, destination):
    """Retain all measurements, checksums and recipes. Blend tensors are reproducible scratch."""
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns("patch.safetensors"))
    report = read_json(destination / "controls.json")
    if report["selection_sha256"] != digest(destination / "selection.json"):
        raise ValueError("Changed public control choice")


def _bank_registration(case, recipe):
    # The earlier pilot qualified on both panels, with zero qualifying public repairs.
    # Preserve it intact. Only the new method gets a first attempt at teaching.
    old_plan = read_json(PRIOR / "collection.json")
    reg = expansion_cases.verify(BANK, old_plan["registrations"]["banking"])
    if (
        recipe["tasks"] != reg["recipe"]["tasks"]
        or recipe["source"] != "existing"
        or read_json(BANK / "result.json")["status"] != "no-public-pair"
        or any(
            read_json(BANK / f"{k}-qualification.json")["status"] != "pass" for k in expansion_cases.RANGES
        )
        or (BANK / "teaching").exists()
    ):
        raise ValueError("Unexpected prior banking case")
    case.mkdir()
    for name in expansion_cases.RANGES:
        shutil.copytree(BANK / f"catalog-{name}", case / f"catalog-{name}")
    shutil.copyfile(BANK / "registry.json", case / "registry.json")
    _controls_copy(BANK / "controls", case / "controls")
    (entry,) = read_json(case / "registry.json")["cases"]
    selection._public_inputs(entry, case / "controls")
    prior = {
        str(p.relative_to(case)): digest(p)
        for p in [case / "registry.json", *list((case / "controls").rglob("*.json"))]
    }
    publish_json(case / "registration.json", dict(reg, recipe=recipe, previous=prior))
    return digest(case / "registration.json")


def register(root, recipes):
    snapshot = sources()
    audit = history.audit()
    registry = read_json(PRIOR / "registry.json")
    check_plan(recipes, registry)
    review = diversity_regrade.review(root.parent)
    seen = _identities(registry, root.parent.rglob("pilot.json"))
    root.mkdir(parents=True)
    records = {}
    equations = set()
    for recipe in recipes:
        slug = recipe["slug"]
        case = root / slug
        register_case = _bank_registration if slug == "banking" else catalog.register
        records[slug] = register_case(case, recipe)
        expansion_cases.verify(case, records[slug])
        for path in case.glob("catalog-*/pack/inputs.jsonl"):
            for line in path.read_text().splitlines():
                row = json.loads(line)
                key = cases._prompt_key(row["prompt"])
                if key in seen:
                    raise ValueError(f"{slug}/{row['task']} overlaps prior or discovery prompts")
                seen.add(key)
                expected = row["expected"]
                if slug != "banking" and isinstance(expected, dict) and "equation" in expected:
                    a, op, b = expected["equation"]
                    if op in ("+", "*") and a > b:
                        a, b = b, a
                    if (a, op, b) in equations:
                        raise ValueError(f"{slug} shares a numerical problem with another trial")
                    equations.add((a, op, b))
        print("Registered", slug, records[slug], flush=True)
    publish_json(root / "history.json", audit)
    publish_json(root / "discovery.json", review)
    if snapshot != sources():
        raise ValueError("Source changed during registration")
    path = root / "collection.json"
    publish_json(
        path,
        dict(
            version=1,
            sources=snapshot,
            base=registry,
            recipes=recipes,
            registrations=records,
            history_sha256=digest(root / "history.json"),
            discovery_sha256=digest(root / "discovery.json"),
        ),
    )
    return digest(path)


def _verified_record(root, pin):
    """Verify data identities shared by live collection and read-only reproduction."""
    path = root / "collection.json"
    if digest(path) != pin:
        raise ValueError("Changed collection plan")
    frozen = read_json(path)
    if (
        frozen["base"] != read_json(PRIOR / "registry.json")
        or digest(root / "history.json") != frozen["history_sha256"]
        or digest(root / "discovery.json") != frozen["discovery_sha256"]
    ):
        raise ValueError("Changed collection dependencies")
    return frozen


def _verify(root, pin):
    frozen = _verified_record(root, pin)
    if sources() != frozen["sources"]:
        raise ValueError("Changed collection dependencies")
    return frozen


def verify_archive(root, pin, snapshot):
    """Authenticate the original sources as data. Never execute archived Python."""
    frozen = _verified_record(root, pin)
    history.verify_sources(snapshot, frozen["sources"])
    return frozen


def _space(root, case):
    # Budget staging, controls, two paired sessions and transient worker copies
    # without relying on clone savings. Recheck before each candidate.
    profile = read_json(case / "catalog-public/profile.json")
    largest = max(
        sum(p.stat().st_size for p in Path(d).glob("*.safetensors")) for d in profile["models"].values()
    )
    floor = 12 * 1024**3 + 24 * largest
    if shutil.disk_usage(root).free < floor:
        raise OSError(f"Insufficient free disk for {case.name}, need {floor} bytes")


def _verify_trials(case):
    teach = case / "teaching"
    decision = case / "public-comparison/choice.json"
    choice = read_json(decision)
    _, jobs, _ = lessons.lesson_export._history(teach / "study")
    intent = read_json(case / "lesson-intent.json")
    recipe = read_json(case / "registration.json")["recipe"]
    if (
        digest(decision) != intent["choice_sha256"]
        or jobs["opening"]["seed"] != intent["seed"]
        or intent["seed"] != recipe["seed"]
        or len(choice["tests"]) != 2
        or choice["selection_sha256"] != digest(case / "controls/selection.json")
        or choice["selected"] != (0 if recipe["first"] else 1)
    ):
        raise ValueError("Changed public choice, seed or controls")

    def trials(rows):
        return [(t["strategy"], t["patch_sha256"]) for t in rows]

    for arm in ("demo", "recovery"):
        if fingerprint(jobs[arm]["teacher"]["actions"]) != choice["actions_sha256"]:
            raise ValueError("Unexpected registered teacher")
        path = teach / "study/jobs" / arm / "attempt/session/session.json"
        record = read_json(path)
        if (
            trials(record["tests"]) != trials(choice["tests"])
            or record["selection"]["test"] != choice["selected"]
            or record["selection"]["patch_sha256"] != choice["patch_sha256"]
        ):
            raise ValueError("Teacher did not reproduce the public experiments")


def _trial(case, recipe, registration, registry):
    if case.name == "banking":
        (entry,) = read_json(case / "registry.json")["cases"]
    else:
        entry, status = catalog.qualify(case, registration)
        if entry is None:
            return status
    prospective = dict(version=1, cases=[*registry["cases"], entry])
    expansion_history._disjoint(lessons._training(prospective))
    controls = case / "controls"
    if case.name != "banking":
        print("Calibrating", case.name, flush=True)
        with tempfile.TemporaryDirectory(dir=case) as tmp:
            stage = Path(tmp) / "controls"
            comparison.compare_controls(entry, stage, catalog_study.FRACTIONS)
            _controls_copy(stage, controls)
    print("Public repairs", case.name, flush=True)
    actions = selection.select(entry, controls, case / "public-comparison", recipe)
    if actions is None:
        return "no-public-pair"
    path = case / "public-comparison/choice.json"
    if read_json(path)["actions_sha256"] != fingerprint(actions):
        raise ValueError("Changed teacher")
    publish_json(case / "lesson-intent.json", dict(choice_sha256=digest(path), seed=recipe["seed"]))
    print("Matched teaching", case.name, flush=True)
    try:
        lessons.teach(entry, case / "teaching", actions, recipe["seed"])
    except ValueError:
        # Distinguish an independently measured failure from a broken worker/export.
        if (case / "teaching/study/study.json").exists():
            try:
                _, _, study = lessons.lesson_export._history(case / "teaching/study")
            except (ValueError, OSError):
                raise
            grades = [
                study["results"][arm].get("grade") or {}
                for arm in ("demo", "recovery")
                if arm in study["results"]
            ]
            if (
                len(grades) == 2
                and all(
                    g.get("replayed")
                    and g.get("submitted")
                    and g.get("assisted")
                    and g.get("actor") == "teacher"
                    and g.get("case_sha256") == fingerprint(entry)
                    and g.get("status") in {"graded", "inconclusive"}
                    for g in grades
                )
                and any(g.get("success") is False for g in grades)
            ):
                _verify_trials(case)
                return "independent-repair-rejected"
        raise
    _verify_trials(case)
    return "matched"


def _result(case, recipe, registration, registry):
    reg = expansion_cases.verify(case, registration)
    if reg["recipe"] != recipe or any(digest(case / p) != s for p, s in reg.get("previous", {}).items()):
        raise ValueError("Changed recipe or reused evidence")
    path, intent = case / "result.json", case / "started.json"
    if not intent.exists():
        if path.exists():
            raise ValueError("Result without a recorded start")
        _space(case.parent, case)
        publish_json(intent, dict(registration=registration, started_unix=time.time()))
        try:
            status = _trial(case, recipe, registration, registry)
        except Exception:
            traceback.print_exc()
            (case / "error.log").write_text(traceback.format_exc())
            status = "excluded-error"
    else:
        if read_json(intent)["registration"] != registration:
            raise ValueError("Changed started case")
        status = "interrupted"
    expansion_cases.verify(case, registration)
    if not path.exists():
        record = dict(
            slug=case.name,
            status=status,
            intent=digest(intent),
            seconds=time.time() - read_json(intent)["started_unix"],
        )
        if status == "matched":
            record.update(
                summary_sha256=digest(case / "teaching/matched/summary.json"),
                registry_sha256=digest(case / "registry.json"),
            )
        publish_json(path, record)
    result = read_json(path)
    if result["slug"] != case.name or result["intent"] != digest(intent):
        raise ValueError("Mismatched attempt")
    status = result["status"]
    allowed = {
        "interrupted",
        "excluded-error",
        "matched",
        "no-public-pair",
        "independent-repair-rejected",
    } | {f"{name}-{s}" for name in expansion_cases.RANGES for s in ("inconclusive", "fail")}
    if status not in allowed or (status != "matched" and (case / "teaching/matched/summary.json").exists()):
        raise ValueError("Contradictory status or completed pair excluded")
    if status == "independent-repair-rejected":
        _verify_trials(case)
    elif status.startswith(("public-", "independent-")):
        name, grade = status.split("-")
        if read_json(case / f"{name}-qualification.json")["status"] != grade:
            raise ValueError("Changed qualification")
    if (
        status == "no-public-pair"
        and read_json(case / "public-comparison/choice.json")["selected"] is not None
    ):
        raise ValueError("Public selection changed")
    if status == "excluded-error" and not (case / "error.log").exists():
        raise ValueError("Missing failure details")
    if status == "matched":
        if (
            digest(case / "teaching/matched/summary.json") != result["summary_sha256"]
            or digest(case / "registry.json") != result["registry_sha256"]
        ):
            raise ValueError("Changed matched case")
        _verify_trials(case)
    return result


def _progress(root, records, current, status):
    outcomes = Counter(r["status"] for r in records)
    count = 12 + outcomes["matched"]
    payload = dict(
        status=status,
        current=current,
        results=records,
        updated_unix=time.time(),
        attempts=len(records),
        planned=len(read_json(root / "collection.json")["recipes"]),
        matched=count,
        matched_at_least_18=count >= 18,
        outcomes=outcomes,
        attempt_seconds=sum(r["seconds"] for r in records),
    )
    if (root / "selected/summary.json").exists():
        payload["shortfalls"] = read_json(root / "selected/summary.json")["selection"]["shortfalls"]
    write_json(root / "progress.json", payload)
    print(time.ctime(), status, current or "-", payload["matched"], "matched", flush=True)


def _publish(staged, destination):
    if destination.exists():
        if {p.name: digest(p) for p in staged.iterdir()} != {
            p.name: digest(p) for p in destination.iterdir()
        }:
            raise ValueError("Export changed on replay")
    else:
        staged.rename(destination)


def _finish(root, pin, registry, studies):
    from tools.diversity_features import features

    if history.audit() != read_json(root / "history.json"):
        raise ValueError("Prior evidence changed")
    path = root / "registry.json"
    if not path.exists():
        publish_json(path, registry)
    if read_json(path) != registry:
        raise ValueError("Changed candidate pool")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        pool = Path(tmp) / "matched"
        selected = Path(tmp) / "selected"
        summary = expansion_history.combine(registry, studies, pool)
        data = features(root, summary, registry, read_json(root / "history.json"))
        manifest = portfolio.export(pool, selected, registry, data)
        _verify(root, pin)
        _publish(pool, root / "matched")
        _publish(selected, root / "selected")
        print("Remaining coverage gaps", manifest["selection"]["shortfalls"], flush=True)


def run(root, pin):
    root = root.resolve()
    records = []
    with (root / "LOCK").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = _verify(root, pin)
        registry = dict(version=1, cases=list(frozen["base"]["cases"]))
        studies = []
        try:
            for recipe in frozen["recipes"]:
                slug = recipe["slug"]
                case = root / slug
                if (root / "STOP").exists() and not (case / "result.json").exists():
                    _progress(root, records, None, "paused")
                    return
                _verify(root, pin)
                _progress(root, records, slug, "collecting")
                try:
                    result = _result(case, recipe, frozen["registrations"][slug], registry)
                except OSError as exc:
                    if not (case / "started.json").exists() and "Insufficient free disk" in str(exc):
                        _progress(root, records, slug, "paused-for-space")
                        return
                    raise
                _verify(root, pin)
                if result["status"] == "matched":
                    (entry,) = read_json(case / "registry.json")["cases"]
                    if any(entry[k] != v for k, v in catalog.labels(recipe).items()):
                        raise ValueError("Mismatched case")
                    registry["cases"].append(entry)
                    studies.append(case / "teaching/study")
                records.append(result)
                _progress(root, records, None, result["status"])
            _progress(root, records, None, "auditing")
            _finish(root, pin, registry, studies)
            errors = any(r["status"] in ("interrupted", "excluded-error") for r in records)
            _progress(root, records, None, "finished-with-exclusions" if errors else "complete")
        except BaseException:
            _progress(root, records, None, "stopped")
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "run"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("input", help="Recipe JSON file for register or exact collection SHA-256 for run")
    args = parser.parse_args()
    if args.action == "register":
        print(register(args.directory.resolve(), read_json(args.input)))
    else:
        run(args.directory, args.input)
