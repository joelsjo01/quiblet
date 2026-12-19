"""One fixed exploratory comparison on the inconclusive SmolLM2 study. No training output."""
import argparse
from pathlib import Path
import shutil
import tempfile
import time

from quiblet import causal_case, causal_lab, research_case, screen_selection
from quiblet.cases import digest, publish_json, read_json
from quiblet.learning import assessment, cases
from quiblet.supervision import fingerprint
from tools import catalog_study, grade_records, record_case, record_questions as questions


# Bind the completed study. This comparison cannot restart or promote it.
PRIOR = "2f43f41e7bc6d49cb80891b96c4adf384afea086bba6aaff77c5409b3a2d5393"
ARMS = {"unchanged": 0., "rollback": 1., "quarter": .25, "midpoint": .5, "qwen_rule": .75}
ENDPOINTS = {"unchanged": "updated", "rollback": "reference"}


def _verify_prior(source):
    path = source / "registration.json"
    if digest(path) != PRIOR or read_json(source / "started.json")["registration_sha256"] != PRIOR:
        raise ValueError("Expected the frozen SmolLM2 record study")
    reg = read_json(path)
    sources = record_case._sources(questions)
    # The order study extracted a shared summary function. Verify all other original
    # sources exactly, pin the current reader separately and require identical regrading.
    if ({**sources, "tools/record_case.py": reg["sources"]["tools/record_case.py"]} != reg["sources"]
            or record_case._inputs(source, questions) != reg["inputs"]
            or reg["contract"] != record_case.contract(questions)
            or reg["reference_fractions"] != [f for f in ARMS.values() if 0 < f < 1]
            or reg["max_stable_damage"] != record_case.STABLE_LIMIT):
        raise ValueError("Original source, scoring rule or input changed")
    if (read_json(source / "result.json").get("public") != "inconclusive"
            or (source / "measure-independent").exists()):
        raise ValueError("Expected a study that stopped on its public panel")
    public, = (source / "measure-public").glob("*/screen")
    result = record_case.qualify(public, reg["prompts"]["public"], questions)
    exceptions = {k: v for k, v in result["checks"].items() if v != "pass"}
    if (exceptions != {"year/baseline_guard": "inconclusive"}
            or result != read_json(source / "public-qualification.json")):
        raise ValueError("Could not reproduce the original reading decision")
    directory = public.parent / "cases/update"
    case = {"directory": str(directory), "private_sha256": digest(directory / "private.json")}
    cases.public_screen_rows(case)
    private = read_json(directory / "private.json")
    if Path(private["screen"]["directory"]) != public:
        raise ValueError("Public case points to a different study")
    return {"version": 1, "purpose": "exploratory", "eligible_for_training": False,
            "source": str(source), "public": str(public), "case": case,
            "prior": {n: digest(source / n) for n in ("registration.json", "started.json",
                                                      "public-qualification.json", "result.json")},
            "sources": {**sources, "tools/records_practice.py": digest(__file__)},
            "arms": ARMS, "contrast": ["midpoint", "qwen_rule"],
            "prompts": reg["prompts"], "contract": reg["contract"],
            "max_stable_damage": reg["max_stable_damage"]}


def _verify_copy(output, prior):
    root = output / "catalog-independent"
    frozen = {k: v for k, v in prior["inputs"].items() if k.startswith("catalog-independent/")}
    if (not frozen or root.is_symlink() or any(p.is_symlink() for p in root.rglob("*"))
            or {str(p.relative_to(output)): digest(p) for p in root.rglob("*") if p.is_file()} != frozen):
        raise ValueError("Independent catalog differs from the original registration")


def register(source, output):
    if output.exists() or output.is_relative_to(source):
        raise ValueError("Use a fresh directory outside the prior study")
    plan = _verify_prior(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "registered"
        shutil.copytree(source / "catalog-independent", stage / "catalog-independent")
        _verify_copy(stage, read_json(source / "registration.json"))
        publish_json(stage / "registration.json", plan)
        stage.rename(output)
    return digest(output / "registration.json")


def _diagnose(pairs, answers, plan, endpoint):
    if len(answers) != len(pairs) or set(answers) != {q["id"] for q, _, _ in pairs}:
        raise ValueError("Question coverage changed")
    outcomes, evidence = [], {}
    generated = 0
    for question, original, updated in pairs:
        key = question["id"]
        # A cache hit changes the cost of reading an answer, never its identity.
        record = answers[key].copy()
        generated += record.pop("generated_questions")
        grade = grade_records.grade(question["expected"], record["answer"])
        if record["finish"] == "length":
            grade["correct"] = False
        if (record["finish"] not in ("stop", "length")
                or record["grade"] != dict(id=key, task=question["task"], **grade)):
            raise ValueError("Invalid candidate grade or completion")
        evidence[key] = dict(reference=original, updated=updated, proposed=record)
        outcomes.append(dict(id=key, family=question["family"], behavior=question["task"],
                             reference=original["grade"]["correct"], updated=updated["grade"]["correct"],
                             proposed=grade["correct"]))
    if endpoint:
        assessment._require_endpoint({"answers": evidence, "generated_questions": generated}, endpoint)
    score = assessment.score_outcomes(outcomes, plan["contract"], max_stable_damage=plan["max_stable_damage"])
    # These are descriptive panel statistics. Even a clean independent panel
    # cannot confer a training reward or change the prior public verdict.
    return {"checks": score["checks"], "behaviors": score["behaviors"], "objective": score["objective"],
            "generated_questions": generated,
            "answers_sha256": fingerprint({key: row["proposed"] for key, row in evidence.items()})}


def _measure(output, plan, name, session, patches):
    pairs = list(record_case._records(session, plan["prompts"][name]))
    ids = [row["id"] for row, _, _ in pairs]
    results = {}
    for arm, checksum in patches.items():
        started = time.monotonic()
        patch = output / (arm + ".safetensors")
        if digest(patch) != checksum:
            raise ValueError("Frozen weights changed")
        print(name, arm, len(ids), flush=True)
        answers = screen_selection.measure_selection(session, patch, ids, output / "answers" / name)
        report = _diagnose(pairs, answers, plan, ENDPOINTS.get(arm))
        if digest(patch) != checksum or report["generated_questions"] != len(ids):
            raise ValueError("Incomplete fresh measurement or changed weights")
        report["wall_seconds"] = time.monotonic() - started
        publish_json(output / f"{name}-{arm}.json", report)
        results[arm] = report["objective"]
    return results


def execute(output, expected):
    path = output / "registration.json"
    if digest(path) != expected:
        raise ValueError("Wrong practice registration")
    plan = read_json(path)
    source = Path(plan["source"])

    def verify():
        if digest(path) != expected or plan != _verify_prior(source):
            raise ValueError("Practice registration or inputs changed")
        _verify_copy(output, read_json(source / "registration.json"))

    start = time.monotonic()
    verify()
    publish_json(output / "started.json", {"registration_sha256": expected, "started_unix": time.time()})
    private = read_json(Path(plan["case"]["directory"]) / "private.json")
    pair = causal_lab.ResearchCase(private["bundle"])
    patches = {}
    for arm, fraction in ARMS.items():
        patch = output / (arm + ".safetensors")
        assessment._write_blend(pair, fraction, patch)
        patches[arm] = research_case.validate_patch(pair.directory, patch)["sha256"]
    publish_json(output / "patches.json", patches)
    public = _measure(output, plan, "public", Path(plan["public"]), patches)
    session = catalog_study.measure(output, "independent")
    panel = dict(screen=str(session), split="train", contract=plan["contract"])
    identity = cases._screen_panel(private, panel)
    check = record_case.qualify(session, plan["prompts"]["independent"], questions)
    publish_json(output / "independent-endpoints.json", check)
    independent = _measure(output, plan, "independent", session, patches)
    verify()
    if cases._screen_panel(private, panel) != identity or patches != read_json(output / "patches.json"):
        raise ValueError("Independent endpoints or patch receipts changed")
    publish_json(output / "result.json", {
        "purpose": "exploratory", "eligible_for_training": False, "original_status": "inconclusive",
        "independent_endpoints": check["status"], "identity": identity, "public": public,
        "independent": independent, "wall_seconds": time.monotonic() - start})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "run"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--registration-sha256")
    args = parser.parse_args()
    if args.action == "register" and args.source:
        print(register(args.source.resolve(), args.directory.resolve()))
    elif args.action == "run" and args.registration_sha256:
        execute(args.directory.resolve(), args.registration_sha256)
    else:
        parser.error("register requires --source and run requires --registration-sha256")
