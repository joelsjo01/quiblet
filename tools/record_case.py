"""Qualify a specialist on fresh module records and an independent reading task."""
import argparse
from collections import Counter, defaultdict
import json
from functools import partial
from pathlib import Path
import shutil
import tempfile
import time

from quiblet import checkpoint_screen as io, investigator, screen_selection
from quiblet.cases import digest, publish_json, read_json
from quiblet.learning.assessment import endpoint_checks, score_outcomes
from quiblet.supervision import fingerprint
from quiblet.team_investigator import ROOT, _sources as runtime_sources
from tools import (blend_demo, catalog_study, grade_records, nq_guard, path_questions,
                   record_questions, repair_actions)

STUDIES = {"paths": path_questions, "json": record_questions}
STABLE_LIMIT = .05
FRACTIONS = (.25, .50, .75)
DATE = "26 Jul 2024"


def contract(questions):
    return {"alpha": .05, "behaviors": {
        questions.GAIN: dict(role="gain", min_change=.10, min_updated_accuracy=.70,
                             min_gain_retention=.70, max_loss=.25, min_recovery=0),
        "copy": dict(role="regression", min_change=.10, min_updated_accuracy=0,
                     min_gain_retention=0, max_loss=questions.COPY_LOSS, min_recovery=.30),
        "year": dict(role="guard", min_change=0, min_recovery=0, min_gain_retention=0,
                     max_loss=.15, min_updated_accuracy=questions.YEAR_FLOOR),
    }}


def _sources(questions):
    paths = [Path(__file__), questions.PINS, path_questions.PINS, path_questions.fetch.MANIFEST, blend_demo.CONFIG,
             *ROOT.glob("requirements*.lock")]
    paths.extend(Path(m.__file__) for m in (catalog_study, blend_demo, grade_records, path_questions,
                                            path_questions.fetch, path_questions.reading_guard, path_questions.table_guard))
    if questions is record_questions:
        paths.extend(Path(m.__file__) for m in (record_questions, repair_actions, nq_guard))
    return {**runtime_sources(), **{str(p.relative_to(ROOT)): digest(p) for p in paths}}


def _inputs(root, questions):
    # Check the external checkpoint trees against their pinned receipts at both ends.
    models = questions.models()
    inputs = {}
    for panel in catalog_study.PANELS:
        catalog = root / f"catalog-{panel}"
        if read_json(catalog / "profile.json")["models"] != models:
            raise ValueError("Unregistered model path")
        for p in catalog.rglob("*"):
            if p.is_file():
                inputs[str(p.relative_to(root))] = digest(p)
    return inputs


def _prompts(models, data, max_tokens):
    from transformers import AutoTokenizer

    a, b = [AutoTokenizer.from_pretrained(models[role], local_files_only=True)
            for role in ("original", "updated")]
    if a.get_vocab() != b.get_vocab() or a.chat_template != b.chat_template:
        raise ValueError("Mismatched tokenizers")
    seen, hashes = set(), {}
    for panel, rows in data.items():
        inputs = {}
        for row in rows:
            messages = [{"role": "user", "content": row["prompt"]}]
            ids = [t.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                         date_string=DATE, return_dict=False) for t in (a, b)]
            if not ids[0] or ids[0] != ids[1] or tuple(ids[0]) in seen:
                raise ValueError("Changed or repeated prompt")
            seen.add(tuple(ids[0]))
            inputs[row["id"]] = ids[0]
            target = json.dumps(row["expected"])
            if any(len(t.encode(target, add_special_tokens=False)) >= max_tokens for t in (a, b)):
                raise ValueError("Answer and EOS do not fit")
        hashes[panel] = fingerprint(inputs)
    return hashes


def register(output, questions):
    start = time.monotonic()
    if output.exists():
        raise FileExistsError(output)
    labels = dict(id="train-" + questions.PACK, kind="natural", lineage="smollm2-360m-instruct",
                  family="smollm2", mechanism="agent-subroutine-specialization", split="train")
    sources = _sources(questions)
    models = questions.models()
    data = questions.panels()
    prompts = _prompts(models, data, questions.MAX_TOKENS)
    investigator.verify_model(investigator.BONSAI_DIRECTORY, read_json(blend_demo.CONFIG)["models"]["qwen"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "registered"
        for name, rows in data.items():
            catalog = stage / f"catalog-{name}"
            pack = catalog / "pack"
            pack.mkdir(parents=True)
            shutil.copyfile(grade_records.__file__, pack / "grading.py")
            (pack / "inputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            role = {"discovery": True} if name == "public" else {"learning_split": "train"}
            publish_json(catalog / "profile.json", {
                **role, "models": models, "primary": [questions.GAIN, "copy"], "template_date": DATE,
                "packs": {questions.PACK: {"path": "pack", "max_tokens": questions.MAX_TOKENS,
                                          "require_stop": True}}})
        publish_json(stage / "registration.json", {
            "version": 1, "seed": questions.SEED, "labels": labels, "sizes": questions.SIZES,
            "reserve": questions.RESERVE, "contract": contract(questions), "max_stable_damage": STABLE_LIMIT,
            "reference_fractions": FRACTIONS, "prompts": prompts, "sources": sources, "inputs": _inputs(stage, questions),
            "demonstrations": {str(f): blend_demo.teaching_plan(labels["id"], f) for f in FRACTIONS},
            "preparation_seconds": time.monotonic() - start})
        stage.rename(output)


def _records(session, prompt_hash, grade_answer=grade_records.grade):
    manifest, rows = screen_selection._frozen_inputs(session)
    if fingerprint({r["id"]: r["tokens"] for r in rows}) != prompt_hash:
        raise ValueError("Measured token inputs changed")
    spec, = manifest["profile"]["packs"].values()
    pack = Path(spec["path"])
    questions_by_id = {q["id"]: q for line in (pack / "inputs.jsonl").read_text().splitlines()
                       if (q := json.loads(line))}
    for row in rows:
        if row["split"] != "development":
            continue
        question = questions_by_id[row["id"]]
        records = []
        for role in ("original", "updated"):
            record = read_json(io.answerfile(session, role, row))
            grade = grade_answer(question["expected"], record["answer"])
            if record["finish"] != "stop":
                grade["correct"] = False
            if record["grade"] != dict(id=row["id"], task=question["task"], **grade):
                raise ValueError("Endpoint grade changed")
            records.append(record)
        yield question, *records


def qualify(session, prompt_hash, questions):
    def group(row):
        source = row["source"]
        return source.get("package") or f"position-{source['position']}"

    return summarize(_records(session, prompt_hash), questions.SIZES, contract(questions), group)


def summarize(records, sizes, rules, group):
    """Rebuild the endpoint decision from individually checked, one-member families."""
    outcomes, diagnostics = [], defaultdict(Counter)
    for row, original, updated in records:
        task = row["task"]
        counts = diagnostics[task + "/" + group(row)]
        counts["n"] += 1
        for role, record in (("original", original), ("updated", updated)):
            grade = record["grade"]
            reason = ("truncated" if record["finish"] != "stop" else "correct" if grade["correct"]
                      else "invalid" if not grade["valid"] else "wrong_value")
            counts[f"{role}_{reason}"] += 1
        outcomes.append(dict(id=row["id"], family=row["family"], behavior=task,
                             reference=original["grade"]["correct"], updated=updated["grade"]["correct"],
                             proposed=updated["grade"]["correct"]))
    if (Counter(r["behavior"] for r in outcomes) != sizes
            or len({o["family"] for o in outcomes}) != len(outcomes)):
        raise ValueError("Unexpected measured family counts")
    score = score_outcomes(outcomes, rules, max_stable_damage=STABLE_LIMIT)
    checks = endpoint_checks(score["checks"])
    details = {}
    for task, behavior in score["behaviors"].items():
        details[task] = {k: behavior["families"][k] for k in ("n", "reference", "updated", "lost", "gains")}
        details[task]["criteria"] = {k: v for k, v in behavior["criteria"].items() if f"{task}/{k}" in checks}
    status = "fail" if "fail" in checks.values() else (
        "pass" if checks and set(checks.values()) == {"pass"} else "inconclusive")
    return {"status": status, "checks": checks, "details": details, "diagnostics": diagnostics}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=STUDIES)
    parser.add_argument("action", choices=("fetch", "register", "run"))
    parser.add_argument("directory", nargs="?", type=Path)
    parser.add_argument("--registration-sha256")
    args = parser.parse_args()
    questions = STUDIES[args.study]
    if args.action == "fetch":
        questions.retrieve()
    elif not args.directory:
        parser.error("Expected an output directory")
    elif args.action == "register":
        register(args.directory.resolve(), questions)
        print(digest(args.directory / "registration.json"))
    elif not args.registration_sha256:
        parser.error("run needs --registration-sha256 from register")
    else:
        result = catalog_study.execute(
            args.directory.resolve(), args.registration_sha256, sources=partial(_sources, questions),
            inputs=partial(_inputs, questions=questions), qualify=partial(qualify, questions=questions))
        print(json.dumps(result, indent=2))
