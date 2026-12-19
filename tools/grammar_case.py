"""Development only. Test verb agreement and literal quotation on an unrelated Gemma update."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import tempfile
import time

from quiblet.cases import digest, publish_json
from quiblet.supervision import fingerprint
from quiblet.team_investigator import ROOT, _sources as runtime_sources
from tools import (catalog_study, development_study, fetch_specialization, grade_grammar, grammar_models,
                   grammar_questions as questions, path_questions, record_case)

LABELS = dict(id="dev-agreement", kind="natural", family="gemma3", lineage="gemma3-270m",
              mechanism="english-grammar-correction", split="development")
GUARD = dict(role="guard", min_change=0, min_recovery=0, min_gain_retention=0,
             max_loss=.15, min_updated_accuracy=.70)
CONTRACT = {"alpha": .05, "behaviors": {
    "correct": dict(role="gain", min_change=.10, min_updated_accuracy=.70,
                    min_gain_retention=.70, max_loss=.25, min_recovery=0),
    "quote": dict(role="regression", min_change=.10, min_updated_accuracy=0,
                  min_gain_retention=0, max_loss=.15, min_recovery=.30),
    "clean": GUARD, "receipt": GUARD,
}}


def _sources():
    files = [Path(__file__), grammar_models.PINS, *ROOT.glob("requirements*.lock")]
    files.extend(Path(m.__file__) for m in (catalog_study, development_study, fetch_specialization,
                 grade_grammar, grammar_models, questions, path_questions, record_case))
    return {**runtime_sources(), **{str(p.relative_to(ROOT)): digest(p) for p in files}}


def _inputs(root):
    return {str(p.relative_to(root)): digest(p) for name in ("models", "catalog-public", "catalog-independent")
            for p in (root / name).rglob("*") if p.is_file()}


def register(output):
    start = time.monotonic()
    if output.exists():
        raise FileExistsError(output)
    sources = _sources()
    data = questions.panels()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "registered"
        tokens = grammar_models.stage(stage, data["public"] + data["independent"])
        prompts = {}
        for name, rows in data.items():
            prompts[name] = fingerprint({r["id"]: tokens[r["id"]] for r in rows})
            catalog = stage / f"catalog-{name}"
            pack = catalog / "pack"
            pack.mkdir(parents=True)
            shutil.copyfile(grade_grammar.__file__, pack / "grading.py")
            (pack / "inputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            role = {"discovery": True} if name == "public" else {"learning_split": "development"}
            publish_json(catalog / "profile.json", {
                **role, "models": {r: str(output / "models" / r) for r in ("original", "updated")},
                "primary": ["correct", "quote"], "template_date": grammar_models.DATE,
                "packs": {questions.PACK: {"path": "pack", "max_tokens": 48, "require_stop": True}}})
        if _sources() != sources:
            raise ValueError("Study sources changed during registration")
        publish_json(stage / "registration.json", {
            "version": 1, "seed": questions.SEED, "labels": LABELS, "sizes": questions.SIZES,
            "reserve": questions.RESERVE, "contract": CONTRACT, "max_stable_damage": record_case.STABLE_LIMIT,
            "reference_fractions": record_case.FRACTIONS, "prompts": prompts, "sources": sources,
            "inputs": _inputs(stage), "preparation_seconds": time.monotonic() - start})
        stage.rename(output)
    return digest(output / "registration.json")


def qualify(session, prompt_hash):
    rows = list(record_case._records(session, prompt_hash, grade_grammar.grade))
    result = record_case.summarize(rows, questions.SIZES, CONTRACT, lambda r: r["source"]["group"])
    counts = Counter()
    for row, original, updated in rows:
        if row["task"] == "quote" and original["grade"]["correct"] and not updated["grade"]["correct"]:
            words = row["expected"].split()
            words[2] = row["source"]["group"]
            if updated["finish"] == "stop" and updated["answer"].strip() == " ".join(words):
                counts["loss_only_agreement_changed"] += 1
        if row["task"] == "correct" and row["expected"] in original["answer"]:
            counts["original_contains_corrected_sentence"] += 1
    return {**result, "diagnostic_counts": counts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fetch", "register", "run"))
    parser.add_argument("directory", nargs="?", type=Path)
    parser.add_argument("--registration-sha256")
    args = parser.parse_args()
    if args.action == "fetch":
        grammar_models.retrieve()
    elif not args.directory:
        parser.error("Expected an output directory")
    elif args.action == "register":
        print(register(args.directory.resolve()))
    elif not args.registration_sha256:
        parser.error("run needs --registration-sha256 from register")
    else:
        print(json.dumps(development_study.execute(args.directory.resolve(), args.registration_sha256,
                                                   sources=_sources, inputs=_inputs, qualify=qualify), indent=2))
