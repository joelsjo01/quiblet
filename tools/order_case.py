"""Measure order extraction, literal date preservation and cross-task interference."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import tempfile
import time

from quiblet import investigator
from quiblet.cases import digest, publish_json, read_json
from quiblet.supervision import fingerprint
from quiblet.team_investigator import ROOT, _sources as runtime_sources
from tools import (arithmetic_screen, blend_demo, catalog_study, fetch_specialization as fetch,
                   grade_orders, grade_records, nq_guard, order_models, order_questions as questions,
                   order_tables, path_questions as paths, reading_guard, record_case, record_questions, table_guard)


LABELS = dict(id="train-orders", kind="natural", family="qwen3", lineage="qwen3-06b",
              mechanism="order-extraction-lora", split="train")
MAX_TOKENS = 96
FRACTIONS = (.25, .50, .75)
GUARD = dict(role="guard", min_change=0, min_recovery=0, min_gain_retention=0,
             max_loss=.15, min_updated_accuracy=.60)
REGRESSION = dict(role="regression", min_change=.10, min_updated_accuracy=0,
                  min_gain_retention=0, max_loss=.15, min_recovery=.30)
CONTRACT = {"alpha": .05, "behaviors": {
    "normalize": dict(role="gain", min_change=.10, min_updated_accuracy=.70,
                      min_gain_retention=.70, max_loss=.25, min_recovery=0),
    "literal": dict(REGRESSION, max_loss=0),
    "year": REGRESSION,
    "iso": GUARD,
    "lookup": GUARD,
}}


def retrieve():
    order_models.retrieve()
    for path, url, pin in (
            (paths.SQUAD, reading_guard.SQUAD_URL, fetch.SQUAD),
            (paths.WIKI, table_guard.WIKISQL_URL, {"bytes": 26164664, "sha256": table_guard.WIKISQL_SHA256}),
            (record_questions.NQ, nq_guard.NQ_URL, nq_guard.NQ)):
        if not path.exists() and not path.is_symlink():
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                stage = Path(tmp) / path.name
                fetch._download(url, stage, pin)
                path.hardlink_to(stage)
        fetch._verify(path, pin)


def _sources():
    files = [Path(__file__), order_models.PINS, order_models.BASE_PINS, blend_demo.CONFIG,
             *ROOT.glob("requirements*.lock")]
    files.extend(Path(m.__file__) for m in (
        arithmetic_screen, blend_demo, catalog_study, fetch, grade_orders, grade_records, nq_guard,
        order_models, questions, order_tables, paths, reading_guard, record_case, record_questions, table_guard))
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
    investigator.verify_model(investigator.BONSAI_DIRECTORY, read_json(blend_demo.CONFIG)["models"]["qwen"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "registered"
        tokens = order_models.stage(stage, data["public"] + data["independent"])
        prompts = {}
        for name, rows in data.items():
            prompts[name] = fingerprint({r["id"]: tokens[r["id"]] for r in rows})
            catalog = stage / f"catalog-{name}"
            pack = catalog / "pack"
            pack.mkdir(parents=True)
            shutil.copyfile(grade_orders.__file__, pack / "grading.py")
            (pack / "inputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            role = {"discovery": True} if name == "public" else {"learning_split": "train"}
            publish_json(catalog / "profile.json", {
                **role, "models": {r: str(output / "models" / r) for r in ("original", "updated")},
                "primary": ["normalize", "literal", "year"], "template_date": order_models.DATE,
                "packs": {questions.PACK: {"path": "pack", "max_tokens": MAX_TOKENS, "require_stop": True}}})
        if _sources() != sources:
            raise ValueError("Study sources changed during registration")
        publish_json(stage / "registration.json", {
            "version": 1, "seed": questions.SEED, "labels": LABELS, "sizes": questions.SIZES,
            "reserve": questions.RESERVE, "contract": CONTRACT, "max_stable_damage": record_case.STABLE_LIMIT,
            "reference_fractions": FRACTIONS, "prompts": prompts, "sources": sources, "inputs": _inputs(stage),
            "demonstrations": {str(f): blend_demo.teaching_plan(LABELS["id"], f) for f in FRACTIONS},
            "preparation_seconds": time.monotonic() - start})
        stage.rename(output)


def _group(row):
    source = row["source"]
    if row["task"] == "year":
        return f"years-{source['years']}"
    if row["task"] == "lookup":
        return f"position-{source['position']}"
    return f"template-{source['template']}"


def qualify(session, prompt_hash):
    rows = list(record_case._records(session, prompt_hash, grade_orders.grade))
    result = record_case.summarize(rows, questions.SIZES, CONTRACT, _group)
    # Sensitivity diagnostics only. Never feed these secondary counts to the scorer.
    details = Counter()
    for row, original, updated in rows:
        if row["task"] == "lookup":
            for key, record in (("original", original), ("updated", updated)):
                if record["grade"]["correct"] and record["answer"].lstrip().startswith("```"):
                    details[f"{key}_correct_fenced"] += 1
        if original["grade"]["correct"] and not updated["grade"]["correct"]:
            if row["task"] == "year" and str(row["expected"]) in updated["answer"]:
                details["year_loss_contains_answer"] += 1
            if row["task"] == "literal" and updated["finish"] == "stop":
                converted = dict(row["expected"], date=row["source"]["date"])
                if grade_orders.grade(converted, updated["answer"])["correct"]:
                    details["literal_loss_only_date_normalized"] += 1
    return {**result, "diagnostic_counts": details}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fetch", "register", "run"))
    parser.add_argument("directory", nargs="?", type=Path)
    parser.add_argument("--registration-sha256")
    args = parser.parse_args()
    if args.action == "fetch":
        retrieve()
    elif not args.directory:
        parser.error("Expected an output directory")
    elif args.action == "register":
        register(args.directory.resolve())
        print(digest(args.directory / "registration.json"))
    elif not args.registration_sha256:
        parser.error("run needs --registration-sha256 from register")
    else:
        print(json.dumps(catalog_study.execute(args.directory.resolve(), args.registration_sha256,
                                               sources=_sources, inputs=_inputs, qualify=qualify), indent=2))
