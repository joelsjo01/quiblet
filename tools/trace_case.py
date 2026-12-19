"""Qualify a traceback specialist and test whether a uniform blend repairs two losses."""
import argparse
from collections import Counter
from itertools import islice
import json
from pathlib import Path
import random
import shutil
import tempfile
import time

from quiblet import investigator
from quiblet.cases import digest, publish_json, read_json
from quiblet.team_investigator import ROOT
from tools import (blend_demo, catalog_study, fetch_specialization as fetch, grade_trace,
                   order_tables, path_questions as paths, record_case, trace_questions as questions)

LABELS = dict(id="train-trace", kind="natural", family="smollm2", lineage="smollm2-360m-instruct",
              mechanism="agent-subroutine-specialization", split="train")
MAX_TOKENS = 96
SIZES = dict(questions.SIZES, lookup=192)
RESERVE = dict(questions.RESERVE, lookup=32)
GUARD = dict(role="guard", min_change=0, min_recovery=0, min_gain_retention=0,
             max_loss=.15, min_updated_accuracy=.70)
# Very few updated answers on either regression may be correct. Require exact
# preservation of any such answers, including when a rate cannot be estimated.
REGRESSION = dict(role="regression", min_change=.10, min_updated_accuracy=0,
                  min_gain_retention=0, max_loss=0, min_recovery=.30)
CONTRACT = {"alpha": .05, "behaviors": {
    "locate": dict(role="gain", min_change=.10, min_updated_accuracy=.70,
                   min_gain_retention=.70, max_loss=.25, min_recovery=0),
    "quote": REGRESSION, "lookup": REGRESSION, "numeric": GUARD, "arithmetic": GUARD,
}}


def _sources():
    files = [Path(__file__), Path(questions.__file__), Path(grade_trace.__file__), Path(order_tables.__file__)]
    return {**record_case._sources(questions),
            **{str(p.relative_to(ROOT)): digest(p) for p in files}}


def _inputs(root):
    # The catalog helper validates the external model receipts on every invocation.
    return record_case._inputs(root, questions)


def panels():
    data = questions.panels()
    # The order study consumed 256 measured and 48 reserved pages per panel.
    tables = islice(order_tables.rows(), 2 * (256 + 48), None)
    for name, rows in data.items():
        for split, sizes in (("development", SIZES), ("heldout", RESERVE)):
            slots = paths._slots(name, split, pack=questions.PACK, seed=questions.SEED + 1)
            for row in islice(tables, sizes["lookup"]):
                key = next(slots)
                prompt, _ = row["prompt"].rsplit("? Return a JSON object", 1)
                row["source"]["group"] = str(row["source"]["position"])
                rows.append(dict(row, family=key, id="item-" + key,
                                 prompt=prompt + '? Return only JSON with the key "value" and an integer value.'))
        if Counter(r["task"] for r in rows) != Counter(SIZES) + Counter(RESERVE):
            raise ValueError("Unexpected trace panel sizes")
        random.Random(f"{questions.SEED}/{name}").shuffle(rows)
    return data


def register(output):
    start = time.monotonic()
    if output.exists():
        raise FileExistsError(output)
    sources = _sources()
    targets, data = questions.models(), panels()
    prompts = record_case._prompts(targets, data, MAX_TOKENS)
    investigator.verify_model(investigator.BONSAI_DIRECTORY, read_json(blend_demo.CONFIG)["models"]["qwen"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "registered"
        for name, rows in data.items():
            catalog = stage / f"catalog-{name}"
            pack = catalog / "pack"
            pack.mkdir(parents=True)
            shutil.copyfile(grade_trace.__file__, pack / "grading.py")
            (pack / "inputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            role = {"discovery": True} if name == "public" else {"learning_split": "train"}
            publish_json(catalog / "profile.json", {
                **role, "models": targets, "primary": ["locate", "quote", "lookup"],
                "template_date": record_case.DATE,
                "packs": {questions.PACK: {"path": "pack", "max_tokens": MAX_TOKENS, "require_stop": True}}})
        if _sources() != sources:
            raise ValueError("Study sources changed during registration")
        publish_json(stage / "registration.json", {
            "version": 1, "seed": questions.SEED, "labels": LABELS, "sizes": SIZES, "reserve": RESERVE,
            "contract": CONTRACT, "max_stable_damage": record_case.STABLE_LIMIT,
            "reference_fractions": record_case.FRACTIONS, "prompts": prompts, "sources": sources,
            "inputs": _inputs(stage), "preparation_seconds": time.monotonic() - start,
            "demonstrations": {str(f): blend_demo.teaching_plan(LABELS["id"], f) for f in record_case.FRACTIONS}})
        stage.rename(output)
    return digest(output / "registration.json")


def qualify(session, prompt_hash):
    rows = record_case._records(session, prompt_hash, grade_trace.grade)
    return record_case.summarize(rows, SIZES, CONTRACT, lambda r: r["source"]["group"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fetch", "register", "run"))
    parser.add_argument("directory", nargs="?", type=Path)
    parser.add_argument("--registration-sha256")
    args = parser.parse_args()
    if args.action == "fetch":
        paths.models(download=True, manifest=questions.PINS)
        for path, url, pin in [(paths.SQUAD, paths.reading_guard.SQUAD_URL, fetch.SQUAD),
                               (paths.WIKI, paths.table_guard.WIKISQL_URL,
                                {"bytes": 26164664, "sha256": paths.table_guard.WIKISQL_SHA256})]:
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                    staged = Path(tmp) / path.name
                    fetch._download(url, staged, pin)
                    path.hardlink_to(staged)
            fetch._verify(path, pin)
    elif not args.directory:
        parser.error("Expected an output directory")
    elif args.action == "register":
        print(register(args.directory.resolve()))
    elif not args.registration_sha256:
        parser.error("run needs --registration-sha256 from register")
    else:
        print(json.dumps(catalog_study.execute(args.directory.resolve(), args.registration_sha256,
                                               sources=_sources, inputs=_inputs, qualify=qualify), indent=2))
