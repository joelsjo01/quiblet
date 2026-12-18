"""Measure JSON path resolution and literal copying on fresh, package-disjoint wheels."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil
import tempfile
import time

from quiblet import checkpoint_screen as io, investigator, screen_selection
from quiblet.cases import digest, publish_json, read_json
from quiblet.learning.assessment import endpoint_checks, score_outcomes
from quiblet.supervision import fingerprint
from quiblet.team_investigator import ROOT, _sources as runtime_sources
from tools import blend_demo, catalog_study, grade_paths, path_questions as questions

LABELS = dict(id="train-paths", kind="natural", lineage="smollm2-360m-instruct", family="smollm2",
              mechanism="agent-subroutine-specialization", split="train")
CONTRACT = {"alpha": .05, "behaviors": {
    "resolve": dict(role="gain", min_change=.10, min_updated_accuracy=.70,
                    min_gain_retention=.70, max_loss=.25, min_recovery=0),
    "copy": dict(role="regression", min_change=.10, min_updated_accuracy=0,
                 min_gain_retention=0, max_loss=.15, min_recovery=.30),
    "year": dict(role="guard", min_change=0, min_recovery=0, min_gain_retention=0,
                 max_loss=.15, min_updated_accuracy=.60),
}}
STABLE_LIMIT = .05
FRACTIONS = (.25, .50, .75)
DATE = "26 Jul 2024"
MAX_TOKENS = 64


def _sources():
    paths = [Path(__file__), questions.PINS, questions.fetch.MANIFEST, blend_demo.CONFIG,
             *ROOT.glob("requirements*.lock")]
    paths.extend(Path(m.__file__) for m in (catalog_study, blend_demo, grade_paths, questions,
                                            questions.fetch, questions.reading_guard, questions.table_guard))
    return {**runtime_sources(), **{str(p.relative_to(ROOT)): digest(p) for p in paths}}


def _inputs(root):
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


def _prompts(models, data):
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
            if any(len(t.encode(target, add_special_tokens=False)) >= MAX_TOKENS for t in (a, b)):
                raise ValueError("Answer and EOS do not fit")
        hashes[panel] = fingerprint(inputs)
    return hashes


def register(output):
    start = time.monotonic()
    if output.exists():
        raise FileExistsError(output)
    sources = _sources()
    models = questions.models()
    data = questions.panels()
    prompts = _prompts(models, data)
    investigator.verify_model(investigator.BONSAI_DIRECTORY, read_json(blend_demo.CONFIG)["models"]["qwen"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "registered"
        for name, rows in data.items():
            catalog = stage / f"catalog-{name}"
            pack = catalog / "pack"
            pack.mkdir(parents=True)
            shutil.copyfile(grade_paths.__file__, pack / "grading.py")
            (pack / "inputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            role = {"discovery": True} if name == "public" else {"learning_split": "train"}
            publish_json(catalog / "profile.json", {
                **role, "models": models, "primary": ["resolve", "copy"], "template_date": DATE,
                "packs": {"paths": {"path": "pack", "max_tokens": MAX_TOKENS, "require_stop": True}}})
        publish_json(stage / "registration.json", {
            "version": 1, "seed": questions.SEED, "labels": LABELS, "sizes": questions.SIZES,
            "reserve": questions.RESERVE, "contract": CONTRACT, "max_stable_damage": STABLE_LIMIT,
            "reference_fractions": FRACTIONS, "prompts": prompts, "sources": sources, "inputs": _inputs(stage),
            "demonstrations": {str(f): blend_demo.teaching_plan(LABELS["id"], f) for f in FRACTIONS},
            "preparation_seconds": time.monotonic() - start})
        stage.rename(output)


def _records(session, prompt_hash):
    manifest, rows = screen_selection._frozen_inputs(session)
    if fingerprint({r["id"]: r["tokens"] for r in rows}) != prompt_hash:
        raise ValueError("Measured token inputs changed")
    pack = Path(manifest["profile"]["packs"]["paths"]["path"])
    questions_by_id = {q["id"]: q for line in (pack / "inputs.jsonl").read_text().splitlines()
                       if (q := json.loads(line))}
    for row in rows:
        if row["split"] != "development":
            continue
        question = questions_by_id[row["id"]]
        records = []
        for role in ("original", "updated"):
            record = read_json(io.answerfile(session, role, row))
            grade = grade_paths.grade(question["expected"], record["answer"])
            if record["finish"] != "stop":
                grade["correct"] = False
            if record["grade"] != dict(id=row["id"], task=question["task"], **grade):
                raise ValueError("Endpoint grade changed")
            records.append(record)
        yield question, *records


def qualify(session, prompt_hash):
    outcomes, diagnostics = [], defaultdict(Counter)
    for row, original, updated in _records(session, prompt_hash):
        task = row["task"]
        source = row["source"]
        group = source.get("package") or f"position-{source['position']}"
        counts = diagnostics[task + "/" + group]
        counts["n"] += 1
        for role, record in (("original", original), ("updated", updated)):
            grade = record["grade"]
            reason = ("truncated" if record["finish"] != "stop" else "correct" if grade["correct"]
                      else "invalid" if not grade["valid"] else "wrong_value")
            counts[f"{role}_{reason}"] += 1
        outcomes.append(dict(id=row["id"], family=row["family"], behavior=task,
                             reference=original["grade"]["correct"], updated=updated["grade"]["correct"],
                             proposed=updated["grade"]["correct"]))
    if (Counter(r["behavior"] for r in outcomes) != questions.SIZES
            or len({o["family"] for o in outcomes}) != len(outcomes)):
        raise ValueError("Unexpected measured family counts")
    score = score_outcomes(outcomes, CONTRACT, max_stable_damage=STABLE_LIMIT)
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
    parser.add_argument("action", choices=("fetch", "register", "run"))
    parser.add_argument("directory", nargs="?", type=Path)
    parser.add_argument("--registration-sha256")
    args = parser.parse_args()
    if args.action == "fetch":
        questions.retrieve()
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
