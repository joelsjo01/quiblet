"""Confirm a discovered arithmetic tradeoff before attempting an offline repair."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import shutil
import subprocess
import tempfile
import time

from quiblet import checkpoint_screen as io, investigator, screen_selection
from quiblet.cases import digest, publish_json, read_json, write_json
from quiblet.learning import batches, cases, comparison, plan, study
from quiblet.learning.assessment import endpoint_checks, score_outcomes
from quiblet.supervision import fingerprint
from tools import arithmetic, arithmetic_screen as discovery, blend_demo, fetch_specialization as fetch, grade_boxes

ROOT = io.ROOT
SEED = 2026121801
DATE = "26 Jul 2024"
DISCOVERY_FAMILIES = "ea95d7ab91dbb232dea364b77d066a22b8f84fb4f2dc0e279ba880ae9d784e21"
LABELS = dict(id="train-carry", kind="natural", family="qwen3", lineage="qwen3-06b",
              mechanism="multiplication-grpo")
SIZES = dict(products=224, sums_a=224, sums_b=320, differences=384)
GUARD = dict(role="guard", min_change=0, min_recovery=0, min_gain_retention=0,
             max_loss=.15, min_updated_accuracy=.60)
CONTRACT = {"alpha": .05, "behaviors": {
    "products": dict(role="gain", min_change=.10, min_updated_accuracy=.70,
                     min_gain_retention=.70, max_loss=.25, min_recovery=0),
    "sums_a": dict(role="regression", min_change=.10, min_updated_accuracy=0,
                   min_gain_retention=0, max_loss=.15, min_recovery=.30),
    "sums_b": GUARD, "differences": GUARD,
}}
STABLE_LIMIT = .05
FRACTIONS = (.25, .50, .75)


def exclusions():
    blocked = arithmetic.exclusions(discovery.OPERANDS)
    families = {r["family"] for r in arithmetic.questions(blocked)}
    if fingerprint(sorted(families)) != DISCOVERY_FAMILIES:
        raise ValueError("The original discovery operands changed")
    return blocked | {tuple(map(int, key.split("-"))) for key in families}


def _development(family):
    # Mirror checkpoint_screen.freeze so sizes denote actually measured questions.
    lottery = hashlib.sha256(("quiblet-dev-v1/arithmetic/" + family).encode()).digest()
    return int.from_bytes(lottery[:4], "big") % 3 == 0


def panels(excluded):
    rng = random.Random(SEED)
    used = set(excluded)
    result = {"public": [], "independent": []}
    for rows in result.values():
        for task, size in SIZES.items():
            counts = Counter()
            while counts.total() < 2 * size:
                a, b = rng.sample(range(100, 1000), 2)
                pair = tuple(sorted((a, b)))
                if pair in used:
                    continue
                family = fingerprint(["operands", *pair])[:24]
                dev = _development(family)
                if counts[dev] >= size:
                    continue
                if task == "products":
                    op, expected = "*", a * b
                elif task == "differences":
                    a, b = pair if counts[dev] % 2 else pair[::-1]
                    op, expected = "-", a - b
                else:
                    if (a % 10 + b % 10 >= 10 or a % 100 + b % 100 >= 100
                            or (a + b >= 1000) != (task == "sums_a")):
                        continue
                    op, expected = "+", a + b
                counts[dev] += 1
                used.add(pair)
                messages = arithmetic.messages(dict(style="boxed", expression=f"{a} {op} {b}"))
                rows.append(dict(id="item-" + family, family=family, task=task,
                                 prompt=messages[1]["content"], expected=expected))
        rng.shuffle(rows)
    return result


def _models(stage, rows):
    """Adapt only the chat template to the catalog's one-user-message interface."""
    from transformers import AutoTokenizer

    system = arithmetic.messages(dict(style="boxed", expression=""))[0]
    prefix = ("{% set enable_thinking = false %}{% set messages = ["
              + json.dumps(system) + "] + messages %}")
    encoders, derived = [], []
    for role, pin in read_json(fetch.ARITHMETIC)["models"].items():
        source = discovery.MODELS / pin["source"].split("/")[-1]
        fetch.verify_receipt(source, pin)
        encoder = AutoTokenizer.from_pretrained(source, local_files_only=True)
        encoders.append(encoder)
        target = stage / "models" / role
        target.mkdir(parents=True)
        for name in pin["files"]:
            shutil.copyfile(source / name, target / name)
        config = target / "tokenizer_config.json"
        settings = read_json(config)
        settings.pop("chat_template", None)
        write_json(config, settings)
        (target / "chat_template.jinja").write_text(prefix + encoder.chat_template)
        files = {p.name: {"bytes": p.stat().st_size, "sha256": digest(p)} for p in target.iterdir()}
        for name, spec in pin["files"].items():
            if name not in ("tokenizer_config.json", "chat_template.jinja") and files[name] != spec:
                raise ValueError("Checkpoint changed during staging")
        publish_json(target / fetch.RECEIPT, {**pin, "files": files, "derived_from": digest(source / fetch.RECEIPT),
                                              "system": system, "enable_thinking": False})
        derived.append(AutoTokenizer.from_pretrained(target, local_files_only=True))
    if derived[0].chat_template != derived[1].chat_template or derived[0].get_vocab() != derived[1].get_vocab():
        raise ValueError("Different staged templates or vocabularies")
    seen, tokens = set(), {}
    for row in rows:
        user = {"role": "user", "content": row["prompt"]}
        ids = discovery._render(encoders, [system, user], DATE)
        if tuple(ids) in seen or any(t.apply_chat_template(
                [user], tokenize=True, add_generation_prompt=True, date_string=DATE, return_dict=False) != ids
                for t in derived):
            raise ValueError("Duplicate or changed non-thinking prompt")
        seen.add(tuple(ids))
        tokens[row["id"]] = ids
    return tokens


def _sources():
    paths = [Path(__file__), Path(blend_demo.__file__), Path(grade_boxes.__file__),
             blend_demo.CONFIG, ROOT / "requirements.lock"]
    return {**discovery._sources(), **{str(p.relative_to(ROOT)): digest(p) for p in paths}}


def _inputs(root):
    return {str(p.relative_to(root)): digest(p) for name in ("models", "catalog-public", "catalog-independent")
            for p in (root / name).rglob("*") if p.is_file()}


def register(output):
    start = time.monotonic()
    if output.exists():
        raise FileExistsError(output)
    sources = _sources()
    fetch.verify_receipt(discovery.OPERANDS, read_json(fetch.ARITHMETIC)["operands"])
    data = panels(exclusions())
    investigator.verify_model(investigator.BONSAI_DIRECTORY, read_json(blend_demo.CONFIG)["models"]["qwen"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "registered"
        tokens = _models(stage, data["public"] + data["independent"])
        prompt_hashes = {}
        for name, rows in data.items():
            prompt_hashes[name] = fingerprint({r["id"]: tokens[r["id"]] for r in rows})
            catalog = stage / f"catalog-{name}"
            pack = catalog / "pack"
            pack.mkdir(parents=True)
            shutil.copyfile(grade_boxes.__file__, pack / "grading.py")
            (pack / "inputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            purpose = {"discovery": True} if name == "public" else {"learning_split": "train"}
            publish_json(catalog / "profile.json", {
                **purpose, "models": {r: str(output / "models" / r) for r in ("original", "updated")},
                "primary": ["products", "sums_a"], "template_date": DATE,
                "packs": {"arithmetic": {"path": "pack", "max_tokens": discovery.MAX_TOKENS, "require_stop": True}}})
        publish_json(stage / "registration.json", {
            "version": 1, "seed": SEED, "labels": {**LABELS, "split": "train"}, "sizes": SIZES,
            "contract": CONTRACT, "max_stable_damage": STABLE_LIMIT, "reference_fractions": FRACTIONS,
            "demonstrations": {str(f): blend_demo.teaching_plan(LABELS["id"], f) for f in FRACTIONS},
            "sources": sources, "inputs": _inputs(stage), "prompts": prompt_hashes,
            "preparation_seconds": time.monotonic() - start})
        stage.rename(output)


def measure(output, name):
    store = output / f"measure-{name}"
    store.mkdir()
    subprocess.run([str(ROOT / ".venv-mlx/bin/python"), "-u", "-m", "quiblet", "screen",
                    str(output / f"catalog-{name}"), str(store)], cwd=ROOT, check=True)
    session, = store.glob("*/screen")
    return session


def registry(output, public, independent):
    fields = cases.prepare_panel(public.parent / "cases/update", output / "panel.json", split="train",
                                 max_stable_damage=STABLE_LIMIT, screen=independent, contract=CONTRACT)
    record = {"version": 1, "cases": [{**LABELS, **fields}]}
    entry = cases.get_case(record, LABELS["id"])
    publish_json(output / "registry.json", record)
    return entry


def qualify(pairs):
    """Require the directional differences to survive treating format changes as ties."""
    from quiblet.causal_evaluation import _delta

    outcomes, numeric = [], defaultdict(list)
    diagnostics = {name: Counter() for name in SIZES}
    for row, original, updated in pairs:
        task = row["task"]
        numbers = []
        for role, record in (("original", original), ("updated", updated)):
            grade = record["grade"]
            completed = record["finish"] == "stop"
            counts = diagnostics[task]
            counts[role + "_single_box"] += grade["single_box"]
            counts[role + "_truncated"] += not completed
            counts[role + "_invalid"] += completed and not grade["valid"]
            numbers.append(grade["correct"] if completed and grade["valid"] else None)
        numeric[task].append(numbers if None not in numbers else [False, False])
        outcomes.append(dict(id=row["id"], family=row["family"], behavior=task,
                             reference=original["grade"]["correct"], updated=updated["grade"]["correct"],
                             proposed=updated["grade"]["correct"]))
    if ({k: len(v) for k, v in numeric.items()} != SIZES
            or len({o["family"] for o in outcomes}) != len(outcomes)):
        raise ValueError("Unexpected measured family counts")
    score = score_outcomes(outcomes, CONTRACT, max_stable_damage=STABLE_LIMIT)
    checks = endpoint_checks(score["checks"])
    details = {}
    for task, rule in CONTRACT["behaviors"].items():
        behavior = score["behaviors"][task]
        criteria = {k: v for k, v in behavior["criteria"].items() if f"{task}/{k}" in checks}
        if rule["role"] != "guard":
            a, b = zip(*numeric[task], strict=True)
            before, after = (a, b) if rule["role"] == "gain" else (b, a)
            change = _delta(before, after, CONTRACT["alpha"], rule["min_change"])
            checks[f"{task}/numeric"] = change["status"]
            criteria["numeric"] = change
        details[task] = {k: behavior["families"][k] for k in ("n", "reference", "updated", "lost", "gains")}
        details[task].update(diagnostics[task], criteria=criteria)
    status = "fail" if "fail" in checks.values() else (
        "pass" if checks and set(checks.values()) == {"pass"} else "inconclusive")
    return {"status": status, "checks": checks, "details": details}


def _pairs(session, prompt_hash):
    manifest, rows = screen_selection._frozen_inputs(session)
    if fingerprint({r["id"]: r["tokens"] for r in rows}) != prompt_hash:
        raise ValueError("Measured token inputs differ from the registered non-thinking prompts")
    pack = Path(manifest["profile"]["packs"]["arithmetic"]["path"])
    expected = {r["id"]: r["expected"] for line in (pack / "inputs.jsonl").read_text().splitlines()
                if (r := json.loads(line))}
    for row in rows:
        if row["split"] != "development":
            continue
        records = []
        for role in ("original", "updated"):
            record = read_json(io.answerfile(session, role, row))
            grade = grade_boxes.grade(expected[row["id"]], record["answer"])
            if record["finish"] != "stop":
                grade.update(correct=False, single_box=False)
            if record["grade"] != dict(id=row["id"], task=row["task"], **grade):
                raise ValueError("Saved endpoint grade disagrees with arithmetic rule")
            records.append(record)
        yield row, *records


def _run(output, registration):
    result, sessions = {}, {}
    for name in ("public", "independent"):
        sessions[name] = measure(output, name)
        outcome = qualify(_pairs(sessions[name], registration["prompts"][name]))
        publish_json(output / f"{name}-qualification.json", outcome)
        result[name] = outcome["status"]
        print(name, "qualification", result[name], flush=True)
        if result[name] != "pass":
            return result

    entry = registry(output, **sessions)
    print("Both panels qualified. Comparing unchanged, rollback and blends.", flush=True)
    report = comparison.compare_controls(entry, output / "controls", FRACTIONS)
    path = output / "controls/selection.json"
    if digest(path) != report["selection_sha256"]:
        raise ValueError("Public selection changed")
    selection = read_json(path)
    chosen = selection["public"][selection["choices"]["blend"]]
    fraction = chosen["reference_fraction"]
    result["controls"] = {k: {field: row[field] for field in ("reference_fraction", "status", "success", "objective")}
                          for k, row in report["results"].items()}
    print("Replaying the public-selected blend with a scripted teacher", flush=True)
    publish_json(output / "teach.json", registration["demonstrations"][str(fraction)])
    demo = study.run(plan.resolve(output / "teach.json"), output / "demonstration")["blend"]
    if demo["grade"]["replayed"]:
        control = report["results"]["blend"]
        if any(demo["grade"][k] != control[k] for k in ("status", "success", "objective", "checks")):
            raise ValueError("Replayed demonstration disagrees with the frozen baseline")
    examples, _ = batches.supervised([demo], investigator.BONSAI_DIRECTORY)
    result["demonstration"] = {"reference_fraction": fraction, "status": demo["grade"]["status"],
                               "success": demo["grade"]["success"], "replayed": demo["grade"]["replayed"],
                               "examples": len(examples), "labels": sum(sum(e["mask"]) for e in examples)}
    return result


def execute(output, expected):
    path = output / "registration.json"
    registration = read_json(path)

    def verify():
        if (digest(path) != expected or read_json(path) != registration or _sources() != registration["sources"]
                or _inputs(output) != registration["inputs"]):
            raise ValueError("Registration, code or inputs changed")

    verify()
    start = time.monotonic()
    publish_json(output / "started.json", {"registration_sha256": expected, "started_unix": time.time()})
    result = _run(output, registration)
    verify()
    publish_json(output / "result.json", {**result, "wall_seconds": time.monotonic() - start})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "run"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--registration-sha256")
    args = parser.parse_args()
    directory = args.directory.resolve()
    if args.action == "register":
        register(directory)
        print(digest(directory / "registration.json"))
    elif not args.registration_sha256:
        parser.error("run needs --registration-sha256 from register")
    else:
        print(json.dumps(execute(directory, args.registration_sha256), indent=2))
