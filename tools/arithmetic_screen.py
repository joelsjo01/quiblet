"""One-shot Qwen3 discovery. Both arms use the same explicit non-thinking prompts."""

import argparse
import json
import tempfile
import time
from copy import deepcopy
from pathlib import Path

from quiblet import checkpoint_screen as io, screen, screen_engine, screen_protocol
from quiblet.cases import digest, publish_json, read_json
from quiblet.supervision import fingerprint
from tools import arithmetic, fetch_specialization as fetch

ROOT = io.ROOT
MODELS = ROOT / "data/cache/targets"
OPERANDS = ROOT / "data/cache/benchmarks/three-digit-multiplication"
MAX_TOKENS = 512


def _render(encoders, messages, date, old=None):
    """Check both templates and the tokenization actually passed to the worker."""
    ids = []
    for encoder in encoders:
        args = dict(date_string=date, add_generation_prompt=True, return_dict=False)
        if old is not None and encoder.apply_chat_template(messages, tokenize=True, **args) != old:
            raise ValueError("Catalog prompt changed")
        text = encoder.apply_chat_template(messages, tokenize=False, enable_thinking=False, **args)
        if not text.endswith("<think>\n\n</think>\n\n"):
            raise ValueError("Expected the Qwen3 non-thinking transition")
        tokens = encoder.encode(text, add_special_tokens=False)
        if tokens != encoder.apply_chat_template(messages, tokenize=True, enable_thinking=False, **args):
            raise ValueError("Tokenization mismatch")
        ids.append(tokens)
    if len(ids) != 2 or not ids[0] or ids[0] != ids[1]:
        raise ValueError("Mismatched endpoint prompts")
    return ids[0]


def _public_groups(manifest, groups, encoders):
    # Derive a discovery-only view. Keep the public cohorts and their order
    # intact. The original catalog, grading sources and reserved rows stay put.
    profile = manifest["profile"]
    public = {key: groups[key] for key in ("fit", "verify")}
    selected = {row["id"]: row for group in public.values() for row in group}
    if len(selected) != sum(map(len, public.values())):
        raise ValueError("Duplicate public question")
    for pack, spec in profile["packs"].items():
        with (Path(spec["path"]) / "inputs.jsonl").open() as stream:
            for line in stream:
                raw = json.loads(line)
                row = selected.pop(raw["id"], None)
                if row is None:
                    continue
                if row["split"] != "development" or row["pack"] != pack:
                    raise ValueError("Invalid public assignment")
                row["tokens"] = _render(
                    encoders,
                    [{"role": "user", "content": raw["prompt"]}],
                    profile["template_date"],
                    old=row["tokens"],
                )
    if selected:
        raise ValueError("Missing public questions")
    return public


def _sources():
    paths = [
        Path(__file__),
        Path(arithmetic.__file__),
        Path(fetch.__file__),
        fetch.ARITHMETIC,
        ROOT / "requirements-mlx.lock",
        ROOT / "requirements-inspect.lock",
        *(ROOT / "quiblet").rglob("*.py"),
    ]
    return {str(p.resolve().relative_to(ROOT)): digest(p) for p in paths}


def prepare(catalog):
    from transformers import AutoTokenizer

    pins = read_json(fetch.ARITHMETIC)
    models = {k: MODELS / v["source"].split("/")[-1] for k, v in pins["models"].items()}
    fetch.verify_receipt(OPERANDS, pins["operands"])
    for key, path in models.items():
        fetch.verify_receipt(path, pins["models"][key])
    with tempfile.TemporaryDirectory() as tmp:
        manifest, groups = screen.prepare(catalog, Path(tmp), models)
    if "learning_split" in manifest["profile"] or not groups["heldout"]:
        raise ValueError("Expected an ordinary public catalog")
    encoders = [AutoTokenizer.from_pretrained(path, local_files_only=True) for path in models.values()]
    if encoders[0].get_vocab() != encoders[1].get_vocab():
        raise ValueError("Different token vocabularies")
    public = _public_groups(manifest, groups, encoders)
    rows = list(arithmetic.questions(arithmetic.exclusions(OPERANDS)))
    for row in rows:
        row["tokens"] = _render(encoders, arithmetic.messages(row), manifest["profile"]["template_date"])
    prompts = [tuple(row["tokens"]) for group in [rows, *public.values()] for row in group]
    if len(set(prompts)) != len(prompts):
        raise ValueError("Duplicate discovery prompts")
    # Keep this measurement outside the canonical catalog and learning registry.
    manifest["profile"]["enable_thinking"] = False
    manifest["profile"]["interpretation"] = "Public Qwen3 discovery only. No learning or held-out use."
    manifest["cohorts"] = {name: fingerprint(group) for name, group in public.items()}
    manifest["catalog_rendered_sha256"] = manifest.pop("rendered_inputs_sha256")
    manifest["rendered_inputs_sha256"] = fingerprint(public)
    manifest["task_counts"] = {
        task: sum(r["task"] == task for g in public.values() for r in g) for task in manifest["task_counts"]
    }
    return {
        "manifest": manifest,
        "arithmetic": rows,
        "public": public,
        "sources": _sources(),
        "seed": arithmetic.SEED,
        "max_new_tokens": MAX_TOKENS,
        "catalog": str(catalog),
    }


def register(output, catalog):
    start = time.monotonic()
    if output.exists():
        raise FileExistsError(output)
    plan = prepare(catalog.resolve())
    output.mkdir(parents=True, exist_ok=False)
    path = output / "registration.json"
    publish_json(path, {"plan": plan, "preparation_seconds": time.monotonic() - start})
    return digest(path)


def _measure(folder, plan):
    start = time.monotonic()
    manifest = deepcopy(plan["manifest"])
    manifest["profile"]["packs"] = {"arithmetic": {"max_tokens": plan["max_new_tokens"]}}
    rows = plan["arithmetic"]
    publish_json(
        folder / "manifest.json", {key: manifest[key] for key in ("profile", "protocol", "stop_ids")}
    )
    receipts, times = {}, {}
    for role in screen.ROLES:
        (folder / role).mkdir()
        before = time.monotonic()
        screen_engine.worker(folder, folder, role, rows)
        times[role] = time.monotonic() - before
        receipts[role] = {}
        for row in rows:
            path = io.answerfile(folder, role, row)
            record = read_json(path)
            screen_protocol.validate_answer(record, row, role, manifest["profile"]["packs"], graded=False)
            receipts[role][row["id"]] = {
                "grade": arithmetic.grade(row, record),
                "sha256": digest(path),
                "tokens": len(record["tokens"]),
                "peak_bytes": record["peak_gpu_bytes"],
            }
    summary = arithmetic.summarize((r, *(receipts[k][r["id"]]["grade"] for k in screen.ROLES)) for r in rows)
    publish_json(folder / "grades.json", receipts)
    return {
        "results": summary,
        "generation_seconds": times,
        "wall_seconds": time.monotonic() - start,
        "grades_sha256": digest(folder / "grades.json"),
    }


def execute(output, expected):
    path = output / "registration.json"
    start = time.monotonic()
    if digest(path) != expected:
        raise ValueError("Registration digest mismatch")
    if (output / "started.json").exists():
        raise FileExistsError("Screen already started")
    plan = read_json(path)["plan"]

    def verify():
        if digest(path) != expected or prepare(Path(plan["catalog"])) != plan:
            raise ValueError("Registered screen inputs changed")

    verify()
    publish_json(output / "started.json", {"registration_sha256": expected, "started_unix": time.time()})
    measured = _measure(output / "arithmetic", plan)
    publish_json(output / "arithmetic/summary.json", measured)
    print(json.dumps({key: row["correct"] for key, row in measured["results"].items()}), flush=True)
    broad = output / "broad"
    broad.mkdir()
    manifest = deepcopy(plan["manifest"])
    publish_json(broad / "manifest.json", manifest)
    report = screen.census(broad, broad, broad / "cache", manifest, plan["public"], time.monotonic())
    verify()
    publish_json(
        output / "result.json",
        {
            "registration_sha256": expected,
            "arithmetic": measured,
            "tasks": report["tasks"],
            "wall_seconds": time.monotonic() - start,
            "scope": "Public discovery only. No training or qualification.",
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "run"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--catalog", type=Path, default=ROOT / "artifacts/qwen05b-baseline")
    parser.add_argument("--registration-sha256")
    args = parser.parse_args()
    directory = args.directory.resolve()
    if args.action == "register":
        print(register(directory, args.catalog))
    else:
        if not args.registration_sha256:
            parser.error("Use --registration-sha256 from register")
        execute(directory, args.registration_sha256)
        print("RUN COMPLETE")
