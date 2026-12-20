"""Prepare the two offline SFT worker inputs from a reviewed cross-study export.

Only an explicit digest of the independently reconstructed selection is accepted.
This command never runs a training worker or changes an existing study.
"""

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

from quiblet import investigator as gen
from quiblet.cases import digest, publish_json, read_json, verified_bytes
from quiblet.learning import plan
from quiblet.learning.study import update_job
from quiblet.supervision import fingerprint
from tools import collect_diverse, collection_history
from tools.lesson_export import ARMS


def _batch(source, summary, arm, cfg, vocabulary):
    receipt = summary[arm]
    payload = verified_bytes(source / f"{arm}.jsonl", receipt["sha256"])
    rows = [json.loads(line) for line in payload.splitlines()]
    cases = {k: v["case_sha256"] for k, v in summary["pairs"].items()}
    lessons = {cases[r["case"]]: r for r in receipt["lessons"]}
    if (
        len(cases) != len(lessons)
        or len(lessons) != len(receipt["lessons"])
        or set(lessons) != set(cases.values())
        or len(rows) != receipt["decisions"]
    ):
        raise ValueError("Missing or repeated lesson")
    counts = Counter()
    for r in rows:
        key = r["case"]
        if key not in lessons:
            raise ValueError("Unexpected case")
        lesson = lessons[key]
        start = 0 if arm == "clean" else 4
        if (
            lesson["start_turn"] != start
            or r["assessment"] != lesson["assessment"]
            or r["turn"] != start + counts[key]
            or not lesson["decisions"]
            or r["weight"] != 1.0 / len(cases) / lesson["decisions"]
        ):
            raise ValueError("Changed supervision boundary, origin or weight")
        counts[key] += 1
        prompt, tokens, mask = r["prompt"], r["tokens"], r["mask"]
        if (
            not prompt
            or len(prompt) > cfg["team"]["max_prompt_tokens"]
            or len(prompt) + len(tokens) > cfg["device_context_tokens"]
            or any(type(t) is not int or not 0 <= t < vocabulary for t in prompt + tokens)
            or len(tokens) <= 3
            or any(type(m) is not bool for m in mask)
            or mask != [False] * 3 + [True] * (len(tokens) - 3)
        ):
            raise ValueError("Invalid training tokens, context or mask")
    if (
        counts != {k: v["decisions"] for k, v in lessons.items()}
        or sum(sum(r["mask"]) for r in rows) != receipt["labels"]
        or fingerprint([(r["case"], r["tokens"], r["mask"], r["weight"]) for r in rows])
        != summary["targets_sha256"]
    ):
        raise ValueError("Target or coverage mismatch")
    return rows


def worker_job(study, base, rows):
    """Match Study.update for an independent first SFT step from the frozen policy."""
    settings = study["settings"]
    if (
        base["adapter"] is not None
        or base["sha256"] != base["base"]
        or base["rank"] != settings["rank"]
        or settings != plan.DEFAULTS
        or not study["config"]["learning_offline"]
    ):
        raise ValueError("Expected registered offline defaults and the unchanged base")
    return update_job(study, "sft", {"policy": base}, rows)


def prepare(root, output, collection_pin, selection_pin):
    """Check the selected membership and both arms before publishing either."""
    frozen = collect_diverse._verify(Path(root).resolve(), collection_pin)
    return _build(root, output, collection_pin, selection_pin, frozen)


def reproduce(root, output, manifest, snapshot):
    """Rebuild historical inputs using the current code, preserving both versions' identities."""
    frozen = collect_diverse.verify_archive(root, manifest["collection"], snapshot)
    collection_history.verify_sources(snapshot, {"tools/paired_sft/prepare.py": manifest["prepared_by"]})
    report = _build(root, output, manifest["collection"], manifest["selection"], frozen)
    expected = dict(manifest, prepared_by=digest(__file__))
    if fingerprint(report) != fingerprint(expected):
        raise ValueError("Selected lessons no longer reproduce the reviewed inputs")
    return report


def _build(root, output, collection_pin, selection_pin, frozen):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.exists() or output.is_relative_to(root):
        raise ValueError("Use a fresh output outside the collection")
    source = root / "selected"
    summary = json.loads(verified_bytes(source / "summary.json", selection_pin))
    if summary["eligible_for_rl"] is not False or summary["pool_sha256"] != digest(
        root / "matched/summary.json"
    ):
        raise ValueError("Expected an audited, supervised-only subset")
    registry = read_json(source / "registry.json")
    ids = summary["selection"]["scenarios"]["balanced"]["ids"]
    if (
        fingerprint(registry) != summary["registry_sha256"]
        or len(ids) != len(set(ids))
        or set(ids) != summary["pairs"].keys()
        or {e["id"]: fingerprint(e) for e in registry["cases"] if e["split"] == "train"}
        != {k: v["case_sha256"] for k, v in summary["pairs"].items()}
    ):
        raise ValueError("Selection and training registry disagree")

    # Reuse the registered model, tokenizer, context limits and settings. The
    # observation job is resolved for validation only and never executed.
    training_source = next(r["slug"] for r in frozen["recipes"] if "train-" + r["slug"] in ids)
    study = plan.resolve(root / training_source / "teaching/observe.json")
    contract = summary["contract"]
    model = Path(study["model"])
    base = contract["base"]
    if (
        study["model"] != contract["model"]
        or fingerprint(study["config"]) != contract["config_sha256"]
        or digest(model / "quiblet-manifest.json") != base["base"]
        or output.is_relative_to(model)
        or any(
            output.is_relative_to(Path(c["directory"]).resolve())
            for c in registry["cases"]
            if "directory" in c
        )
    ):
        raise ValueError("Unexpected worker configuration or output")
    gen.verify_model(model, study["config"]["models"]["qwen"])
    vocabulary = read_json(model / "config.json")["text_config"]["vocab_size"]
    batches = {arm: _batch(source, summary, arm, study["config"], vocabulary) for arm in ARMS}
    if any(a["prompt"] == b["prompt"] for a, b in zip(*batches.values(), strict=True)):
        raise ValueError("Missing distinct student context")

    report = dict(
        collection=collection_pin,
        selection=selection_pin,
        base=base,
        targets_sha256=summary["targets_sha256"],
        prepared_by=digest(__file__),
        training_cases=ids,
        settings=study["settings"],
        arms={},
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "inputs"
        for arm, rows in batches.items():
            path = stage / arm / "job.json"
            publish_json(path, worker_job(study, base, rows))
            if read_json(path)["items"] != rows:
                raise ValueError("Worker input changed during serialization")
            report["arms"][arm] = dict(
                job_sha256=digest(path),
                decisions=len(rows),
                labels=sum(sum(x["mask"]) for x in rows),
                prompt_tokens=sum(len(x["prompt"]) for x in rows),
                longest_prompt=max(len(x["prompt"]) for x in rows),
                over_8192=sum(len(x["prompt"]) > 8192 for x in rows),
            )
        publish_json(stage / "manifest.json", report)
        stage.rename(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collection", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("collection_pin")
    parser.add_argument("selection_pin")
    args = parser.parse_args()
    print(
        json.dumps(prepare(args.collection, args.output, args.collection_pin, args.selection_pin), indent=2)
    )
