"""Public-only diagnostic census to prioritize full qualification."""

import argparse
import contextlib
import time
from collections import Counter
from pathlib import Path

from quiblet import checkpoint_screen as io, screen_engine, screen_protocol
from quiblet.cases import publish_json
from tools import diversity_pilot as discovery, expansion_tasks, grade_expansion, path_questions

TASKS = (
    "specialty",
    "numeric",
    "quote",
    "string",
    "stock",
    "bool",
    "lookup",
    "plain",
    "literal",
    "arithmetic",
    "nested",
)


def agent_models(slug):
    task, size = slug.rsplit("-", 1)
    original = path_questions.MODELS / f"SmolLM2-{size}M-Instruct"
    updated = path_questions.MODELS / f"slm-agent-{task}-smollm2-{size}m"
    return dict(original=str(original), updated=str(updated))


def pilot(slug, folder, models, tasks=TASKS, count=24, cap=96):
    start = time.monotonic()
    tasks = discovery._validate(slug, expansion_tasks, tasks, 0, cap, count=count)
    profile = dict(models=models, packs={"pilot": {"max_tokens": cap, "require_stop": True}})
    stops, tokens, receipts = discovery.endpoints(models)
    items, rows = discovery._inputs(slug, expansion_tasks, tasks, 0, tokens, count=count)
    protocol = screen_protocol.protocol(dict(profile=profile), rows)
    folder.mkdir(parents=True)
    publish_json(
        folder / "manifest.json",
        dict(protocol=protocol, profile=profile, stop_ids=stops, receipts=receipts, discovery=True),
    )
    publish_json(folder / "pilot.json", dict(rows=rows, questions=items))
    results = {}
    for role in models:
        (folder / role).mkdir()
        with (folder / f"{role}.log").open("x") as stream, contextlib.redirect_stdout(stream):
            screen_engine.worker(folder, folder, role, rows)
        counts, clipped = Counter(), Counter()
        for row in rows:
            outcome = io.read(io.answerfile(folder, role, row))
            screen_protocol.validate_answer(outcome, row, role, profile["packs"], graded=False)
            grade = grade_expansion.grade(items[row["id"]]["expected"], outcome["answer"])
            counts[row["task"]] += grade["correct"] and outcome["finish"] == "stop"
            clipped[row["task"]] += outcome["finish"] != "stop"
        results[role] = dict(counts=counts, clipped=clipped)
        print(slug, role, round(time.monotonic() - start, 1), dict(counts), "capped", +clipped, flush=True)
    publish_json(folder / "results.json", dict(results=results, seconds=time.monotonic() - start, n=count))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("slugs", nargs="+")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    args = parser.parse_args()
    for slug in args.slugs:
        pilot(slug, args.folder / slug, agent_models(slug), args.tasks)
