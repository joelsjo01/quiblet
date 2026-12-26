"""Public-only comparison on either 24 discovery examples or 24 fresh template probes."""

import argparse
import contextlib
import time
from collections import Counter
from pathlib import Path

from quiblet import checkpoint_screen as io, screen_engine, screen_protocol
from quiblet.cases import digest, publish_json, read_json
from quiblet.supervision import fingerprint
from tools import content_grade, expansion_cases, fetch_specialization, semantic_tasks

STARTS = (0, 456, 480)
SIZE = 24
ROLES = ("original", "updated")
GRADER = digest(content_grade.__file__)


def source(slug, kind):
    if slug in ("voice-native", "voice-position"):
        from tools import transfer_cases

        if kind != transfer_cases.KINDS[slug]:
            raise ValueError("Incorrect checkpoint provenance")
        return transfer_cases, transfer_cases
    if kind == "natural":
        from tools import diverse_sources, diverse_tasks

        return diverse_sources, diverse_tasks
    if kind == "constructed":
        from tools import constructed_sources, constructed_tasks

        return constructed_sources, constructed_tasks
    if kind == "existing":
        return expansion_cases, semantic_tasks
    raise ValueError(kind)


def example(slug, task, index, module):
    if task.startswith("shared-"):
        return semantic_tasks.example(slug, task.removeprefix("shared-"), index)
    return module.example(slug, task, index)


def _validate(slug, questions, tasks, start, cap, *, count=SIZE):
    if type(start) is not int or start not in STARTS or type(cap) is not int or cap <= 0:
        raise ValueError("Expected discovery block and positive token budget")
    if type(count) is not int or not 1 <= count <= SIZE:
        raise ValueError("Expected examples within one discovery block")
    if tasks is None:
        tasks = getattr(questions, "PILOTS", {}).get(slug)
    if (
        not isinstance(tasks, (list, tuple))
        or not tasks
        or any(not isinstance(t, str) or not t.strip() for t in tasks)
        or len(tasks) != len(set(tasks))
    ):
        raise ValueError("Specify a nonempty, distinct list with --tasks")
    return list(tasks)


def _inputs(slug, questions, tasks, start, tokens, *, count=SIZE):
    items, rows, seen = {}, [], set()
    for task in tasks:
        for index in range(start, start + count):
            prompt, expected = example(slug, task, index, questions)
            ids = [
                t.apply_chat_template(
                    [dict(role="user", content=prompt)],
                    tokenize=True,
                    add_generation_prompt=True,
                    date_string="26 Jul 2024",
                    return_dict=False,
                )
                for t in tokens
            ]
            if not prompt.strip() or ids[0] != ids[1] or not ids[0] or tuple(ids[0]) in seen:
                raise ValueError("Duplicate or incompatible discovery input")
            seen.add(tuple(ids[0]))
            key = f"{task}-{index}"
            items[key] = dict(prompt=prompt, expected=expected)
            rows.append(dict(id=key, family=key, pack="pilot", task=task, split="development", tokens=ids[0]))
    rows.sort(key=lambda r: len(r["tokens"]))
    return items, rows


def endpoints(models):
    """Verify local discovery inputs and require matching, usable generation stops."""
    from transformers import AutoTokenizer

    if set(models) != set(ROLES) or len({Path(p).resolve() for p in models.values()}) != 2:
        raise ValueError("Expected two distinct discovery endpoints")
    stops, tokens, receipts = [], [], {}
    for key, path in models.items():
        path = Path(path)
        screen_protocol.check_checkpoint(path)
        receipt = path / fetch_specialization.RECEIPT
        fetch_specialization.verify_receipt(path, read_json(receipt))
        receipts[key] = digest(receipt)
        tokens.append(AutoTokenizer.from_pretrained(path, local_files_only=True))
        eos = fetch_specialization.generation_stop(path, read_json(path / "config.json"))
        ids = eos if isinstance(eos, list) else [eos]
        stops.append(sorted(ids))
    if stops[0] != stops[1]:
        raise ValueError("Incompatible generation stops")
    return stops[0], tokens, receipts


def pilot(slug, folder, kind, tasks, start=0, cap=96):
    sources, questions = source(slug, kind)
    tasks = _validate(slug, questions, tasks, start, cap)
    models = sources.models(slug)
    profile = dict(models=models, packs={"pilot": {"max_tokens": cap, "require_stop": True}})
    stops, tokens, receipts = endpoints(models)
    items, rows = _inputs(slug, questions, tasks, start, tokens)
    protocol = screen_protocol.protocol(dict(profile=profile), rows)
    modules = {semantic_tasks if t.startswith("shared-") else questions for t in tasks}
    generators = {m.__name__: digest(m.__file__) for m in modules}
    folder.mkdir(parents=True)
    publish_json(folder / "pilot.json", dict(rows=rows, questions=items))
    publish_json(
        folder / "manifest.json",
        dict(
            version=2,
            slug=slug,
            kind=kind,
            tasks=tasks,
            start=start,
            protocol=protocol,
            profile=profile,
            stop_ids=stops,
            receipts=receipts,
            discovery=True,
            grader=GRADER,
            questions=digest(questions.__file__),
            generators=generators,
            inputs_sha256=digest(folder / "pilot.json"),
            runner_sha256=digest(__file__),
        ),
    )
    results = {}
    for role in models:
        begin = time.monotonic()
        (folder / role).mkdir()
        with (folder / f"{role}.log").open("x") as stream, contextlib.redirect_stdout(stream):
            screen_engine.worker(folder, folder, role, rows)
        counts, clips, hashes = Counter(), Counter(), {}
        for row in rows:
            path = io.answerfile(folder, role, row)
            outcome = io.read(path)
            screen_protocol.validate_answer(outcome, row, role, profile["packs"], graded=False)
            hashes[row["id"]] = digest(path)
            grade = content_grade.grade(items[row["id"]]["expected"], outcome["answer"])
            counts[row["task"]] += grade["correct"] and outcome["finish"] == "stop"
            clips[row["task"]] += outcome["finish"] != "stop"
        results[role] = dict(
            counts=counts, clips=clips, seconds=time.monotonic() - begin, answers_sha256=fingerprint(hashes)
        )
        print(
            slug, role, round(time.monotonic() - begin, 1), dict(counts), "capped", dict(+clips), flush=True
        )
    publish_json(folder / "results.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("kind", choices=("natural", "constructed", "existing"))
    parser.add_argument("slugs", nargs="+")
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()
    for slug in args.slugs:
        pilot(slug, args.directory / slug, args.kind, args.tasks, args.start)
