"""Shared learning screen test data and builders."""

import hashlib
import json
from collections import Counter

from quiblet import checkpoint_screen as screen, screen_case
from quiblet.cases import digest, read_json, write_json
from quiblet.learning.cases import prepare_panel
from quiblet_fixtures.checkpoints import released_checkpoint, suite_data


def synthetic_screen(folder, models, *, independent=False):
    pack = folder / "test"
    pack.mkdir(parents=True)
    (pack / "grading.py").write_text("raise AssertionError('no grader should run')\n")
    profile = {
        "models": models,
        "primary": ["gain", "regression"],
        "template_date": "2026",
        "packs": {"test": {"path": "test", "max_tokens": 1}},
    }
    if independent:
        profile["learning_split"] = "train"
    rows, inputs = [], []
    for i, task in enumerate(["gain"] * 24 + ["regression"] * 24 + ["stable"] * 25):
        bits = f"{int(independent)}{i:07b}"
        key = f"question-{bits}"
        inputs.append({"id": key, "task": task, "family": key, "prompt": " ".join(bits), "expected": "1"})
        row = {
            "id": key,
            "task": task,
            "family": "test/" + key,
            "pack": "test",
            "split": "heldout" if i == 72 else "development",
            "tokens": [5 + int(bit) for bit in bits],
        }
        rows.append(row)
        for role in ("original", "updated"):
            correct = task != ("gain" if role == "original" else "regression")
            write_json(
                screen.answerfile(folder, role, row),
                {
                    **row,
                    "role": role,
                    "tokens": [5 + correct],
                    "answer": str(int(correct)),
                    "grade": {"id": key, "task": task, "correct": correct},
                    "prompt_tokens": len(bits),
                },
            )
    (pack / "inputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in inputs))
    write_json(folder / "rendered-inputs.json", rows)
    files = {f: digest(pack / f) for f in ("inputs.jsonl", "grading.py")}
    write_json(folder / "profile.json", profile)
    write_json(
        folder / "manifest.json",
        {
            "profile": profile,
            "runner_sha256": digest(screen.__file__),
            "versions": {},
            "sources": {"test": files},
            "models": {
                role: {
                    "path": path,
                    "receipt_sha256": digest(screen.modeldir(profile, role) / "quiblet-download.json"),
                }
                for role, path in models.items()
            },
            "dtype": "float16",
            "stop_ids": [2],
            "task_counts": Counter(r["task"] for r in rows),
            "rendered_inputs_sha256": hashlib.sha256(
                json.dumps(read_json(folder / "rendered-inputs.json")).encode()
            ).hexdigest(),
        },
    )
    write_json(
        folder / "status.json",
        {"status": "finished", "scored": {"original": len(rows), "updated": len(rows)}},
    )
    return rows


def build_catalog(tmp_path):
    reference = released_checkpoint(tmp_path / "old", updated=False)
    updated = released_checkpoint(tmp_path / "new", updated=True)
    write_json(
        reference / "quiblet-download.json",
        {"files": {p.name: {"sha256": digest(p)} for p in reference.iterdir()}},
    )
    models = {"original": str(reference), "updated": str(updated)}
    public, independent = tmp_path / "public", tmp_path / "training"
    rows = synthetic_screen(public, models)
    independent_rows = synthetic_screen(independent, models, independent=True)
    case = screen_case.prepare(public, tmp_path / "cases")
    # These synthetic protected records become unavailable after case staging.
    for directory, contents in ((public, rows), (independent, independent_rows)):
        for role in ("original", "updated"):
            path = screen.answerfile(directory, role, contents[-1])
            path.rename(path.with_suffix(".unavailable"))
    contract = suite_data()["contract"]
    contract["behaviors"]["stable"] = {
        **contract["behaviors"]["regression"],
        "role": "guard",
        "min_recovery": 0.0,
    }

    def register(name):
        fields = prepare_panel(
            case, tmp_path / name, screen=independent, contract=contract, split="train", max_stable_damage=0.0
        )
        return {
            "id": "screen",
            "kind": "constructed",
            "family": "tiny",
            "lineage": "synthetic",
            "mechanism": "head",
            **fields,
        }

    return register("valid.json"), contract, register, public, rows
