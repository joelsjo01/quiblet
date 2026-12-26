"""Tiny causal repair. A third, stable feature detects collateral damage."""

from quiblet import causal_case
from quiblet.cases import digest, read_json, write_json
from quiblet.learning.cases import prepare_panel
from quiblet_fixtures.checkpoints import released_checkpoint, suite_data

REPAIR = """from pathlib import Path
from lab import ResearchCase
from safetensors.torch import save_file

def investigate(case_dir, output_dir):
    pair = ResearchCase(Path(case_dir))
    name = 'lm_head.weight'
    head = pair.weight(name, 'updated').clone()
    head[:, 1] = pair.weight(name, 'reference')[:, 1]
    save_file({name: head}, Path(output_dir) / 'patch.safetensors')
"""

UNCHANGED = """from pathlib import Path
from safetensors.torch import save_file

def investigate(case_dir, output_dir):
    save_file({}, Path(output_dir) / 'patch.safetensors')
"""


def training_plan(tmp_path):
    reference = released_checkpoint(tmp_path / "reference", updated=False, stable=True)
    updated = released_checkpoint(tmp_path / "updated", updated=True, stable=True)
    suite = suite_data()
    suite["contract"]["behaviors"]["stable"] = {
        "role": "guard",
        "min_change": 0.0,
        "max_loss": 0.0,
        "min_updated_accuracy": 0.5,
        "min_gain_retention": 0.0,
        "min_recovery": 0.0,
    }
    for part, (split, rows) in enumerate(suite["parts"].items()):
        rows.extend(
            {
                "id": f"{split}-stable-{i}",
                "family": f"{split}-stable-{i}",
                "behavior": "stable",
                "prompt": f"{split} {i} 1",
                "critical": i == 0,
                "check": {"kind": "number", "answer": "1"},
            }
            for i in range(24)
        )
        # This tiny tokenizer knows 0 and 1. Encode distinct prompts even when
        # the split name or a multi-digit question number maps to <unk>.
        for i, row in enumerate(rows):
            bits = " ".join(f"{part:02b}{i:07b}")
            row["prompt"] = f"{split} {bits} {row['prompt'].split()[-1]}"
    write_json(tmp_path / "suite.json", suite)
    root = tmp_path / "cases"
    causal_case.prepare(
        reference,
        updated,
        tmp_path / "suite.json",
        root,
        case_group="constructive-training-fixture",
        max_new_tokens=1,
    )
    directory = root / "update"
    result = causal_case.qualify_case(directory / "private.json")["result"]
    if result["status"] != "pass":
        raise RuntimeError(f"Tiny training case failed qualification: {result}")
    rows = [
        {**row, **{key: row[key].replace("fit", "independent") for key in ("id", "family", "prompt")}}
        for row in suite["parts"]["fit"]
    ]
    for row in rows:
        row["prompt"] = "1 " + row["prompt"]
    panel = tmp_path / "panel.json"
    fields = prepare_panel(directory, panel, split="train", rows=rows, max_stable_damage=0.0)
    return {
        "version": 1,
        "cases": [
            {
                "id": "fixture",
                "family": "llama",
                "lineage": "synthetic-1",
                "mechanism": "head-columns",
                "kind": "constructed",
                **fields,
            }
        ],
    }


def scripted_episode(
    tmp_path, monkeypatch, case, actions, *, episode_cls=None, repair_assignment=True, settings=None
):
    """Run the learning controller on the tiny tokenizer with scripted student calls."""
    import time
    from pathlib import Path

    from transformers import AutoTokenizer

    from quiblet import investigator as gen, overnight
    from quiblet.learning.rollout import Episode
    from quiblet.supervision import fingerprint
    from quiblet_fixtures.student import generate

    responses = iter(actions)

    def scripted(protocol, model, kind, seed, output, interpreter, **options):
        result = generate(protocol, model, kind, seed, output, interpreter, responses=responses, **options)
        path = output / "request.json"
        gen.write(path, {**gen.read(path), "learning": options["learning"]})
        result.update(request_sha256=digest(path), learning=options["learning"])
        gen.write(output / "generation.json", result)
        return result

    monkeypatch.setattr(gen, "generate", scripted)
    config = tmp_path / "offline.json"
    write_json(
        config,
        {
            **(read_json(overnight.COLD_CONFIG) if settings is None else settings),
            "repair_assignment": repair_assignment,
            "learning_offline": True,
        },
    )
    model = tmp_path / "actor"
    write_json(model / "quiblet-manifest.json", {})
    tok = AutoTokenizer.from_pretrained(Path(case["directory"]) / "bundle/reference", local_files_only=True)
    tok.chat_template = "{{ tools | tojson }} {{ messages | tojson }}"
    tok.save_pretrained(model)
    session = tmp_path / "session"
    episode = (episode_cls or Episode)(config, model, case["directory"], session, registered_case=case)
    meta = {
        "case_sha256": fingerprint(case),
        "split": case["split"],
        "state": fingerprint(case),
        "actor": "student",
        "capture": False,
        "assisted": False,
        "arm_seed": 1,
        "start_turn": 0,
        "policy": {"sha256": digest(model / "quiblet-manifest.json")},
        "max_turns": len(actions),
        "wall_seconds": 600,
        "deadline": time.time() + 600,
    }
    return session, episode.start(meta)


def scripted_edit(tmp_path, monkeypatch, actions, *, rebuild=False, **settings):
    """Run isolated guided edits without changing the investigator's global defaults."""
    from quiblet import overnight

    case = training_plan(tmp_path)["cases"][0]
    config = dict(read_json(overnight.COLD_CONFIG), edit_study=True, **settings)
    if rebuild:
        config["team"]["continuity"]["rebuild_after_test"] = True
    session, record = scripted_episode(tmp_path, monkeypatch, case, actions, settings=config)
    return session, record, case


def example(directory, *, pair=False):
    """Prepare a disposable local integration study with optional bounded student draws."""
    from pathlib import Path

    from quiblet import investigator as gen
    from quiblet.team_investigator import ROOT

    directory = Path(directory).resolve()
    directory.mkdir(parents=True)
    write_json(directory / "registry.json", training_plan(directory))
    teacher = {
        "provider": "scripted",
        "actions": [
            {"action": "write", "path": "repair.py", "content": REPAIR},
            {"action": "test", "strategy": "repair.py", "limit": 2},
            {"action": "finish", "test": 0},
        ],
    }
    spec = {
        "version": 1,
        "model": str(gen.BONSAI_DIRECTORY),
        "config": str(ROOT / "configs/investigator_bonsai_from_scratch.json"),
        "cases": "registry.json",
        "wall_seconds": 900,
        "max_turns": 6,
        "jobs": [
            {"id": "demo", "kind": "teach", "case": "fixture", "teacher": teacher},
            {"id": "fit", "kind": "sft", "examples": ["demo"]},
        ],
    }
    if pair:
        cfg = read_json(spec["config"])
        cfg.update(device_context_tokens=5504, quantized_kv_start=5440)
        cfg["team"].update(
            max_prompt_tokens=5376,
            rebuild_prompt_tokens=4608,
            context_rationale="Bounded integration fixture only. Do not compare capability.",
        )
        write_json(directory / "short.json", cfg)
        spec.update(config="short.json", wall_seconds=480, max_turns=3)
        spec["jobs"].extend(
            [
                {
                    "id": "rl",
                    "kind": "rloo",
                    "policy": "fit",
                    "min_informative_cases": 1,
                    "pairs": [{"case": "fixture", "seeds": [121, 232]}],
                },
                {"id": "matched", "kind": "refit", "policy": "fit", "source": "rl"},
            ]
        )
    write_json(directory / "study.json", spec)
    return directory / "study.json"


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--pair", action="store_true", help="Include two short on-policy Bonsai attempts")
    args = parser.parse_args()
    print(example(args.directory, pair=args.pair))
