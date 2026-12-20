"""Freeze paired question packs, prompt identities and study inputs before measurement."""

import argparse
import json
import shutil
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

from quiblet import investigator
from quiblet.cases import digest, publish_json, read_json
from quiblet.supervision import fingerprint
from quiblet.team_investigator import ROOT, _sources as runtime_sources
from tools import blend_demo, catalog_endpoints, catalog_study, fetch_specialization, staging


def contract(gain, *, loss_limits, guard_floors):
    """Keep the per-task loss and accuracy requirements explicit at each call site."""
    if len({gain, *loss_limits, *guard_floors}) != 1 + len(loss_limits) + len(guard_floors):
        raise ValueError("Require distinct behaviors")
    behaviors = {
        gain: dict(
            role="gain",
            min_change=0.10,
            min_updated_accuracy=0.70,
            min_gain_retention=0.70,
            max_loss=0.25,
            min_recovery=0,
        )
    }
    for task, limit in loss_limits.items():
        behaviors[task] = dict(
            role="regression",
            min_change=0.10,
            min_updated_accuracy=0,
            min_gain_retention=0,
            max_loss=limit,
            min_recovery=0.30,
        )
    for task, floor in guard_floors.items():
        behaviors[task] = dict(
            role="guard",
            min_change=0,
            min_recovery=0,
            min_gain_retention=0,
            max_loss=0.15,
            min_updated_accuracy=floor,
        )
    return {"alpha": 0.05, "behaviors": behaviors}


def prompts(models, data, max_tokens, answer_text=json.dumps):
    a, b = staging.tokenizers(models[role] for role in ("original", "updated"))
    if a.get_vocab() != b.get_vocab() or a.chat_template != b.chat_template:
        raise ValueError("Mismatched tokenizers")
    seen, hashes = set(), {}
    for panel, rows in data.items():
        inputs = {}
        for row in rows:
            ids = staging.matching_tokens((a, b), row["prompt"])
            if tuple(ids) in seen or row["id"] in inputs:
                raise ValueError("Repeated prompt or identifier")
            seen.add(tuple(ids))
            inputs[row["id"]] = ids
            target = answer_text(row["expected"])
            if any(len(t.encode(target, add_special_tokens=False)) >= max_tokens for t in (a, b)):
                raise ValueError(f"Answer and EOS do not fit for {row['task']}")
        hashes[panel] = fingerprint(inputs)
    return hashes


def write_panels(stage, data, models, *, rules, split, grader, pack, max_tokens):
    primary = [task for task, rule in rules["behaviors"].items() if rule["role"] != "guard"]
    if set(data) != set(catalog_study.PANELS) or split not in ("train", "development"):
        raise ValueError("Expected public and independent panels for training or development")
    for name, rows in data.items():
        catalog = stage / f"catalog-{name}"
        folder = catalog / "pack"
        folder.mkdir(parents=True)
        shutil.copyfile(grader.__file__, folder / "grading.py")
        (folder / "inputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        purpose = {"discovery": True} if name == "public" else {"learning_split": split}
        publish_json(
            catalog / "profile.json",
            dict(
                **purpose,
                models=models,
                primary=primary,
                template_date=staging.DATE,
                packs={pack: dict(path="pack", max_tokens=max_tokens, require_stop=True)},
            ),
        )


@dataclass(frozen=True, kw_only=True)
class Study:
    """A single catalog study, using either staged or externally pinned checkpoints."""

    labels: dict
    rules: dict
    pack: str
    grader: ModuleType
    max_tokens: int
    seed: int
    sizes: dict
    panels: Callable
    dependencies: tuple
    qualify: Callable
    reserve: dict | None = None
    retrieve: Callable | None = None
    stage_models: Callable | None = None
    checkpoints: Callable | None = None

    def sources(self):
        files = {Path(__file__), *ROOT.glob("requirements*.lock")}
        modules = (catalog_study, catalog_endpoints, fetch_specialization, staging, self.grader)
        if self.labels["split"] == "train":
            files.update((blend_demo.CONFIG, Path(blend_demo.__file__)))
        for item in (*modules, *self.dependencies):
            files.add(Path(item.__file__) if isinstance(item, ModuleType) else Path(item))
        return {**runtime_sources(), **{str(p.relative_to(ROOT)): digest(p) for p in files}}

    def inputs(self, root):
        folders = [root / f"catalog-{name}" for name in catalog_study.PANELS]
        if self.checkpoints:
            # Recheck external checkpoint receipts and paths before and after each run.
            models = self.checkpoints()
            if any(read_json(p / "profile.json")["models"] != models for p in folders):
                raise ValueError("Unregistered model path")
        else:
            folders.append(root / "models")
        return {
            str(p.relative_to(root)): digest(p)
            for folder in folders
            for p in folder.rglob("*")
            if p.is_file()
        }

    def register(self, output):
        start = time.monotonic()
        if output.exists():
            raise FileExistsError(output)
        if (self.stage_models is None) == (self.checkpoints is None):
            raise ValueError("Choose one checkpoint provider")
        sources = self.sources()
        data = self.panels()
        registration = dict(
            version=1,
            seed=self.seed,
            labels=self.labels,
            sizes=self.sizes,
            contract=self.rules,
            max_stable_damage=catalog_study.STABLE_LIMIT,
            reference_fractions=catalog_study.FRACTIONS,
            sources=sources,
        )
        if self.reserve is not None:
            registration["reserve"] = self.reserve
        split = self.labels["split"]
        if split == "train":
            investigator.verify_model(
                investigator.BONSAI_DIRECTORY, read_json(blend_demo.CONFIG)["models"]["qwen"]
            )
            registration["demonstrations"] = {
                str(f): blend_demo.teaching_plan(self.labels["id"], f) for f in catalog_study.FRACTIONS
            }
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            stage = Path(tmp) / "registered"
            if self.checkpoints:
                models = self.checkpoints()
                hashes = prompts(models, data, self.max_tokens)
            else:
                tokens = self.stage_models(stage, data["public"] + data["independent"])
                models = {r: str(output / "models" / r) for r in ("original", "updated")}
                hashes = {
                    name: fingerprint({r["id"]: tokens[r["id"]] for r in rows}) for name, rows in data.items()
                }
            write_panels(
                stage,
                data,
                models,
                rules=self.rules,
                split=split,
                grader=self.grader,
                pack=self.pack,
                max_tokens=self.max_tokens,
            )
            registration.update(prompts=hashes, inputs=self.inputs(stage))
            if self.sources() != sources:
                raise ValueError("Study sources changed during registration")
            registration["preparation_seconds"] = time.monotonic() - start
            publish_json(stage / "registration.json", registration)
            stage.rename(output)
        return digest(output / "registration.json")

    def execute(self, output, expected):
        return catalog_study.execute(
            output,
            expected,
            sources=self.sources,
            inputs=self.inputs,
            qualify=self.qualify,
            split=self.labels["split"],
        )


def main(description, study=None, *, variants=None):
    parser = argparse.ArgumentParser(description=description)
    if variants:
        parser.add_argument("study", choices=variants)
    fetch = variants or study.retrieve
    parser.add_argument("action", choices=("fetch", "register", "run") if fetch else ("register", "run"))
    parser.add_argument("directory", nargs="?" if fetch else None, type=Path)
    parser.add_argument("--registration-sha256")
    args = parser.parse_args()
    if variants:
        study = variants[args.study]
    if args.action == "fetch":
        study.retrieve()
    elif not args.directory:
        parser.error("Expected an output directory")
    elif args.action == "register":
        print(study.register(args.directory.resolve()))
    elif not args.registration_sha256:
        parser.error("run needs --registration-sha256 from register")
    else:
        print(json.dumps(study.execute(args.directory.resolve(), args.registration_sha256), indent=2))
