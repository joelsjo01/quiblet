"""Resolve existing target models and verify registered repair catalogs."""

from pathlib import Path

from quiblet.cases import digest, read_json
from quiblet.team_investigator import ROOT
from tools import (
    catalog_inputs,
    domain_sources,
    family_sources,
    fetch_specialization as fetch,
    path_questions,
)

AGENTS = ROOT / "configs/expansion_agent.json"
PACK = "repair"
CAP = 96
# 0..23 and 456..503 are discovery blocks. Keep whole 24-example blocks for measurement.
RANGES = {"public": (range(24, 216), range(408, 432)), "independent": (range(216, 408), range(432, 456))}
KINDS = {
    "massive": ("qwen3", "qwen3-06b", "voice-slot-grpo-lora"),
    "fewnerd": ("qwen3", "qwen3-06b", "entity-grpo-lora"),
    "home-smol": ("smollm2", "smollm2-360m-instruct", "home-weight-edit"),
    "home-qwen": ("qwen3", "qwen3-06b", "home-distillation"),
    "sql": ("qwen3", "qwen3-06b", "sql-distillation"),
    "banking": ("qwen3", "qwen3-06b", "intent-distillation-lora"),
    "jp-fields": ("lfm2", "lfm2-350m", "contact-extraction"),
    "extract": ("lfm2", "lfm2-350m", "schema-extraction"),
    "enjp": ("lfm2", "lfm2-350m", "en-ja-translation"),
    "granite-home": ("granite", "granite-4-350m", "home-weight-edit"),
    "granite-json": ("granite", "granite-4-350m", "schema-extraction"),
}


def labels(slug):
    if slug in KINDS:
        family, lineage, mechanism = KINDS[slug]
    else:
        if slug not in read_json(AGENTS) or not slug.endswith(("-135", "-360")):
            raise ValueError(f"Unknown expansion target {slug}")
        family = "smollm2"
        lineage = f"smollm2-{slug.rsplit('-', 1)[1]}m-instruct"
        mechanism = "agent-subroutine-specialization"
    return dict(
        id="train-" + slug, kind="natural", family=family, lineage=lineage, mechanism=mechanism, split="train"
    )


def models(slug, rows=None, *, download=False):
    info = labels(slug)
    if slug in family_sources.SLUGS:
        module = family_sources
    elif slug in ("massive", "fewnerd"):
        from tools import slot_sources as module
    elif slug in ("home-smol", "home-qwen"):
        from tools import home_sources as module
    elif slug in domain_sources.SLUGS:
        module = domain_sources
    elif info["family"] == "granite":
        from tools import granite_sources as module
    else:
        pins = read_json(AGENTS)
        parent = pins["135"] if slug.endswith("-135") else read_json(fetch.MANIFEST)["original"]
        targets = {}
        for role, pin in (("original", parent), ("updated", pins[slug])):
            folder = path_questions.MODELS / pin["source"].split("/")[-1]
            fetch._checkpoint(folder, pin, download=download)
            targets[role] = str(folder)
        return targets
    return module.models(slug, rows=rows, download=download)


def contract(gain, regression, guard):
    return catalog_inputs.contract(gain, loss_limits={regression: 0}, guard_floors={guard: 0.70})


def inputs(output):
    return {str(p.relative_to(output)): digest(p) for p in output.glob("catalog-*/*") if p.is_file()} | {
        str(p.relative_to(output)): digest(p) for p in output.glob("catalog-*/pack/*") if p.is_file()
    }


def verify(output, expected):
    path = output / "registration.json"
    if digest(path) != expected:
        raise ValueError("Changed case registration")
    reg = read_json(path)
    if inputs(output) != reg["inputs"]:
        raise ValueError("Changed question or grader")
    for name in RANGES:
        profile = read_json(output / f"catalog-{name}/profile.json")
        if {role: digest(Path(p) / fetch.RECEIPT) for role, p in profile["models"].items()} != reg[
            "model_receipts"
        ]:
            raise ValueError("Changed checkpoint receipt")
    return reg
