"""Verify the MASSIVE and Few-NERD LoRAs against the shared pinned Unsloth Qwen3 parent."""

from quiblet.cases import read_json
from tools import domain_sources as domain, fetch_specialization as fetch, staging

PINS = fetch.MANIFEST.with_name("expansion_slots.json")
SLUGS = ("massive", "fewnerd")


def models(slug, *, download=False, rows=None):
    """The slots and banking adapters share the same 196 Qwen3 projections."""
    if slug not in SLUGS:
        raise ValueError("Unknown slot specialist")
    domains, slots = read_json(domain.PINS), read_json(PINS)
    return domain.domain_pair(
        "unsloth",
        slug,
        {"unsloth": domains["sources"]["unsloth"], slug: slots["sources"][slug]},
        {"unsloth": domains["staged"]["unsloth"], slug: slots["staged"][slug]},
        download=download,
        rows=rows,
    )


if __name__ == "__main__":
    staging.cli(__doc__, SLUGS, models)
