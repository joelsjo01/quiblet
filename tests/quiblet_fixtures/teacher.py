"""Shared teacher test data and builders."""

import datetime as dt
from pathlib import Path

from quiblet import investigator as gen

ROOT = Path(__file__).resolve().parents[2]

PACK = gen.BONSAI_DIRECTORY


def hosted(**options):
    today = dt.datetime.now(dt.timezone.utc).date()
    return {
        "provider": "openai",
        "model": "gpt-6.2-sol",
        "effort": "medium",
        "max_output_tokens": 4096,
        "budget_usd": 1,
        "budget_eur": 1,
        "eur_per_usd": 1.1,
        "overhead_factor": 1.25,
        "prices_valid_until": today.isoformat(),
        **options,
    }
