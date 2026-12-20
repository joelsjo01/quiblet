"""SQuAD source identity and article exclusions shared by the reading tasks."""

import re
import unicodedata
from urllib.parse import unquote

SQUAD_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json"
SQUAD_SHA256 = "3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955"

# Exclude entire articles used by the 16-question discovery probe, including
# other paragraphs, questions and differently encoded spellings of each title.
_PILOT = {
    "university of notre dame",
    "beyoncé",
    "montana",
    "genocide",
    "antibiotics",
    "frédéric chopin",
    "sino-tibetan relations during the ming dynasty",
    "ipod",
    "the legend of zelda: twilight princess",
    "spectre (2015 film)",
    "2008 sichuan earthquake",
    "new york city",
    "to kill a mockingbird",
    "solar energy",
    "tajikistan",
    "anthropology",
}
_YEAR = re.compile(r"(?<!\d)(?:1[0-9]{3}|20[01][0-9])(?!\d)")


def normalize_title(raw: str) -> str:
    """Canonical identity for a Wikipedia article, shared across data sources."""
    title = unicodedata.normalize("NFC", unquote(raw).replace("_", " "))
    return " ".join(title.casefold().split())
