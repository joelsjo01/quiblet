"""Build an article-disjoint reading guard from Rajpurkar et al., SQuAD v1.1.

Use the original training JSON from SQUAD_URL. The selected questions append
a short output instruction and retain the dataset's CC BY-SA 4.0 license.
Source: https://rajpurkar.github.io/SQuAD-explorer/
License: https://creativecommons.org/licenses/by-sa/4.0/
"""
import hashlib
import json
from pathlib import Path
import re
import unicodedata
from urllib.parse import unquote


SQUAD_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json"
SQUAD_SHA256 = "3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955"

# Exclude entire articles used by the 16-question discovery probe, including
# other paragraphs, questions and differently encoded spellings of each title.
_PILOT = {
    "university of notre dame", "beyoncé", "montana", "genocide", "antibiotics",
    "frédéric chopin", "sino-tibetan relations during the ming dynasty", "ipod",
    "the legend of zelda: twilight princess", "spectre (2015 film)",
    "2008 sichuan earthquake", "new york city", "to kill a mockingbird",
    "solar energy", "tajikistan", "anthropology",
}
_YEAR = re.compile(r"(?<!\d)(?:1[0-9]{3}|20[01][0-9])(?!\d)")


def normalize_title(raw: str) -> str:
    """Canonical identity for a Wikipedia article, shared across data sources."""
    title = unicodedata.normalize("NFC", unquote(raw).replace("_", " "))
    return " ".join(title.casefold().split())


def _key(value):
    return hashlib.sha256(("quiblet-year-v1/" + value).encode()).hexdigest()[:24]


def _candidates(doc, title):
    for paragraph in doc["paragraphs"]:
        context = paragraph["context"]
        years = set(_YEAR.findall(context))
        if len(context) >= 800 or len(years) < 2:
            continue
        for qa in paragraph["qas"]:
            question = qa["question"]
            answer = qa["answers"][0]
            year, start = answer["text"], answer["answer_start"]
            if (year not in years or context.count(year) != 1 or context[start:start + 4] != year
                    or year in question or not re.search(r"\b(year|when|date)\b", question, re.I)):
                continue
            yield {
                "id": _key("question/" + qa["id"]), "family": _key("article/" + title),
                "behavior": "year_reading",
                "prompt": context + "\n" + question + " Reply with only the four-digit year.",
                "check": {"kind": "number", "answer": year},
                "source": {"dataset": "squad-v1.1/train", "row": title, "question_id": qa["id"]},
            }


def year_rows(path: Path, sizes: dict[str, int]) -> dict[str, list[dict]]:
    """Sample one question per article by fixed hash, before evaluating any model."""
    if not sizes or any(type(n) is not int or n < 0 for n in sizes.values()):
        raise ValueError("Expected nonnegative integer partition sizes")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SQUAD_SHA256:
        raise ValueError("Expected the pinned SQuAD v1.1 training file")
    articles = {}
    for doc in json.loads(data)["data"]:
        title = normalize_title(doc["title"])
        if title in _PILOT:
            continue
        for row in _candidates(doc, title):
            if title not in articles or row["id"] < articles[title]["id"]:
                articles[title] = row
    if sum(sizes.values()) > len(articles):
        raise ValueError(f"Only {len(articles)} eligible SQuAD articles for the reading guard")
    rows = iter(sorted(articles.values(), key=lambda row: row["family"]))
    return {part: [next(rows) for _ in range(sizes[part])] for part in sorted(sizes)}
