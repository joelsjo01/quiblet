"""Article-disjoint year questions from the DPR Natural Questions training passages.

Natural Questions by Kwiatkowski et al. uses Wikipedia passages. Keep the
article URL and question ID for provenance. Only the response instruction is new.
https://github.com/google-research-datasets/natural-questions
https://github.com/facebookresearch/ParlAI/blob/main/parlai/tasks/natural_questions/build_open.py
"""

import gzip
import hashlib
import html
import json
import re
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from tools import fetch_specialization as fetch, reading_guard, table_guard

NQ_URL = "https://dl.fbaipublicfiles.com/dpr/data/nq_gold_info/nq-train_gold_info.json.gz"
NQ_BYTES = 43_766_073
NQ_SHA256 = "b1a42d917a288ab330ee1ae4387efccbf6abba74d0da14e14a5ac38ff72d9ec8"
NQ = {"bytes": NQ_BYTES, "sha256": NQ_SHA256}
PILOT_SIZE = 128


def _key(value):
    return hashlib.sha256(("quiblet-nq-year-v1/" + value).encode()).hexdigest()


def _title(text):
    return reading_guard.normalize_title(html.unescape(text))


def rows(path: Path, squad: Path, wiki: Path):
    """Reserve the first PILOT_SIZE items for discovery, then partition once."""
    path, squad = Path(path), Path(squad)
    fetch._verify(path, NQ)
    fetch._verify(squad, fetch.SQUAD)
    excluded = set(reading_guard._PILOT)
    excluded.update(_title(doc["title"]) for doc in json.loads(squad.read_bytes())["data"])
    excluded.update(_title(t["page_title"]) for t in table_guard._tables(wiki) if t.get("page_title"))
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        passages = json.load(stream)["data"]
    articles, ids = {}, set()
    for row in passages:
        key = str(row["example_id"])
        if key in ids:
            raise ValueError("Duplicate Natural Questions example ID")
        ids.add(key)
        context, question, answers = row["context"], row["question"], row["short_answers"]
        if len(context) >= 1281 or len(answers) != 1:
            continue
        year = answers[0]
        years = set(reading_guard._YEAR.findall(context))
        if (
            len(years) < 2
            or year not in years
            or context.count(year) != 1
            or year in question
            or not re.search(r"\b(year|when|date)\b", question, re.I)
        ):
            continue
        title = _title(row["title"])
        url = urlsplit(html.unescape(row["doc_url"]))
        names = parse_qs(url.query).get("title", [])
        if (
            not title
            or title in excluded
            or url.hostname != "en.wikipedia.org"
            or len(names) != 1
            or _title(names[0]) != title
        ):
            continue
        if title not in articles or _key(key) < _key(str(articles[title]["example_id"])):
            articles[title] = row

    questions, contexts = set(), set()
    for title in sorted(articles, key=_key):
        row = articles[title]
        question, context = row["question"].rstrip("?"), row["context"]
        qid, cid = (" ".join(s.casefold().split()) for s in (question, context))
        if qid in questions or cid in contexts:
            raise ValueError("Repeated Natural Questions question or passage across articles")
        questions.add(qid)
        contexts.add(cid)
        yield {
            "task": "year",
            "prompt": context + "\n" + question + "? Reply with only the four-digit year.",
            "expected": int(row["short_answers"][0]),
            "source": {
                "dataset": "dpr-nq/train",
                "row": title,
                "question_id": str(row["example_id"]),
                "doc_url": row["doc_url"],
            },
        }
