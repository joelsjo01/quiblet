"""Synthetic training passages for article identity and eligibility checks."""

import gzip
import hashlib
import io
import json
import tarfile
from urllib.parse import quote

import pytest

from tools import nq_guard as guard


def _article(n, title=None, **kw):
    title = title or f"Club {n}"
    url = f"https://en.wikipedia.org//w/index.php?title={quote(title.replace(' ', '_'))}&amp;oldid=123"
    row = dict(
        example_id=n,
        title=title,
        doc_url=url,
        short_answers=["1960"],
        question=f"When was club {n} founded?",
        context=f"Club {n} opened in 1960 and shut in 1990.",
    )
    return {**row, **kw}


def _pin(tmp_path, monkeypatch, articles):
    path = tmp_path / "training.json.gz"
    path.write_bytes(gzip.compress(json.dumps({"data": articles}).encode()))
    squad = tmp_path / "squad.json"
    squad.write_text(json.dumps({"data": [{"title": "Blocked_Squad"}]}))
    wiki = tmp_path / "wiki.tar.bz2"
    tables = b'{"page_title": "blocked%20table"}\n{"id": "untitled"}\n'
    with tarfile.open(wiki, "w:bz2") as stream:
        info = tarfile.TarInfo("data/train.tables.jsonl")
        info.size = len(tables)
        stream.addfile(info, io.BytesIO(tables))
    for file, module, name in ((path, guard, "NQ"), (squad, guard.fetch, "SQUAD")):
        monkeypatch.setattr(
            module,
            name,
            {"bytes": file.stat().st_size, "sha256": hashlib.sha256(file.read_bytes()).hexdigest()},
        )
    monkeypatch.setattr(guard.table_guard, "WIKISQL_SHA256", hashlib.sha256(wiki.read_bytes()).hexdigest())
    return path, squad, wiki


def test_article_selection_is_order_independent_and_disjoint(tmp_path, monkeypatch):
    data = [
        _article(-4, "Clüb Name"),
        _article(9, "CLÜB_name"),
        _article(2),
        _article(3, "Blocked Squad"),
        _article(4, "BLOCKED TABLE"),
        _article(5, "New York City"),
        _article(6, doc_url=_article(2)["doc_url"]),
        _article(8, doc_url="https://elsewhere/?title=Club_8"),
    ]
    rows = list(guard.rows(*_pin(tmp_path, monkeypatch, data)))
    assert rows == list(guard.rows(*_pin(tmp_path, monkeypatch, data[::-1])))
    assert len(rows) == 2 and {r["source"]["row"] for r in rows} == {"clüb name", "club 2"}
    for row in rows:
        source = row["source"]
        original = next(r for r in data if str(r["example_id"]) == source["question_id"])
        assert row["task"] == "year" and row["expected"] == 1960
        assert (
            row["prompt"]
            == original["context"] + "\n" + original["question"] + " Reply with only the four-digit year."
        )
        assert source["doc_url"] == original["doc_url"] and source["dataset"] == "dpr-nq/train"


@pytest.mark.parametrize(
    "changes",
    [
        dict(short_answers=[]),
        dict(short_answers=["1960", "1990"]),
        dict(short_answers=["1970"]),
        dict(question="What was opened in 1990?"),
        dict(question="What year after 1960?"),
        dict(context="1960 only"),
        dict(context="1960, 1990 and 1960"),
        dict(context="1960 21990"),
        dict(context="1960 1990".ljust(1281)),
        dict(doc_url="https://en.wikipedia.org/?title=Club_1&title=X"),
    ],
)
def test_reject_ambiguous_or_uninformative_passages(tmp_path, monkeypatch, changes):
    assert not list(guard.rows(*_pin(tmp_path, monkeypatch, [_article(1, **changes)])))


def test_exact_context_limit_and_pilot_position(tmp_path, monkeypatch):
    data = [
        _article(i, context=f"Club {i} opened in 1960 and shut in 1990.".ljust(1280))
        for i in range(guard.PILOT_SIZE + 1)
    ]
    rows = list(guard.rows(*_pin(tmp_path, monkeypatch, data)))
    titles = [r["source"]["row"] for r in rows]
    assert titles == sorted((r["title"].lower() for r in data), key=guard._key)
    assert len(rows[guard.PILOT_SIZE :]) == 1


@pytest.mark.parametrize("field", ["question", "context", "example_id"])
def test_reject_duplicate_sources_across_articles(tmp_path, monkeypatch, field):
    rows = [_article(1), _article(2)]
    rows[1][field] = rows[0][field]
    with pytest.raises(ValueError, match=r"Duplicate|Repeated"):
        list(guard.rows(*_pin(tmp_path, monkeypatch, rows)))


@pytest.mark.parametrize("index", [0, 1, 2])
def test_every_source_is_pinned(tmp_path, monkeypatch, index):
    files = _pin(tmp_path, monkeypatch, [_article(1)])
    files[index].write_bytes(b"changed")
    with pytest.raises(ValueError, match="pinned"):
        list(guard.rows(*files))
