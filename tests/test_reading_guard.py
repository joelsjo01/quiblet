import hashlib
import json

import pytest

from tools import reading_guard


def _article(title, year="1962", context="In 1962 the club moved. It closed in 1979.",
             question="When did the club move?"):
    answer = {"text": year, "answer_start": context.index(year)}
    qa = {"id": title, "question": question, "answers": [answer]}
    return {"title": title, "paragraphs": [{"context": context, "qas": [qa]}]}


def _pin(tmp_path, monkeypatch, docs):
    path = tmp_path / "train.json"
    data = json.dumps({"data": docs}).encode()
    path.write_bytes(data)
    monkeypatch.setattr(reading_guard, "SQUAD_SHA256", hashlib.sha256(data).hexdigest())
    return path


def test_fixed_article_and_question_selection(tmp_path, monkeypatch):
    docs = [_article("Beyonc%C3%A9"), _article("New_York_City"), _article("The_Club"),
            _article("THE   CLUB"), _article("Open_House", context="In 1962 it left. It closed in 1980.")]
    path = _pin(tmp_path, monkeypatch, docs)
    result = reading_guard.year_rows(path, {"fit": 1, "check": 1})
    rows = result["check"] + result["fit"]
    assert len({r["family"] for r in rows}) == len({r["id"] for r in rows}) == 2
    assert {r["source"]["row"] for r in rows} == {"the club", "open house"}
    club = next(r for r in rows if r["source"]["row"] == "the club")
    assert club["prompt"] == ("In 1962 the club moved. It closed in 1979.\n"
                              "When did the club move? Reply with only the four-digit year.")
    assert club["behavior"] == "year_reading"
    assert club["check"] == {"kind": "number", "answer": "1962"}
    path = _pin(tmp_path, monkeypatch, list(reversed(docs)))
    assert reading_guard.year_rows(path, {"check": 1, "fit": 1}) == result
    with pytest.raises(ValueError, match="Only 2"):
        reading_guard.year_rows(path, {"fit": 3})


def test_exclude_uninformative_or_unpinned_questions(tmp_path, monkeypatch):
    docs = [_article("sole", context="In 1962 there were 31978 visitors."),
            _article("repeated", context="1962, 1962 and 1983."),
            _article("leak", question="When did it move in 1962?"),
            _article("count", question="How many guests came?"),
            _article("overlong", context="1962 1999 " + "x" * 790),
            _article("mismatched")]
    docs[-1]["paragraphs"][0]["qas"][0]["answers"][0]["answer_start"] = 1
    path = _pin(tmp_path, monkeypatch, docs)
    with pytest.raises(ValueError, match="Only 0"):
        reading_guard.year_rows(path, {"fit": 1})
    for bad in (-1, True, 1.5):
        with pytest.raises(ValueError, match="integer"):
            reading_guard.year_rows(path, {"fit": bad})
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="pinned"):
        reading_guard.year_rows(path, {"fit": 1})
