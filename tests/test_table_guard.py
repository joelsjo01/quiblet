"""Use tiny local archives. No downloads or private evaluation fixtures."""

import hashlib
import io
import json
import tarfile
from collections import Counter

import pytest

from tools import table_guard as guard


def _table(page, *, title=None, phase=1, number=1, offset=0):
    return {
        "id": f"{phase}-{page}-{number}",
        "page_title": title or f"Event {page}",
        "header": ["Player", "Points"],
        "types": ["text", "real"],
        "rows": [[name, str(offset + i)] for i, name in enumerate(("Ann", "Bob", "Cam", "Dan"), 1)],
    }


def _pin(tmp_path, monkeypatch, tables, titles=(), *, omit_train=False):
    wiki, squad = tmp_path / "tables.tar.bz2", tmp_path / "squad.json"
    with tarfile.open(wiki, "w:bz2") as archive:
        contents = {"data/test.tables.jsonl": b"invalid", "data/train.jsonl": b"invalid"}
        if not omit_train:
            contents["data/train.tables.jsonl"] = b"".join(json.dumps(t).encode() + b"\n" for t in tables)
        for name, data in contents.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    squad.write_text(json.dumps({"data": [{"title": t} for t in titles]}))
    monkeypatch.setattr(guard, "WIKISQL_SHA256", hashlib.sha256(wiki.read_bytes()).hexdigest())
    monkeypatch.setattr(guard.reading_guard, "SQUAD_SHA256", hashlib.sha256(squad.read_bytes()).hexdigest())
    return wiki, squad


def test_positions_and_lookup_values_are_reproducible_after_excluding_pilot(tmp_path, monkeypatch):
    tables = [_table(i, offset=i * 4) for i in range(32)]
    rows = list(guard.rows(*_pin(tmp_path, monkeypatch, tables)))
    assert rows == list(guard.rows(*_pin(tmp_path, monkeypatch, reversed(tables))))
    assert len({r["family"] for r in rows}) == len({r["prompt"] for r in rows}) == len(rows) == 32
    assert Counter(r["source"]["position"] for r in rows[24:]) == dict.fromkeys(range(4), 2)
    for i, row in enumerate(rows):
        header, *cells, prompt = row["prompt"].splitlines()
        assert header == "Player | Points" and len(cells) == 4
        label, number = cells[i % 4].split(" | ")
        assert f'"{label}"' in prompt and row["expected"] == int(number)
        assert int(number) == int(row["source"]["page_id"]) * 4 + 1 + i % 4


def test_page_title_and_projected_relation_disjointness(tmp_path, monkeypatch):
    tables = [
        _table(1),
        _table(1, phase=2, offset=5),
        _table(1, number=2, offset=10),
        _table(2, title="Event_1", offset=15),
        _table(3, title="blocked%20title", offset=20),
        _table(4, title="Earlier_Pilot", offset=25),
        _table(101196, title="earlier pilot", offset=30),
        _table(101196, phase=2, offset=35),
        _table(5, offset=40),
        _table(6, offset=40),
        _table(7, offset=45),
    ]
    tables[-2]["rows"].reverse()
    del tables[-1]["page_title"]
    rows = list(guard.rows(*_pin(tmp_path, monkeypatch, tables, ["Blocked Title"])))
    assert len(rows) == 2
    assert sum(r["source"]["row"] == "event 1" for r in rows) == 1
    assert sum(r["source"]["page_id"] in {"5", "6"} for r in rows) == 1


@pytest.mark.parametrize(
    "change",
    [
        {"header": ["Player", "PLAYER"]},
        {"types": ["real", "text"]},
        {"header": ["Player | Team", "Score"]},
        *(
            {"rows": [["Ann", "1"], ["Bob", "2"], ["Cam", "3"], last]}
            for last in [["ann ", "4"], ["Dan", 1], ["Dan", "1.5"], ["Dan", "0004"], ["Dan", "100000"]]
        ),
    ],
)
def test_reject_short_ambiguous_or_malformed_tables(tmp_path, monkeypatch, change):
    assert not list(guard.rows(*_pin(tmp_path, monkeypatch, [{**_table(1), **change}])))


def test_both_pins_and_training_member_required(tmp_path, monkeypatch):
    for index in (0, 1):
        paths = _pin(tmp_path, monkeypatch, [_table(1)])
        paths[index].write_bytes(b"changed")
        with pytest.raises(ValueError, match="pinned"):
            list(guard.rows(*paths))
    with pytest.raises(ValueError, match="Missing WikiSQL"):
        list(guard.rows(*_pin(tmp_path, monkeypatch, [], omit_train=True)))
