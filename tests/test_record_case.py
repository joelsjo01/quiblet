"""Integrity checks for the follow-up on new READ payloads and article families."""

import hashlib
import json
from collections import Counter
from zipfile import ZipFile

import pytest

from quiblet.cases import digest, read_json
from tools import grade_records, record_case as study, record_questions as q


def test_pinned_source_is_parsed_without_import(tmp_path, monkeypatch):
    wheel = tmp_path / "source.whl"
    monkeypatch.setattr(q.paths, "wheel_path", lambda pin: wheel)
    source = b"raise RuntimeError('never import')\ndef _hidden(): pass\nclass View: pass"
    with ZipFile(wheel, "w") as archive:
        for name in (
            "pkg/index.py",
            "pkg/../other.py",
            "pkg/_private.py",
            "pkg/test_a.py",
            "extra.py",
            "pkg//other.py",
            "pkg/./dup.py",
            "another/code.py",
        ):
            archive.writestr(name, source)
        archive.writestr("pkg/no.py", b"def _hidden(): pass")
    pin = dict(version="1", bytes=wheel.stat().st_size, sha256=digest(wheel))
    ((obj, meta),) = q._modules("pkg", pin)
    assert obj == {"action": "READ", "path": "pkg/index.py", "offset": 2, "limit": 40}
    assert meta["sha256"] == hashlib.sha256(source).hexdigest()
    with pytest.raises(ValueError):
        list(q._modules("pkg", dict(pin, sha256="wrong")))


def test_disjoint_packages_sources_and_positions(monkeypatch):
    def modules(package, pin):
        for i in range(2 * pin["per_task"]):
            name = f"{package}/module{i}.py"
            yield (
                dict(path=name, action="READ", offset=i, limit=40),
                dict(package=package, row=name, sha256=hashlib.sha256(name.encode()).hexdigest()),
            )

    def years():
        return tuple(
            [
                dict(task="year", expected=1990, prompt=f"year {i}-{p}", source=dict(position=p))
                for i in range(n)
            ]
            for p, n in enumerate((400, 232))
        )

    monkeypatch.setattr(q, "_modules", modules)
    monkeypatch.setattr(q, "_years", years)
    catalog = q.panels()
    assert catalog == q.panels()
    names, packages = set(), {}
    for panel, rows in catalog.items():
        counts, positions, types = Counter(), Counter(), Counter()
        for row in rows:
            lottery = hashlib.sha256(("quiblet-dev-v1/records/" + row["family"]).encode()).digest()
            active = int.from_bytes(lottery[:4], "big") % 3 == 0
            task = row["task"]
            counts[active, task] += 1
            if task == "year":
                positions[active, row["source"]["position"]] += 1
                continue
            package = row["source"]["package"]
            assert packages.setdefault(package, (panel, active)) == (panel, active)
            types[package, task] += 1
            obj = row["expected"]
            assert obj["path"] not in names
            names.add(obj["path"])
            last = row["prompt"].splitlines()[-1]
            assert grade_records.grade(obj, last)["correct"] == (task == "copy")
            assert isinstance(obj["offset"], str) == isinstance(obj["limit"], str) == (task == "copy")
            if task == "repair":
                assert json.loads(last.replace("path:", '"path":').replace(' "limit"', ', "limit"')) == obj
        for active, sizes in [(True, q.SIZES), (False, q.RESERVE)]:
            assert {k: counts[active, k] for k in sizes} == sizes
            for p in (0, 1):
                assert positions[active, p] < sizes["year"] * q.YEAR_FLOOR
        assert all(types[k, "copy"] == types[k, "repair"] for k, _ in types)
    assert len(packages) == len(read_json(q.PINS)["wheels"])


def test_prior_sources_and_duplicate_content_blocked(monkeypatch):
    monkeypatch.setattr(
        q, "read_json", lambda p: {"wheels": {"torch": {}}} if p == q.PINS else {"wheels": {}}
    )
    with pytest.raises(ValueError, match="previously used"):
        q._records()
    pin = dict(per_task=1, panel="public", split="development")
    monkeypatch.setattr(
        q, "read_json", lambda p: {"wheels": {"unit": pin}} if p == q.PINS else {"wheels": {}}
    )
    monkeypatch.setattr(q, "_modules", lambda *a: [({"path": "x"}, {"sha256": "abc"})] * 2)
    with pytest.raises(ValueError, match="reused"):
        q._records()


def test_exclude_pilot_titles_and_multiple_distractors(monkeypatch):
    def row(i, text):
        return dict(prompt=text + "\nWhen?", expected=1990, source={"question_id": str(i)})

    data = [row(i, text) for i, text in enumerate(["1980 1990", "1990 1982", "1970 1990", "1990 1986 1980"])]
    data.extend([row(4, "1990 2010 2021"), row(5, "1990 1980 9700"), row(6, "1990 1980")])
    data[-1]["prompt"] += " After 1980?"
    monkeypatch.setattr(q.nq_guard, "rows", lambda *a: data)
    monkeypatch.setattr(q.nq_guard, "PILOT_SIZE", 1)
    with pytest.raises(ValueError, match="pilot"):
        q._years()
    monkeypatch.setattr(q, "PILOT", hashlib.sha256(b'["0"]').hexdigest())
    first, second = q._years()
    assert first == [data[1]] and second == [data[2]]


def test_contract_keeps_zero_observed_copy_loss_and_reading_floor():
    behaviors = study.contract(q)["behaviors"]
    assert behaviors["copy"]["max_loss"] == 0
    assert behaviors["year"]["min_updated_accuracy"] == 0.65
    assert behaviors["year"]["max_loss"] == 0.15
    assert behaviors["repair"]["min_updated_accuracy"] == 0.70
