"""Path case integrity without downloading models, archives or datasets."""

import hashlib
import json
import random
import zipfile
from collections import Counter
from pathlib import Path

import pytest

from quiblet.cases import digest
from tools import catalog_endpoints, grade_records, path_questions as questions, record_case as case


@pytest.mark.parametrize(
    "text,valid,correct",
    [
        (' {"path" : "a/b.py"}\n', True, True),
        (r'{"path":"a\/b.py"}', True, True),
        (r'{"path":"a/b.py","p\u0061th":"a/b.py"}', False, False),
        ('{"path":"a/b.py","extra":false}', False, False),
        ('{"path":null}', False, False),
        ('{"path":{"path":"a/b.py"}}', False, False),
        ('{"path":"./a/b.py"}', True, False),
        ('{"path":"a.b"}', True, False),
        ('{"path":"a/b.py"}\nExtra', False, False),
        ('["path","a/b.py"]', False, False),
        ('{"path":"A/b.py"}', True, False),
        ('{"path":42}', False, False),
    ],
)
def test_exact_path(text, valid, correct):
    assert grade_records.grade({"path": "a/b.py"}, text) == dict(valid=valid, correct=correct)


def test_year_requires_exact_ascii_digits():
    assert not grade_records.grade(1982, "1982.")["valid"]


def test_wheel_names_only_and_pin_check(tmp_path, monkeypatch):
    path = tmp_path / "package.whl"
    monkeypatch.setattr(questions, "wheel_path", lambda pin: path)
    names = [
        "pkg/foo.py",
        "pkg/dir/x.py",
        "../other.py",
        "pkg/_base.py",
        "pkg/test_a.py",
        "pkg/for.py",
        "pkg/in/name.py",
        "doc.txt",
    ]
    with zipfile.ZipFile(path, "w") as archive:
        for name in names:
            archive.writestr(name, "raise AssertionError()")
    pin = dict(sha256=digest(path), bytes=path.stat().st_size)
    assert questions._paths(pin) == sorted(names[:2])
    with pytest.raises(ValueError):
        questions._paths({**pin, "sha256": "wrong"})
    with pytest.raises(ValueError):
        list(questions._tasks("pkg", names[:2], 6, random.Random()))


def test_preassigned_panels_and_ground_truth(monkeypatch):
    def names(pin):
        prefix = pin["panel"] + "/" + pin["split"] + "/" + pin["version"].replace(".", "v")
        # Use the distinct wheel filename so even same-version packages differ.
        prefix += "/" + Path(pin["url"]).name.split("-")[0]
        return [f"{prefix}/module{i}.py" for i in range(7 * pin["per_task"])]

    def years():
        return {
            p: [
                dict(task="year", prompt=f"year {i}-{p}", expected=1999, source=dict(position=p))
                for i in range(198)
            ]
            for p in range(4)
        }

    monkeypatch.setattr(questions, "_paths", names)
    monkeypatch.setattr(questions, "_years", years)
    catalog = questions.panels()
    assert catalog == questions.panels()
    seen, groups = set(), {}
    for panel, rows in catalog.items():
        counts, positions, tables = Counter(), Counter(), Counter()
        for row in rows:
            key = "quiblet-dev-v1/paths/" + row["family"]
            dev = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 3 == 0
            task = row["task"]
            counts[dev, task] += 1
            if task == "year":
                tables[dev, row["source"]["position"]] += 1
                continue
            package = row["source"]["package"]
            assert groups.setdefault(package, (panel, dev)) == (panel, dev)
            files = row["source"]["files"]
            assert not seen.intersection(files)
            seen.update(files)
            if task == "resolve":
                _, mention, _, *options = row["prompt"].splitlines()
                expected = mention.removeprefix("Mention: ").replace(".", "/") + ".py"
                assert files == [s.removeprefix("- ") for s in options]
                assert row["expected"] == {"path": expected}
                positions[dev, files.index(expected)] += 1
            else:
                assert row["expected"] == json.loads(row["prompt"].splitlines()[1])
                assert row["expected"]["path"].replace(".", "/") + ".py" == files[0]
        for dev, sizes in [(True, questions.SIZES), (False, questions.RESERVE)]:
            assert {k: counts[dev, k] for k in sizes} == sizes
            assert all(tables[dev, i] == sizes["year"] // 4 for i in range(4))
            assert all(positions[dev, i] == sizes["resolve"] // 6 for i in range(6))


def test_endpoint_gate_includes_preservation_and_necessary_denominators(monkeypatch):
    def record(ok):
        return dict(grade=dict(valid=True, correct=ok), finish="stop")

    def pairs(broken):
        for task, count in questions.SIZES.items():
            for i in range(count):
                key = f"{task}-{i}"
                row = dict(id=key, family=key, task=task, source={"package": "test"})
                yield (
                    row,
                    record(task != "resolve"),
                    record(task != "copy" and not (task == "year" and broken)),
                )

    monkeypatch.setattr(catalog_endpoints, "records", lambda *args: pairs(False))
    assert case.qualify(None, None, questions)["status"] == "pass"
    monkeypatch.setattr(catalog_endpoints, "records", lambda *args: pairs(True))
    assert case.qualify(None, None, questions)["status"] == "fail"
    monkeypatch.setattr(catalog_endpoints, "records", lambda *args: list(pairs(False))[:-1])
    with pytest.raises(ValueError, match="family counts"):
        case.qualify(None, None, questions)
