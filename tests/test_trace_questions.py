"""Reconstruct the synthetic trace study from the actual prompts, without model inputs."""

import json
import random
import re
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product

from quiblet.screen_protocol import public_splits
from tools import trace_questions as q

_CATEGORIES = dict(
    AttributeError="null_attribute",
    KeyError="missing_key",
    TypeError="type_mismatch",
    IndexError="bad_index",
    ValueError="bad_value",
    ImportError="import_error",
    ZeroDivisionError="arithmetic",
)
_ROOTS = ("/home/user/project/", "/workspace/app/")
_FRAME = re.compile(r'^  File "([^"]+)", line (\d+), in (\w+)\n    (.+)$', re.MULTILINE)


def _parts(rows):
    rendered = []
    for row in rows:
        family = "trace/" + row["family"]
        draw = sha256(("quiblet-dev-v1/" + family).encode()).digest()
        split = "development" if int.from_bytes(draw[:4], "big") % 3 == 0 else "heldout"
        rendered.append(dict(row, family=family, split=split))
    assignments = public_splits(rendered)
    groups = defaultdict(list)
    for row in rendered:
        groups[assignments.get(row["family"], "heldout")].append(row)
    assert set(groups) == {"fit", "verify", "heldout"}
    return groups


def _location(row):
    instruction, prefix, trace = row["prompt"].split("\n\n")
    assert "deepest frame" in instruction and "project-relative" in instruction
    root = prefix.removeprefix("Project root prefix: ")
    assert root in _ROOTS and trace.startswith("Traceback (most recent call last):\n")
    exception = trace.splitlines()[-1].split(":")[0]
    frames = _FRAME.findall(trace)
    own = [(path.removeprefix(root), int(n)) for path, n, _, _ in frames if path.startswith(root)]
    trailing = len(frames) - len(own)
    assert len(own) in (2, 3) and trailing in (1, 2)
    assert len(trace.splitlines()) == 2 + 2 * len(frames)
    for i, (path, number, function, code) in enumerate(frames):
        if i < len(own):
            assert (path, int(number)) == (root + own[i][0], own[i][1])
            assert path.endswith(f"/{function}.py") and code == f"return {frames[i + 1][2]}(payload)"
        else:
            assert path.startswith("/usr/lib/python3.12/")
    path, line = own[-1]
    assert row["expected"] == dict(path=path, line=line, category=_CATEGORIES[exception])
    source = row["source"]
    assert (source["root"], source["depth"], source["trailing"], source["group"]) == (
        root,
        len(own),
        trailing,
        exception,
    )
    return own


def test_fresh_traces_and_copy_types_across_all_splits():
    panels = q.panels()
    assert panels == q.panels() and set(panels) == {"public", "independent"}
    rows = panels["public"] + panels["independent"]
    for key in ("family", "id", "prompt"):
        assert len({r[key] for r in rows}) == len(rows) == 1440
    assert all(r["id"] == "item-" + r["family"] for r in rows)
    projects, paths, lines = set(), set(), set()
    for panel in panels.values():
        combinations = Counter()
        for part, group in _parts(panel).items():
            size = 28 if part == "heldout" else 70
            assert Counter(r["task"] for r in group) == dict(
                locate=size, quote=size, numeric=size, arithmetic=24 if part == "heldout" else 96
            )
            classes = Counter()
            factors = defaultdict(Counter)
            for row in group:
                task, source, answer = row["task"], row["source"], row["expected"]
                if task == "arithmetic":
                    continue
                exc = source["group"]
                classes[task, exc] += 1
                if task == "locate":
                    files = _location(row)
                    for field in ("root", "depth", "trailing"):
                        factors[exc, field][source[field]] += 1
                    if part != "heldout":
                        combinations[exc, source["root"], len(files)] += 1
                else:
                    instruction, payload = row["prompt"].splitlines()
                    assert "including quoted numbers" in instruction
                    assert json.loads(payload) == answer and answer["category"] == _CATEGORIES[exc]
                    assert type(answer["line"]) is (str if task == "quote" else int)
                    files = [(answer["path"], int(answer["line"]))]
                assert source["row"] == files[-1][0] and source["project"] not in projects
                projects.add(source["project"])
                for path, line in files:
                    assert path.startswith(source["project"] + "/") and path not in paths
                    assert 1000 <= line < 3000 and line not in lines
                    paths.add(path)
                    lines.add(line)
            assert classes == dict.fromkeys(product(("locate", "quote", "numeric"), _CATEGORIES), size // 7)
            for exc in _CATEGORIES:
                for field in ("root", "depth", "trailing"):
                    assert sorted(factors[exc, field].values()) == [size // 14] * 2
        assert combinations == dict.fromkeys(product(_CATEGORIES, _ROOTS, (2, 3)), 5)
    assert len(projects) == 1008 and len(lines) == len(paths) == 1512
    assert projects.isdisjoint(
        "scipy sklearn setuptools huggingface_hub atlas orion falcon picklebox "
        "monsoon zenith saturn garnet".split()
    )
    assert lines.isdisjoint({1096, 1193, 1252, 1282, 1335, 1375, 1408, 1930, 1982, 2026, 2152, 2669})


def test_arithmetic_has_no_prior_pairs_or_shared_first_operands_between_partitions():
    # Replay the discovery sampling without opening its artifacts.
    pool = list(product(range(10, 49), range(2, 10)))
    random.Random(301219).shuffle(pool)
    excluded = {a for a, _ in pool[-48:]} | {11, 12, 13, 31}
    pairs, owners = set(), {}
    for name, panel in q.panels().items():
        for part, group in _parts(panel).items():
            operations, rights = Counter(), Counter()
            for row in group:
                if row["task"] != "arithmetic":
                    continue
                match = re.fullmatch(
                    r"What is (\d{2}) ([+-]) ([2-9])\? Reply with only the result or the "
                    r"completed equation\.",
                    row["prompt"],
                )
                a, op, b = int(match[1]), match[2], int(match[3])
                assert row["expected"] == dict(a=a, b=b, op=op)
                assert row["source"]["group"] == ("add" if op == "+" else "subtract")
                assert a not in excluded and owners.setdefault(a, (name, part)) == (name, part)
                assert (a, b) not in pairs
                pairs.add((a, b))
                operations[op] += 1
                rights[b] += 1
            assert operations == dict.fromkeys("+-", 12 if part == "heldout" else 48)
            assert rights == dict.fromkeys(range(2, 10), 3 if part == "heldout" else 12)
    assert len(pairs) == 432 and len(owners) == 54


def test_table_supplement_skips_order_rows_and_stays_disjoint(monkeypatch):
    from tools import trace_case as study

    def fake_tables():
        for i in range(1100):
            yield dict(
                task="lookup",
                prompt=f"Table {i}? Return a JSON object with the key",
                expected={"value": i},
                source=dict(position=i % 4, page_id=i),
            )

    monkeypatch.setattr(study.order_tables, "rows", fake_tables)
    seen = set()
    for rows in study.panels().values():
        parts = _parts(rows)
        for part, group in parts.items():
            sizes = study.RESERVE if part == "heldout" else study.SIZES
            assert Counter(row["task"] for row in group) == {
                k: v if part == "heldout" else v // 2 for k, v in sizes.items()
            }
            for row in group:
                if row["task"] != "lookup":
                    continue
                page = row["source"]["page_id"]
                assert page >= 608 and page not in seen
                assert row["expected"] == {"value": page}
                assert (
                    row["prompt"]
                    == f'Table {page}? Return only JSON with the key "value" and an integer value.'
                )
                seen.add(page)
    assert seen == set(range(608, 1056))
