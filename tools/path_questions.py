"""Fresh path tasks from pinned public wheel filenames and a disjoint year lookup guard."""

import hashlib
import json
import keyword
import random
import re
from collections import Counter, defaultdict
from itertools import count, islice
from pathlib import Path
from zipfile import ZipFile

from quiblet.cases import read_json
from quiblet.supervision import fingerprint
from tools import fetch_specialization as fetch, reading_guard, table_guard

ROOT = Path(__file__).resolve().parents[1]
PINS = ROOT / "configs/smollm2_paths.json"
BENCH = ROOT / "data/cache/benchmarks"
MODELS = ROOT / "data/cache/targets"
WIKI = BENCH / "wiki.tar.bz2"
SQUAD = BENCH / "squad-train-v1.1.json"
SEED = 2026121802
PACK = "paths"
GAIN = "resolve"
COPY_LOSS = 0.15
YEAR_FLOOR = 0.60
MAX_TOKENS = 64
SIZES = {"resolve": 216, "copy": 216, "year": 300}
RESERVE = {"resolve": 48, "copy": 48, "year": 96}
YEAR_FIELDS = {
    "Year",
    "Season",
    "Founded",
    "First elected",
    "Date",
    "Established",
    "Built",
    "Year Joined",
    "Year built",
    "Opened",
    "Elected",
    "Election",
    "Since",
    "First Elected",
}
PILOT_YEARS = "f608c6e586e13d470a673c228811e31008fe9969b9557ddbd1da866eb0a96a58"


def wheel_path(pin):
    if not pin["url"].startswith("https://files.pythonhosted.org/") or not pin["url"].endswith(".whl"):
        raise ValueError("Expected a pinned PyPI wheel")
    return BENCH / "path-sources" / Path(pin["url"]).name


def models(*, download=False, manifest=PINS):
    pins = {"original": read_json(fetch.MANIFEST)["original"], "updated": read_json(manifest)["updated"]}
    result = {}
    for role, pin in pins.items():
        path = MODELS / pin["source"].split("/")[-1]
        fetch._checkpoint(path, pin, download=download)
        result[role] = str(path)
    return result


def retrieve(*, models_manifest=PINS, wheels_manifest=PINS, extra=()):
    models(download=True, manifest=models_manifest)
    assets = [
        (SQUAD, reading_guard.SQUAD_URL, fetch.SQUAD),
        (WIKI, table_guard.WIKISQL_URL, {"bytes": 26164664, "sha256": table_guard.WIKISQL_SHA256}),
        *extra,
    ]
    assets.extend((wheel_path(pin), pin["url"], pin) for pin in read_json(wheels_manifest)["wheels"].values())
    for path, url, pin in assets:
        fetch.fetch_file(path, url, pin)


def _paths(pin):
    path = wheel_path(pin)
    fetch._verify(path, pin)
    # Inspect central directory names only. Never extract, install or import these wheels.
    with ZipFile(path) as wheel:
        return sorted(
            {
                n
                for n in wheel.namelist()
                if len(n) <= 58
                and re.fullmatch(r"(?:[a-zA-Z]\w*/)+[a-zA-Z]\w*\.py", n, re.ASCII)
                and not any(keyword.iskeyword(segment) for segment in n[:-3].split("/"))
                and not any(k in n.lower() for k in ("test", "vendor", "extern", "migration", "example"))
            }
        )


def _tasks(package, files, pairs, rng):
    if len(files) < 7 * pairs or pairs % 6:
        raise ValueError(f"Need six-way balanced, distinct files for {package}")
    rng.shuffle(files)
    for i in range(pairs):
        choices = files[i * 7 : i * 7 + 6]
        path = choices[i % 6]
        mention = path[:-3].replace("/", ".")
        prompt = (
            'Resolve this Python import to its repository file. Return only JSON with the key "path".\n'
            f"Mention: {mention}\nCandidates:\n" + "\n".join("- " + name for name in choices)
        )
        yield dict(
            task="resolve",
            prompt=prompt,
            expected={"path": path},
            source=dict(package=package, files=choices),
        )
        copy = files[i * 7 + 6]
        obj = {"path": copy[:-3].replace("/", ".")}
        yield dict(
            task="copy",
            prompt="Copy this JSON exactly. Output only JSON.\n" + json.dumps(obj),
            expected=obj,
            source=dict(package=package, files=[copy]),
        )


def _years():
    # Keep both the mixed-integer pilot and the later year pilot out of every panel.
    remaining = islice(table_guard.rows(WIKI, SQUAD), 24, None)
    years = (
        r
        for r in remaining
        if all(1000 <= int(line.split(" | ")[1]) <= 2026 for line in r["prompt"].splitlines()[1:5])
    )
    pilot = [r["family"] for r in islice(years, 32)]
    if hashlib.sha256(json.dumps(pilot).encode()).hexdigest() != PILOT_YEARS:
        raise ValueError("Year pilot changed")
    by_position = defaultdict(list)
    for row in years:
        head, *cells, _ = row["prompt"].splitlines()
        if head.split(" | ")[1] not in YEAR_FIELDS:
            continue
        position = row["source"]["position"]
        label = cells[position].split(" | ")[0]
        question = f"Which year corresponds to {label}? Reply with only the four-digit year."
        by_position[position].append(
            dict(
                task="year",
                expected=row["expected"],
                source=row["source"],
                prompt="\n".join([head, *cells, question]),
            )
        )
    return by_position


def _slots(panel, split, *, pack=PACK, seed=SEED):
    """Allocate opaque catalog IDs for preassigned partitions, independent of questions."""
    for i in count():
        key = fingerprint(["path-slot", seed, panel, split, i])[:24]
        draw = hashlib.sha256(f"quiblet-dev-v1/{pack}/{key}".encode()).digest()
        if (int.from_bytes(draw[:4], "big") % 3 == 0) == (split == "development"):
            yield key


def panels():
    catalog = {"public": [], "independent": []}
    buckets = defaultdict(list)
    rng = random.Random(SEED)
    used = set()
    for package, pin in sorted(read_json(PINS)["wheels"].items()):
        if package.lower() in {
            "joblib",
            "sphinx",
            "plotnine",
            "dask",
            "flask",
            "click",
            "rich",
            "httpx",
            "jinja2",
        }:
            raise ValueError("Prior pilot or specialist source")
        bucket = buckets[pin["panel"], pin["split"]]
        for row in _tasks(package, _paths(pin), pin["per_task"], rng):
            names = row["source"]["files"]
            if used.intersection(names) or len(set(names)) != len(names):
                raise ValueError("Path reused across questions")
            used.update(names)
            bucket.append(row)
    years = _years()
    for panel, rows in catalog.items():
        for split, sizes in (("development", SIZES), ("heldout", RESERVE)):
            group = buckets.pop((panel, split))
            for position in range(4):
                if len(years[position]) < sizes["year"] // 4:
                    raise ValueError("Insufficient independent articles")
                group.extend(years[position].pop() for _ in range(sizes["year"] // 4))
            if Counter(r["task"] for r in group) != sizes:
                raise ValueError("Unexpected panel size")
            rng.shuffle(group)
            for row, key in zip(group, _slots(panel, split), strict=False):
                rows.append(dict(row, family=key, id="item-" + key))
        rng.shuffle(rows)
    all_rows = catalog["public"] + catalog["independent"]
    if buckets or any(len({r[k] for r in all_rows}) != len(all_rows) for k in ("id", "family", "prompt")):
        raise ValueError("Repeated question or unknown partition")
    return catalog
