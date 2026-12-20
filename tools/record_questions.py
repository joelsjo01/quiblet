"""Fresh READ prompts from pinned wheels, paired with Natural Questions year lookups."""

import json
import random
import re
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import islice
from pathlib import Path
from zipfile import ZipFile

from quiblet.cases import read_json
from tools import (
    fetch_specialization as fetch,
    nq_guard,
    path_questions as paths,
    reading_guard,
    repair_actions,
)

PINS = paths.PINS.with_name("smollm2_records.json")
NQ = paths.BENCH / "nq-train_gold_info.json.gz"
SEED = 2026121803
PACK = "records"
GAIN = "repair"
COPY_LOSS = 0
YEAR_FLOOR = 0.65
MAX_TOKENS = 96
SIZES = {"repair": 128, "copy": 128, "year": 300}
RESERVE = {"repair": 32, "copy": 32, "year": 8}
PILOT = "2f48824aa7b29fb95ce8bc05bb92c644f201fb89099b7f9fc886d95e90420b99"
_FOUR_DIGITS = re.compile(r"(?<!\d)[0-9]{4}(?!\d)")


def models():
    return paths.models(manifest=fetch.MANIFEST)


def retrieve():
    paths.retrieve(
        models_manifest=fetch.MANIFEST, wheels_manifest=PINS, extra=[(NQ, nq_guard.NQ_URL, nq_guard.NQ)]
    )


def _modules(package, pin):
    path = paths.wheel_path(pin)
    fetch._verify(path, pin)
    # Parse definitions in memory. Never unpack, install or import the packages.
    with ZipFile(path) as wheel:
        names = wheel.namelist()
        if len(set(names)) != len(names):
            raise ValueError("Duplicate wheel entry")
        for name in sorted(names, key=lambda n: sha256(n.encode()).digest()):
            file = Path(name)
            if (
                file.suffix != ".py"
                or len(name) > 39
                or name != file.as_posix()
                or file.parts[0] != package
                or wheel.getinfo(name).file_size > 1_000_000
                or any(
                    not p.isidentifier() or p.startswith(("_", "test", "conftest"))
                    for p in file.with_suffix("").parts
                )
            ):
                continue
            data = wheel.read(name)
            if obj := repair_actions.read_payload(name, data):
                yield (
                    obj,
                    dict(package=package, version=pin["version"], row=name, sha256=sha256(data).hexdigest()),
                )


def _records():
    excluded = set(read_json(paths.PINS)["wheels"])
    excluded.update(repair_actions.EXPOSED_PACKAGES)
    excluded.update(
        "joblib tqdm dask sphinx plotnine flask click rich httpx jinja2 scipy sklearn "
        "setuptools huggingface_hub".split()
    )
    excluded = {p.casefold().replace("-", "_") for p in excluded}
    groups, used = defaultdict(list), set()
    for package, pin in sorted(read_json(PINS)["wheels"].items()):
        if not package.isidentifier() or package.casefold() in excluded:
            raise ValueError("Invalid or previously used package")
        count = pin["per_task"]
        pairs = list(islice(_modules(package, pin), count * 2))
        if not count or len(pairs) != count * 2:
            raise ValueError(f"Insufficient eligible modules for {package}")
        for i, (obj, source) in enumerate(pairs):
            if source["sha256"] in used:
                raise ValueError("Module content reused")
            used.add(source["sha256"])
            if i % 2:
                prompt, target = repair_actions.copy_task(obj)
            else:
                prompt, target = repair_actions.repair_prompt(obj), obj
            groups[pin["panel"], pin["split"]].append(
                dict(task="copy" if i % 2 else GAIN, prompt=prompt, expected=target, source=source)
            )
    return groups


def _years():
    stream = iter(nq_guard.rows(NQ, paths.SQUAD, paths.WIKI))
    pilot = [r["source"]["question_id"] for r in islice(stream, nq_guard.PILOT_SIZE)]
    if sha256(json.dumps(pilot).encode()).hexdigest() != PILOT:
        raise ValueError("Natural Questions pilot changed")
    by_position = ([], [])
    for row in stream:
        context, question = row["prompt"].rsplit("\n", 1)
        years = reading_guard._YEAR.findall(context)
        if len(years) == 2 and years == _FOUR_DIGITS.findall(context) and not _FOUR_DIGITS.search(question):
            pos = years.index(str(row["expected"]))
            row["source"]["position"] = pos
            by_position[pos].append(row)
    return by_position


def panels():
    catalog = {"public": [], "independent": []}
    buckets = _records()
    years = _years()
    rng = random.Random(SEED)
    for panel, rows in catalog.items():
        for split, sizes, counts in (("development", SIZES, (190, 110)), ("heldout", RESERVE, (5, 3))):
            group = buckets.pop((panel, split))
            for pool, n in zip(years, counts, strict=True):
                if len(pool) < n:
                    raise ValueError("Insufficient independent reading articles")
                group.extend(pool.pop() for _ in range(n))
            if Counter(r["task"] for r in group) != sizes:
                raise ValueError("Unexpected panel size")
            rng.shuffle(group)
            slots = paths._slots(panel, split, pack=PACK, seed=SEED)
            rows.extend(dict(r, family=k, id="item-" + k) for r, k in zip(group, slots, strict=False))
        rng.shuffle(rows)
    all_rows = catalog["public"] + catalog["independent"]
    if buckets or any(len({r[k] for r in all_rows}) != len(all_rows) for k in ("id", "family", "prompt")):
        raise ValueError("Repeated question or unknown partition")
    return catalog
