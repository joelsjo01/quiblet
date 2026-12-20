"""Short numeric lookups projected from Wikipedia tables in WikiSQL train.

Zhong, Xiong and Socher, 2017, Salesforce Research. Repository and license:
https://github.com/salesforce/WikiSQL and https://github.com/salesforce/WikiSQL/blob/master/LICENSE
Only table cells come from WikiSQL. The four-row projection and question are local.
SQuAD v1.1 train supplies excluded Wikipedia titles only (see reading_guard).
"""

import hashlib
import json
import re
import tarfile
from pathlib import Path

from tools import reading_guard

WIKISQL_URL = "https://raw.githubusercontent.com/salesforce/WikiSQL/master/data.tar.bz2"
WIKISQL_SHA256 = "755c728ab188e364575705c8641f3fafd86fb089cb8b08e8c03f01832aae0881"

# Prior public WikiSQL JSON probes (evidence3 and evidence4). The leading
# component is the collection phase. A page may occur in both phases.
_PILOT_PAGES = frozenset(
    """
101196 101336 106367 1004033 1013129 1028356 1046071 1046454 1081459
10020178 10054296 10082596 10160447 10240125 10295819 10566855 10577579
10581768 10716893 11094950 11148572 11206787 11207040 11222744 11236195
11318462 11326124 11390711
""".split()
)
_HEADER = re.compile(r"[A-Za-z][A-Za-z ]{1,20}")
_LABEL = re.compile(r"[A-Za-z][A-Za-z ]{2,24}")
_INTEGER = re.compile(r"[1-9][0-9]{0,4}")


def _key(value):
    return hashlib.sha256(("quiblet-table-v1/" + value).encode()).hexdigest()[:24]


def _tables(path):
    with Path(path).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != WIKISQL_SHA256:
            raise ValueError("Expected the pinned WikiSQL archive")
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode="r|bz2") as archive:
            for item in archive:
                if item.name == "data/train.tables.jsonl" and item.isfile():
                    with archive.extractfile(item) as lines:
                        for line in lines:
                            yield json.loads(line)
                    return
    raise ValueError("Missing WikiSQL training tables")


def _projection(table):
    headers = [" ".join(s.split()) for s in table["header"]]
    columns = [i for i, h in enumerate(headers) if _HEADER.fullmatch(h)]
    for i in columns:
        if table["types"][i] != "text":
            continue
        for j in columns:
            if table["types"][j] != "real" or headers[i].casefold() == headers[j].casefold():
                continue
            labels, numbers, cells = set(), set(), []
            for row in table["rows"]:
                label, value = " ".join(str(row[i]).split()), str(row[j])
                if (
                    not _LABEL.fullmatch(label)
                    or not _INTEGER.fullmatch(value)
                    or label.casefold() in labels
                    or value in numbers
                ):
                    continue
                labels.add(label.casefold())
                numbers.add(value)
                cells.append((label, int(value)))
                if len(cells) == 4:
                    return headers[i], headers[j], cells


def rows(path: Path, squad: Path):
    """Yield one lookup per distinct page, cycling the target row every four items."""
    data = Path(squad).read_bytes()
    if hashlib.sha256(data).hexdigest() != reading_guard.SQUAD_SHA256:
        raise ValueError("Expected the pinned SQuAD training file")
    titles = {reading_guard.normalize_title(doc["title"]) for doc in json.loads(data)["data"]}
    candidates = []
    for table in _tables(path):
        _, page, _ = table["id"].split("-")
        title = reading_guard.normalize_title(table.get("page_title") or "")
        if page in _PILOT_PAGES:
            titles.add(title)
        elif title and title not in titles and (projection := _projection(table)):
            candidates.append((_key(table["id"]), page, title, table["id"], projection))

    pages, relations = set(), set()
    for _, page, title, table_id, (key, field, cells) in sorted(candidates):
        relation = tuple(sorted((label.casefold(), n) for label, n in cells))
        if title in titles or page in pages or relation in relations:
            continue
        position = len(pages) % 4
        titles.add(title)
        pages.add(page)
        relations.add(relation)
        label, number = cells[position]
        lines = [f"{key} | {field}", *(f"{name} | {value}" for name, value in cells)]
        lines.append(f'What is the {field} for "{label}"? Reply with only the integer.')
        yield {
            "family": _key("page/" + page),
            "prompt": "\n".join(lines),
            "expected": number,
            "source": {
                "dataset": "wikisql/train",
                "page_id": page,
                "table_id": table_id,
                "row": title,
                "position": position,
            },
        }
