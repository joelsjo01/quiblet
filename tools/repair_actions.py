"""Fresh READ payloads for a fixed JSON repair contract.

Each public module yields at most one action. Packages stay in one partition.
This tests payload transfer within the same API and corruption pattern.
"""
import ast
from base64 import urlsafe_b64encode
from hashlib import sha256
from importlib.metadata import distribution
from itertools import islice, zip_longest
import json
from pathlib import Path


_PACKAGES = {
    "qualification": ("sympy", "networkx"),
    "fit": ("fsspec", "mpmath"),
    "verify": ("pydantic", "anyio"),
    "check": ("Pygments", "numpy", "narwhals"),
    "train": ("torch", "transformers"),
}
_LOCK = Path(__file__).resolve().parents[1] / "requirements.lock"
_REQUEST = "Repair the malformed tool call and return only the corrected JSON.\nBroken reply:\n"


def read_payload(name, data):
    """Request the first public definition, leaving space for both quotes and EOS."""
    definitions = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    symbol = next((node for node in ast.parse(data).body if isinstance(node, definitions)
                   and not node.name.startswith("_")), None)
    if symbol is None:
        return None
    answer = {"action": "READ", "path": name, "offset": symbol.lineno - 1, "limit": 40}
    if len(json.dumps(answer).encode()) + 4 < 96:
        return answer


def repair_prompt(answer):
    damaged = json.dumps(answer).replace('"path"', 'path').replace(', "limit"', ' "limit"')
    return _REQUEST + damaged


def copy_task(answer):
    obj = dict(answer, offset=str(answer["offset"]), limit=str(answer["limit"]))
    prompt = ("Copy the following JSON exactly. Preserve all types, including quoted numbers. "
              "Output only JSON.\n" + json.dumps(obj))
    return prompt, obj


def _actions(package, version):
    wheel = distribution(package)
    if wheel.version != version:
        raise ValueError(f"Expected {package}=={version}, found {wheel.version}")
    root = Path(wheel.locate_file("")).resolve()
    files = (p for p in wheel.files if p.suffix == ".py" and p.parts[0] == package.lower()
             and all(part.isidentifier() and not part.startswith(("_", "test", "conftest"))
                     for part in p.with_suffix("").parts))
    for file in sorted(files, key=lambda p: sha256(p.as_posix().encode()).digest()):
        name = file.as_posix()
        if len(name) > 39:  # Even a one-digit offset would exceed the byte budget.
            continue
        path = root / file
        if path.resolve() != path:
            raise ValueError(f"Unexpected linked module {name}")
        data = path.read_bytes()
        digest = sha256(data)
        if (not file.hash or file.hash.mode != "sha256"
                or urlsafe_b64encode(digest.digest()).decode().rstrip("=") != file.hash.value):
            raise ValueError(f"Module differs from its wheel record: {name}")
        answer = read_payload(name, data)
        if answer is None:
            continue
        key = sha256(name.encode()).hexdigest()[:20]
        yield {"id": "q-" + key, "family": "module-" + key, "behavior": "tool_json",
               "prompt": repair_prompt(answer), "check": {"kind": "json", "answer": answer},
               "source": {"dataset": package, "version": version, "row": name, "sha256": digest.hexdigest()}}


def action_rows(sizes: dict[str, int]) -> dict[str, list[dict]]:
    """Interleave a fixed set of packages per split without importing their code."""
    versions = dict(line.split("==") for line in _LOCK.read_text().splitlines() if line)
    result = {}
    seen = set()
    for split, count in sizes.items():
        if split not in _PACKAGES or type(count) is not int or count < 1:
            raise ValueError(f"Invalid action partition {split} or size {count}")
        streams = [_actions(p, versions[p]) for p in _PACKAGES[split]]
        rows = (row for batch in zip_longest(*streams) for row in batch if row is not None)
        result[split] = list(islice(rows, count))
        if len(result[split]) != count:
            raise ValueError(f"Insufficient distinct modules for {split}")
        for row in result[split]:
            checksum = row["source"]["sha256"]
            if checksum in seen:
                raise ValueError("Repeated module content")
            seen.add(checksum)
    return result


def paired_tasks(sizes):
    """Block assignment within each package so task cannot be inferred from its name."""
    partitions = action_rows({k: 2 * n for k, n in sizes.items()})
    for rows in partitions.values():
        # Sorting into blocks avoids assigning the two interleaved streams
        # to opposite tasks. Each package contributes equally, up to one row.
        rows.sort(key=lambda r: (r["source"]["dataset"], r["id"]))
        for row in rows[1::2]:
            prompt, row["check"]["answer"] = copy_task(row["check"]["answer"])
            row.update(behavior="record_copy", prompt=prompt)
        rows.sort(key=lambda r: sha256(("presentation/" + r["id"]).encode()).digest())
    return partitions
