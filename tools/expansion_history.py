"""Pool a verified collection with new studies without executing historical Python."""

import fcntl
import json
import tempfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from quiblet.cases import digest, read_json, verified_bytes, write_json
from quiblet.learning import cases
from quiblet.supervision import fingerprint
from quiblet.team_investigator import _sources
from tools import collection_history as history, expansion_lessons as lessons
from tools.lesson_export import ARMS
from tools.paired_sft.examples import verify_studies


def _rows(path, expected):
    return [json.loads(line) for line in verified_bytes(path, expected).splitlines()]


def _prior():
    """Reconstruct every teacher decision before reusing the pinned twelve-case pool."""
    folder = history.COLLECTION / "matched"
    report = json.loads(verified_bytes(folder / "summary.json", history.EXPORT))
    registry = read_json(folder.parent / "registry.json")
    if fingerprint(registry) != report["registry_sha256"]:
        raise ValueError("Changed prior registry")
    jobs = {}
    for arm in ARMS:
        path = folder / f"{arm}.jsonl"
        jobs[arm] = dict(items=_rows(path, report[arm]["sha256"]))
    verify_studies(report, registry, report["studies"], jobs)
    return folder, report


def _disjoint(entries):
    """Include the public and reserved input identities in the cross-study audit."""
    seen = set()
    for entry in entries.values():
        private, panel = cases._private(entry), read_json(entry["panel"])
        tokenizer = read_json(Path(private["bundle"]) / "case.json")["files"]["updated/tokenizer.json"]
        for directory in (private["screen"]["directory"], panel["screen"]):
            for keys in cases._screen_partitions(Path(directory), tokenizer).values():
                if not seen.isdisjoint(keys):
                    raise ValueError("Overlapping question inputs across screen partitions")
                seen.update(keys)


def _merge(registry, cohorts, output):
    """Pool only validated exports. Recompute the worker's global case weights."""
    hashes = {e["id"]: fingerprint(e) for e in registry["cases"] if e["split"] == "train"}
    audit = dict(registry_sha256=fingerprint(registry), studies={}, pairs={}, cohorts=[])
    for folder, report in cohorts:
        if (
            audit.setdefault("contract", report["contract"]) != report["contract"]
            or set(audit["studies"]).intersection(report["studies"])
            or set(audit["pairs"]).intersection(report["pairs"])
        ):
            raise ValueError("Repeated study, case or changed investigator configuration")
        audit["studies"].update(report["studies"])
        audit["pairs"].update(report["pairs"])
        if "cohorts" in report:
            audit["cohorts"].extend(report["cohorts"])
        else:
            audit["cohorts"].append(
                dict(
                    sources_sha256=fingerprint(_sources()),
                    studies=list(report["studies"]),
                    summary_sha256=digest(folder / "summary.json"),
                    targets_sha256=report["targets_sha256"],
                )
            )
    if {k: v["case_sha256"] for k, v in audit["pairs"].items()} != hashes:
        raise ValueError("Require one matched pair per registered training case")
    output.mkdir()
    for arm in ARMS:
        rows, receipts = [], []
        for folder, report in cohorts:
            path = folder / f"{arm}.jsonl"
            rows.extend(_rows(path, report[arm]["sha256"]))
            receipts.extend(report[arm]["lessons"])
        rows.sort(key=lambda r: (r["case"], r["turn"]))
        receipts.sort(key=lambda r: hashes[r["case"]])
        counts = Counter(r["case"] for r in rows)
        if (
            set(counts) != set(hashes.values())
            or len(receipts) != len(hashes)
            or counts != {hashes[r["case"]]: r["decisions"] for r in receipts}
        ):
            raise ValueError("Missing or repeated lesson rows")
        path = output / f"{arm}.jsonl"
        with path.open("x") as stream:
            for row in rows:
                row["weight"] = 1.0 / len(counts) / counts[row["case"]]
                stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        targets = fingerprint([(r["case"], r["tokens"], r["mask"], r["weight"]) for r in rows])
        if audit.setdefault("targets_sha256", targets) != targets:
            raise ValueError("Unmatched pooled actions or masks")
        audit[arm] = dict(
            sha256=digest(path),
            decisions=len(rows),
            lessons=receipts,
            prompt_tokens=sum(len(r["prompt"]) for r in rows),
            labels=sum(sum(r["mask"]) for r in rows),
        )
    write_json(output / "summary.json", audit)
    return audit


def combine(registry: dict, studies: list[Path], output: Path):
    """Merge fresh studies into the previous reviewed collection, with equal case weights."""
    current = _sources()
    folder, prior = _prior()
    roots = [Path(p).resolve() for p in studies]
    output = Path(output).resolve()
    protected = [folder.parent, *map(Path, prior["studies"]), *roots]
    protected.extend(Path(c["directory"]).resolve() for c in registry["cases"])
    if len(set(roots)) != len(roots) or output.exists() or any(output.is_relative_to(p) for p in protected):
        raise ValueError("Require distinct studies and a fresh output outside studies and cases")
    entries = lessons._training(registry)
    _disjoint(entries)
    fresh = [c for key, c in entries.items() if key not in prior["pairs"]]
    if bool(fresh) != bool(roots):
        raise ValueError("Mismatch between registered cases and additional studies")
    output.parent.mkdir(exist_ok=True, parents=True)
    with ExitStack() as stack:
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=output.parent)))
        cohorts = [(folder, prior)]
        if fresh:
            registered = {fingerprint(c) for c in registry["cases"]}
            for root in roots:
                lock = stack.enter_context((root / "LOCK").open("rb"))
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
                registration = read_json(root / "registration.json")
                cases_used = registration["plan"]["cases"]["cases"]
                if registration["sources"] != current or any(
                    fingerprint(c) not in registered for c in cases_used
                ):
                    raise ValueError("Changed expansion runtime or registry")
            new = lessons.combine(dict(version=1, cases=fresh), roots, tmp / "current")
            cohorts.append((tmp / "current", new))
        audit = _merge(registry, cohorts, tmp / "combined")
        if _sources() != current:
            raise ValueError("Runtime changed while auditing")
        (tmp / "combined").rename(output)
    return audit
