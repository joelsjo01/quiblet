"""Prespecified training-only shortlist and sensitivity analysis over verified pairs."""

import itertools
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from quiblet.cases import digest, publish_json, read_json
from quiblet.supervision import fingerprint

SIZE = 12
# Cluster variations of the same editing idea before measuring coverage.
FAMILIES = {
    "contrast": "readout",
    "residual": "readout",
    "margin": "readout",
    "columns": "sparsification",
    "sparse": "sparsification",
    "depth": "interpolation",
    "blend": "interpolation",
    "align": "alignment",
    "rows": "alignment",
    "spectral": "spectral",
    "attention": "transplant",
}
CONTENT = {"format": 0, "mixed": 1, "substantive": 2}


def _metrics(rows):
    lineages = Counter(r["lineage"] for r in rows)
    families = Counter(r["family"] for r in rows)
    constructed = sum(r["kind"] == "constructed" for r in rows)
    if max(lineages.values()) > 4 or max(families.values()) > 5 or constructed > 3:
        return None
    methods = Counter(r["winner"] for r in rows)
    families_won = Counter(FAMILIES[r["winner"]] for r in rows)
    positions = Counter((r["winner"], r["selected"]) for r in rows if r["has_choice"])
    return dict(
        comparisons=sum(positions.values()),
        majority_method=max(methods.values()) / len(rows),
        method_families=len(families_won),
        family_wins=dict(families_won),
        position_by_method={m: [positions[m, i] for i in (0, 1)] for m in methods},
        lineages=len(lineages),
        families=len(families),
        constructed=constructed,
        mechanisms=len({r["mechanism"] for r in rows}),
        methods=len(methods),
        concentration=sum(n * (n - 1) // 2 for n in lineages.values()),
        nonblend=len(rows) - methods["blend"],
        content=sum(CONTENT[r["content"]] for r in rows),
        substantive=sum(r["content"] == "substantive" for r in rows),
        both_pass=sum(r["both_pass"] for r in rows),
        lower_total=sum(r["lower_total"] for r in rows),
        damage=sum(r["shows_damage"] for r in rows),
        blend_fails=sum(r["blend_fails"] for r in rows),
        utility=round(sum(r["public_utility"] for r in rows) / len(rows), 6),
        position_imbalance=abs(sum(1 if r["selected"] else -1 for r in rows if r["has_choice"])),
    )


def _scores(m):
    # A preference over diagnostic coverage. No estimated effect on a future student.
    coverage = (m["families"], m["lineages"])
    difficulty = sum(min(2, m[k]) for k in ("both_pass", "lower_total", "damage"))
    balanced = (
        2 * m["method_families"]
        + m["mechanisms"]
        + m["content"]
        + m["nonblend"]
        + 2 * m["blend_fails"]
        + difficulty
    )
    common = (*coverage, balanced, -m["concentration"], -m["position_imbalance"], m["utility"])
    return dict(
        balanced=common,
        content=(m["content"], m["substantive"], *common),
        repair=(m["method_families"], m["blend_fails"], m["nonblend"], *common),
        natural=(-m["constructed"], *common),
    )


def select(features):
    if any(
        key != r["id"]
        or r["kind"] not in {"natural", "constructed"}
        or r["content"] not in CONTENT
        or r["winner"] not in FAMILIES
        or type(r["selected"]) is not int
        or r["selected"] not in ((0, 1) if r["has_choice"] else (0,))
        or type(r["public_utility"]) not in (int, float)
        or not 0 <= r["public_utility"] <= 1
        for key, r in features.items()
    ):
        raise ValueError("Invalid training features")
    # Match the case registry's grouping rules without changing the saved annotations.
    groups = ("lineage", "family", "mechanism")
    features = {key: dict(row, **{k: row[k].casefold() for k in groups}) for key, row in features.items()}
    winners = {}
    examined = feasible = 0
    for ids in itertools.combinations(sorted(features), SIZE):
        examined += 1
        m = _metrics([features[k] for k in ids])
        if m is None:
            continue
        feasible += 1
        for scenario, score in _scores(m).items():
            if scenario not in winners or score > winners[scenario]["score"]:
                winners[scenario] = dict(ids=ids, metrics=m, score=score, tied=1, mandatory=list(ids))
            elif score == winners[scenario]["score"]:
                winner = winners[scenario]
                winner["tied"] += 1
                winner["mandatory"] = [k for k in winner["mandatory"] if k in ids]
    if not feasible:
        raise ValueError("No complete portfolio within the concentration limits")
    m = winners["balanced"]["metrics"]
    # Review flags describe holes even if exactly twelve matched cases can be exported.
    limits = dict(
        substantive=4,
        method_families=4,
        nonblend=6,
        lower_total=1,
        both_pass=1,
        damage=2,
        blend_fails=3,
        families=4,
        lineages=5,
    )
    shortfalls = {k: v - m[k] for k, v in limits.items() if m[k] < v}
    return dict(
        examined=examined,
        feasible=feasible,
        scenarios=winners,
        shortfalls=shortfalls,
        common=sorted(set.intersection(*(set(w["mandatory"]) for w in winners.values()))),
    )


def shortcuts(rows):
    """Report simple control policies on the subset. No labels are learned here."""
    pairs = [r for r in rows if r["has_choice"]]
    result = Counter(comparisons=len(pairs))
    for row in pairs:
        idx = row["selected"]
        result["first_correct"] += int(idx == 0)
        if "totals" not in row:
            continue
        totals = row["totals"]
        result["higher_total_correct"] += int(totals[idx] > totals[1 - idx])
        result["equal_totals"] += int(totals[0] == totals[1])
        result["safer_winner"] += int(row["damaged"][idx] < row["damaged"][1 - idx])
        if row["shown"][0] == row["shown"][1]:
            continue
        # Exclude every training relative of the query. Abstain on ties or missing pairs.
        votes = Counter(
            other["winner"]
            for other in pairs
            if other["lineage"].casefold() != row["lineage"].casefold()
            and sorted(other["shown"]) == sorted(row["shown"])
        )
        w, r = row["winner"], row["shown"][1 - idx]
        if votes[w] != votes[r]:
            result["method_vote_attempts"] += 1
            result["method_vote_correct"] += int(votes[w] > votes[r])
    return dict(result)


def export(pool: Path, destination: Path, registry: dict, features: dict):
    """Filter only paired training lessons. Rebalance weights and verify identical supervised labels."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "selected"
        manifest = _write_selection(pool, stage, registry, features)
        stage.rename(destination)
    return manifest


def _write_selection(pool, destination, registry, features):
    summary = read_json(pool / "summary.json")
    entries = {e["id"]: e for e in registry["cases"] if e["split"] == "train"}
    if (
        fingerprint(registry) != summary["registry_sha256"]
        or features.keys() != summary["pairs"].keys()
        or entries.keys() != features.keys()
        or any(
            fingerprint(entries[k]) != f["case_sha256"]
            or f["case_sha256"] != summary["pairs"][k]["case_sha256"]
            or any(entries[k][field] != f[field] for field in ("kind", "lineage", "family", "mechanism"))
            for k, f in features.items()
        )
    ):
        raise ValueError("Selection identities differ from the audited training pool")
    results = select(features)
    ids = results["scenarios"]["balanced"]["ids"]
    hashes = {k: features[k]["case_sha256"] for k in ids}
    destination.mkdir()
    keep = dict(version=1, cases=[e for e in registry["cases"] if e["split"] != "train" or e["id"] in ids])
    publish_json(destination / "registry.json", keep)
    manifest = dict(
        pool_sha256=digest(pool / "summary.json"),
        registry_sha256=fingerprint(keep),
        pairs={k: summary["pairs"][k] for k in ids},
        contract=summary["contract"],
        selection=results,
        features=features,
        eligible_for_rl=False,
        shortcuts=shortcuts([features[k] for k in ids]),
    )
    for arm in ("clean", "correction"):
        src = pool / f"{arm}.jsonl"
        if digest(src) != summary[arm]["sha256"]:
            raise ValueError("Pooled actions changed")
        rows = [
            r for line in src.read_text().splitlines() if (r := json.loads(line))["case"] in hashes.values()
        ]
        counts = Counter(r["case"] for r in rows)
        receipts = [r for r in summary[arm]["lessons"] if r["case"] in ids]
        if (
            len(receipts) != SIZE
            or set(counts) != set(hashes.values())
            or counts != {hashes[r["case"]]: r["decisions"] for r in receipts}
        ):
            raise ValueError("Incomplete paired subset")
        path = destination / src.name
        with path.open("x") as stream:
            for r in rows:
                r["weight"] = 1.0 / SIZE / counts[r["case"]]
                stream.write(json.dumps(r, sort_keys=True, allow_nan=False) + "\n")
        targets = fingerprint([(r["case"], r["tokens"], r["mask"], r["weight"]) for r in rows])
        if manifest.setdefault("targets_sha256", targets) != targets:
            raise ValueError("Selected actions differ between arms")
        manifest[arm] = dict(
            sha256=digest(path),
            decisions=len(rows),
            lessons=receipts,
            prompt_tokens=sum(len(r["prompt"]) for r in rows),
            labels=sum(sum(r["mask"]) for r in rows),
        )
    publish_json(destination / "summary.json", manifest)
    return manifest
