"""Shared diversity selection test data and builders."""

import json

from quiblet.cases import digest, publish_json
from quiblet.supervision import fingerprint


def data(n=13):
    entries = [
        dict(
            id=f"train-{i:02}",
            family=f"f{i % 4}",
            lineage=f"l{i % 6}",
            mechanism=f"m{i % 6}",
            kind="natural",
            split="train",
        )
        for i in range(n)
    ]
    features = {
        e["id"]: dict(
            e,
            case_sha256=fingerprint(e),
            public_utility=0.8,
            content="mixed",
            winner="blend",
            selected=0,
            both_pass=False,
            lower_total=False,
            shows_damage=False,
            has_choice=True,
            blend_fails=False,
        )
        for e in entries
    }
    return dict(version=1, cases=entries), features


def pool(folder, tamper=False):
    registry, x = data()
    folder.mkdir()
    pairs = {k: dict(case_sha256=v["case_sha256"]) for k, v in x.items()}
    manifest = dict(pairs=pairs, registry_sha256=fingerprint(registry), contract={})
    for arm in ("clean", "correction"):
        receipts = [dict(case=k, decisions=1 + i % 2) for i, k in enumerate(x)]
        rows = []
        for r in receipts:
            for i in range(r["decisions"]):
                rows.append(
                    dict(
                        case=x[r["case"]]["case_sha256"],
                        turn=i,
                        mask=[1],
                        prompt=[i],
                        tokens=[99 if tamper and arm == "clean" else 7],
                    )
                )
        file = folder / f"{arm}.jsonl"
        file.write_text("".join(json.dumps(r) + "\n" for r in rows))
        manifest[arm] = dict(sha256=digest(file), lessons=receipts)
    publish_json(folder / "summary.json", manifest)
    return registry, x
