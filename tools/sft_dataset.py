"""Verify or reproduce the private Quiblet SFT dataset. No teacher or optimizer runs."""

import argparse
from pathlib import Path

from quiblet import investigator as gen
from quiblet.cases import atomic_json
from quiblet.supervision import fingerprint

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/generated/quiblet-sft-v1.json"
# Pin the complete package, including every prompt, label, weight and source mapping.
RELEASE = "fe67a9a0f77e2419ea18677555ede80b24b1480e9c1af59c95404ff91fd74a81"


def _check(dataset):
    if fingerprint(dataset) != RELEASE:
        raise ValueError("This is not the reviewed Quiblet SFT dataset")
    return dataset


def load(path=DATASET):
    """Load independently of the collection directories. Only items go to the optimizer."""
    return _check(gen.read(path))


def _package(items, audit):
    """Keep provenance outside the optimizer rows, with no independent questions or answers."""
    from tools import repair_followup

    original = repair_followup.parent_study().plan
    sources, demonstrations = {}, {}
    jobs = {row["job"] for row in audit["weights"]}
    if fingerprint(items) != audit["items_sha256"]:
        raise ValueError("Audited training items changed")
    for name in audit["sources"]:
        root = ROOT / "artifacts" / name
        reg = gen.read(root / "registration.json")
        results = gen.read(root / "study.json")["results"]
        sources[name] = dict(
            registration=gen.sha(root / "registration.json"),
            study=gen.sha(root / "study.json"),
        )
        for job in reg["plan"]["jobs"]:
            key = job["id"]
            if key not in jobs:
                continue
            result = results[key]
            grade = result["grade"]
            if key in demonstrations or grade["split"] != "train" or not grade["assisted"]:
                raise ValueError("Expected distinct teacher demonstrations from training cases")
            demonstrations[key] = dict(
                source=name,
                seed=job["seed"],
                case=job["case"],
                scenario=job["scenario"],
                student_prefix=job.get("prefix") or (job.get("origin") or {}).get("job"),
                start_turn=grade["start_turn"],
                assessment=result["grade_sha256"],
                selected_patch=grade.get("patch_sha256"),
            )
    targets = {}
    for c in original["cases"]["cases"]:
        if not audit["cases"][c["id"]]["decisions"]:
            continue
        bundle = Path(c["directory"]) / "bundle/case.json"
        targets[c["id"]] = dict(
            **{k: c[k] for k in ("kind", "lineage", "family", "mechanism", "panel_sha256")},
            case_sha256=fingerprint(c),
            public_files=gen.read(bundle)["files"],
        )
    for row, index in zip(items, audit["weights"], strict=True):
        demo = demonstrations[index["job"]]
        if (
            row["case"] != targets[demo["case"]]["case_sha256"]
            or row["assessment"] != demo["assessment"]
            or row["turn"] != index["turn"]
            or row["turn"] < demo["start_turn"]
            or row["weight"] != index["weight"]
        ):
            raise ValueError("Decision does not match its teacher and training case")
    return dict(
        version=1,
        split="train",
        mode="sft",
        investigator=gen.read(Path(original["model"]) / "quiblet-manifest.json"),
        student_sha256=original["student"]["sha256"],
        collection_config=original["config"],
        training_cases=targets,
        sources=sources,
        demonstrations=demonstrations,
        audit=audit,
        items=items,
    )


def rebuild():
    """Recreate v1 from the six collections without replacing a file already on disk."""
    from tools.lesson_pool import build

    dataset = _check(_package(*build(early=True)))
    DATASET.parent.mkdir(parents=True, exist_ok=True)
    if not DATASET.exists():
        atomic_json(DATASET, dataset, replace=False)
    return load(DATASET)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true", help="Replay the original admission and weighting")
    args = parser.parse_args()
    dataset = rebuild() if args.rebuild else load()
    print(DATASET)
    print(f"{len(dataset['items'])} decisions, {dataset['audit']['tokens']} labelled tokens")
    print(f"Verified package fingerprint {RELEASE}")
