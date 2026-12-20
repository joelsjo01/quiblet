"""Regrade only saved public discovery generations. Never invoke an investigator or load a checkpoint."""

import argparse
import os
import tempfile
from collections import Counter
from pathlib import Path

from quiblet import checkpoint_screen as io, screen_protocol
from quiblet.cases import digest, publish_json, read_json, write_json
from quiblet.supervision import fingerprint
from tools import content_grade
from tools.diversity_pilot import GRADER, ROLES, SIZE, STARTS


def _questions(data, manifest):
    rows, items = data["rows"], data["questions"]
    ids, tasks = {r["id"] for r in rows}, sorted({r["task"] for r in rows})
    if (
        not tasks
        or len(ids) != len(rows)
        or ids != items.keys()
        or any(
            r["split"] != "development"
            or r["pack"] != "pilot"
            or r["family"] != r["id"]
            or not r["tokens"]
            or not r["id"].startswith(r["task"] + "-")
            for r in rows
        )
    ):
        raise ValueError("Malformed discovery rows")
    start = min(int(key.rsplit("-", 1)[1]) for key in ids)
    if start not in STARTS or ids != {f"{t}-{i}" for t in tasks for i in range(start, start + SIZE)}:
        raise ValueError("Expected complete discovery blocks only")
    if manifest.get("version") == 2 and (manifest["start"] != start or sorted(manifest["tasks"]) != tasks):
        raise ValueError("Unexpected registered discovery block")
    return tasks, start


def _endpoint(folder, role, data, packs):
    hashes, outcomes = {}, {}
    directory = folder / role
    expected = {io.answerfile(folder, role, row) for row in data["rows"]}
    if directory.is_symlink() or set(directory.iterdir()) != expected:
        raise ValueError("Missing or unexpected discovery answers")
    for row in data["rows"]:
        key = row["id"]
        path = io.answerfile(folder, role, row)
        if path.is_symlink() or not path.is_file():
            raise ValueError("Linked or missing discovery answer")
        answer = read_json(path)
        screen_protocol.validate_answer(answer, row, role, packs, graded=False)
        hashes[key] = digest(path)
        grade = content_grade.grade(data["questions"][key]["expected"], answer["answer"])
        outcomes[key] = (
            "clips"
            if answer["finish"] != "stop"
            else "correct"
            if grade["correct"]
            else "valid_wrong"
            if grade["valid"]
            else "invalid"
        )
    return outcomes, fingerprint(hashes)


def audit(folder):
    paths = {name: folder / (name + ".json") for name in ("pilot", "manifest", "results")}
    if any(p.is_symlink() for p in paths.values()):
        raise ValueError("Linked discovery evidence")
    manifest = read_json(paths["manifest"])
    packs = manifest["profile"]["packs"]
    if (
        manifest.get("discovery") is not True
        or manifest.get("version", 1) not in (1, 2)
        or set(packs) != {"pilot"}
        or packs["pilot"]["require_stop"] is not True
    ):
        raise ValueError("Only public discovery runs with strict completion are eligible")
    hashes = {k: digest(path) for k, path in paths.items()}
    pinned = manifest.get("version") == 2
    if pinned and manifest["inputs_sha256"] != hashes["pilot"]:
        raise ValueError("Pilot questions changed")
    data, raw = read_json(paths["pilot"]), read_json(paths["results"])
    tasks, start = _questions(data, manifest)
    if set(raw) != set(ROLES) or set(manifest["receipts"]) != set(ROLES):
        raise ValueError("Expected original and updated discovery endpoints")
    scores = {}
    for role, result in raw.items():
        scores[role], hashes[role] = _endpoint(folder, role, data, packs)
        if pinned and result["answers_sha256"] != hashes[role]:
            raise ValueError("Pilot answers changed")
        if sorted(result["counts"]) != tasks or sorted(result["clips"]) != tasks:
            raise ValueError("Unexpected recorded task counts")
    summary = {}
    for task in tasks:
        keys = [r["id"] for r in data["rows"] if r["task"] == task]
        record = summary[task] = dict(n=len(keys))
        for role in ROLES:
            counts = Counter(scores[role][key] for key in keys)
            measured = raw[role]["counts"][task]
            if (
                type(measured) is not int
                or not 0 <= measured <= SIZE - counts["clips"]
                or raw[role]["clips"][task] != counts["clips"]
                or pinned
                and manifest["grader"] == GRADER
                and measured != counts["correct"]
            ):
                raise ValueError("Invalid recorded discovery counts")
            record[role] = dict(
                raw=measured,
                correct=counts["correct"],
                valid_wrong=counts["valid_wrong"],
                invalid=counts["invalid"],
                clips=counts["clips"],
            )
        grid = Counter((scores["original"][k], scores["updated"][k]) for k in keys)
        both = grid["correct", "correct"]
        gained, lost = (record[r]["correct"] - both for r in ("updated", "original"))
        record["paired"] = dict(
            gained=gained,
            lost=lost,
            both=both,
            neither=SIZE - gained - lost - both,
            gained_from_valid_wrong=grid["valid_wrong", "correct"],
            lost_to_valid_wrong=grid["correct", "valid_wrong"],
        )
    return dict(sha256=hashes, pinned=pinned, start=start, original_grader=manifest["grader"], tasks=summary)


def review(root):
    pilots, skipped = {}, {}
    for path in sorted(root.rglob("pilot.json")):
        folder = path.parent
        name = str(folder.relative_to(root))
        missing = [k for k in ("manifest.json", "results.json") if not (folder / k).is_file()]
        if missing:
            skipped[name] = missing
            continue
        pilots[name] = audit(folder)
    if not pilots and not skipped:
        raise ValueError("No discovery pilots found")
    return dict(
        scope="Public discovery only. Do not pool repeated probes or treat them as independent checks.",
        legend="raw counts historical passes. correct counts passes after regrading. valid_wrong means "
        "accepted by the parser, including free text. clips are always excluded from correct. "
        "Legacy unpinned runs are hashed at review time only.",
        grader_sha256=GRADER,
        audit_sha256=digest(__file__),
        pilots=pilots,
        skipped=skipped,
    )


def save(output, report):
    if not output.exists():
        publish_json(output, report)
        return
    old = read_json(output)
    if old == report:
        return
    # Refresh the derived view as batches finish, but never silently lose or change raw evidence.
    if output.is_symlink() or any(
        report["pilots"].get(k, {}).get("sha256") != row["sha256"] for k, row in old["pilots"].items()
    ):
        raise ValueError("Previously reviewed evidence changed")
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        path = Path(temp) / "report.json"
        write_json(path, report)
        os.replace(path, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = review(args.directory)
    save(args.output, report)
    print(f"{len(report['pilots'])} completed, {len(report['skipped'])} incomplete. Saved {args.output}.")
