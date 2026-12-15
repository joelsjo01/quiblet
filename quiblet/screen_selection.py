"""Host-side measurement of a frozen patch on selected, split-isolated screen questions."""

import fcntl
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from safetensors import safe_open

from . import checkpoint_screen as screen


def _frozen_inputs(session):
    manifest = screen.read(session / "manifest.json")
    if (screen.read(session / "status.json")["status"] != "finished"
            or manifest["profile"] != screen.read(session / "profile.json")
            or manifest["runner_sha256"] != screen.digest(Path(screen.__file__))):
        raise ValueError("Expected a completed baseline and its original runner and profile")
    rows = screen.read(session / "rendered-inputs.json")
    if hashlib.sha256(json.dumps(rows).encode()).hexdigest() != manifest["rendered_inputs_sha256"]:
        raise ValueError("Rendered screen inputs changed")
    for name, assets in manifest["sources"].items():
        pack = session / manifest["profile"]["packs"][name]["path"]
        if any(screen.digest(pack / file) != expected for file, expected in assets.items()):
            raise ValueError("A frozen grading input changed")
    for role, entry in manifest["models"].items():
        directory = screen.modeldir(manifest["profile"], role)
        receipt = directory / "quiblet-download.json"
        if (screen.digest(receipt) != entry["receipt_sha256"]
                or any(screen.digest(directory / file) != value["sha256"]
                       for file, value in screen.read(receipt)["files"].items())):
            raise ValueError("A frozen model file changed")
    return manifest, rows


def _generate(session, out, rows):
    """Each worker sees only the requested partition. Its batch companions are fixed."""
    manifest = screen.read(session / "manifest.json")
    if any(version(name) != expected for name, expected in manifest["versions"].items()):
        raise ValueError("Screen inference package versions differ from the baseline")
    for start in range(0, len(rows), 6):
        batch = rows[start:start + 6]
        if not all(screen.answerfile(out, "repaired", r).is_file() for r in batch):
            screen.worker(session, out, "repaired", batch)


def measure_selection(session, patch, ids, cache, *, partition="development"):
    """Return individual records. Only a trusted final checker can select heldout."""
    session, patch, cache = map(Path, (session, patch, cache))
    ids = list(ids)
    if partition not in ("development", "heldout") or not ids or len(ids) != len(set(ids)):
        raise ValueError("Expected unique question IDs and a single screen partition")
    manifest, rows = _frozen_inputs(session)
    rows = [row for row in rows if row["split"] == partition]
    by_id = {r["id"]: r for r in rows}
    if not set(ids) <= by_id.keys():
        raise ValueError("Question is outside the selected screen partition")
    checksum = screen.digest(patch)
    with safe_open(str(patch), framework="np") as handle:
        empty = not handle.keys()
    if empty:
        if checksum != screen.digest(patch):
            raise ValueError("Patch changed during measurement")
        result = {}
        for key in ids:
            row = screen.read(screen.answerfile(session, "updated", by_id[key]))
            if row["id"] != key or row["split"] != partition or "grade" not in row:
                raise ValueError("Saved updated endpoint does not match the requested question")
            result[key] = {**row, "role": "repaired", "generated_questions": 0}
        return result

    namespace = hashlib.sha256((screen.digest(session / "manifest.json")
                                + screen.digest(Path(__file__))).encode()).hexdigest()
    out = cache.resolve() / namespace / checksum / partition
    outputs = out / "repaired"
    outputs.mkdir(parents=True, exist_ok=True)
    requested = set(ids)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        frozen = out / "patch.safetensors"
        if not frozen.exists():
            with tempfile.TemporaryDirectory(dir=out) as scratch:
                copy = Path(scratch) / frozen.name
                shutil.copyfile(patch, copy)
                if screen.digest(copy) != checksum:
                    raise ValueError("Patch changed while being copied")
                copy.replace(frozen)
        elif screen.digest(frozen) != checksum:
            raise ValueError("Cached patch differs from its identity")
        missing, costs = [], {}
        for start in range(0, len(rows), 6):
            batch = rows[start:start + 6]
            selected = [r["id"] for r in batch if r["id"] in requested]
            if selected and not all(screen.answerfile(out, "repaired", r).is_file() for r in batch):
                missing.extend(batch)
                costs[selected[0]] = len(batch)
        if missing:
            request = out / "worker-input.json"
            screen.save(request, missing)
            subprocess.run([str(screen.ROOT / ".venv-mlx/bin/python"), "-m", "quiblet.screen_selection",
                            str(session.resolve()), str(out), str(request)], cwd=screen.ROOT, check=True)
        screen.grading_pass(session, manifest["profile"], out, ("repaired",))
        result = {}
        for key in ids:
            record = screen.read(screen.answerfile(out, "repaired", by_id[key]))
            if (record["id"] != key or record["split"] != partition or record["role"] != "repaired"
                    or record["task"] != by_id[key]["task"] or "grade" not in record):
                raise ValueError("Missing or inconsistent candidate measurement")
            result[key] = {**record, "generated_questions": costs.get(key, 0)}
        return result


if __name__ == "__main__":
    folder, destination, request = map(Path, sys.argv[1:])
    _generate(folder, destination, screen.read(request))
