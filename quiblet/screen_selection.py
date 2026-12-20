"""Host-side measurement of a frozen patch on selected, split-isolated screen questions."""

import fcntl
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

from safetensors import safe_open

from . import checkpoint_screen as screen, screen as catalog, screen_engine, screen_protocol as protocol
from .screen_report import grade_score
from .supervision import fingerprint


def _frozen_inputs(session):
    manifest = screen.read(session / "manifest.json")
    expected = "development_complete" if "protocol" in manifest else "finished"
    if (
        screen.read(session / "status.json")["status"] != expected
        or manifest["profile"] != screen.read(session / "profile.json")
        or manifest["runner_sha256"] != screen.digest(Path(screen.__file__))
    ):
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
        if screen.digest(receipt) != entry["receipt_sha256"] or any(
            screen.digest(directory / file) != value["sha256"]
            for file, value in screen.read(receipt)["files"].items()
        ):
            raise ValueError("A frozen model file changed")
    if "protocol" in manifest:
        protocol.verify(session, manifest, rows)
        catalog.check_completions(session, manifest["profile"], catalog.ROLES)
    elif any(catalog.require_stop(pack) for pack in manifest["profile"]["packs"].values()):
        raise ValueError("require_stop needs a protocol screen")
    return manifest, rows


def _check_versions(manifest):
    if any(version(name) != expected for name, expected in manifest["versions"].items()):
        raise ValueError("Screen inference package versions differ from the baseline")


def _repair_worker(session, manifest, out, rows):
    """Keep the submitted checkpoint in PyTorch order, as in the public lab.

    MLX-LM sanitizes LFM2 depthwise kernels at model load. Its replacement
    weight path skips that step. Mirror only that permutation at this boundary.
    """
    patch = out / "patch.safetensors"
    with safe_open(str(patch), framework="np") as handle:
        kernels = [k for k in handle.keys() if k.endswith(".conv.conv.weight")]
    if not kernels:
        return screen_engine.worker(session, out, "repaired", rows)
    config = screen.read(screen.modeldir(manifest["profile"], "updated") / "config.json")
    if config["model_type"] != "lfm2":
        return screen_engine.worker(session, out, "repaired", rows)
    if screen.digest(patch) != out.parent.name:
        raise ValueError("Frozen replacement weights changed")
    from safetensors.numpy import load_file, save_file

    weights = load_file(str(patch))
    for key in kernels:
        if weights[key].shape != (config["hidden_size"], 1, config["conv_L_cache"]):
            raise ValueError("Expected native LFM2 depthwise kernel")
        weights[key] = weights[key].transpose(0, 2, 1).copy()
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        path = Path(tmp) / patch.name
        save_file(weights, str(path))
        del weights
        if screen.digest(patch) != out.parent.name:
            raise ValueError("Source patch changed during layout conversion")
        worker = Path(tmp) / screen.digest(path) / "worker"
        worker.mkdir(parents=True)
        path.rename(worker / patch.name)
        (worker / "repaired").mkdir()
        screen_engine.worker(session, worker, "repaired", rows)
        for row in rows:
            screen.answerfile(worker, "repaired", row).rename(screen.answerfile(out, "repaired", row))


def _generate(session, out, rows):
    """Each worker sees only the requested partition. Its batch companions are fixed."""
    manifest = screen.read(session / "manifest.json")
    _check_versions(manifest)
    if "protocol" in manifest:
        # A candidate can have waited for a lock since the parent verified the session.
        if manifest["runner_sha256"] != screen.digest(Path(screen.__file__)) or manifest[
            "protocol"
        ] != protocol.protocol(manifest, screen.read(session / "rendered-inputs.json")):
            raise ValueError("Screen generation code or runtime changed before worker launch")
        if any(r["split"] != "development" for r in rows) or fingerprint(rows) not in {
            manifest["cohorts"][name] for name in ("fit", "verify")
        }:
            raise ValueError("Expected one frozen public cohort")
        _repair_worker(session, manifest, out, rows)
        return
    for start in range(0, len(rows), 6):
        batch = rows[start : start + 6]
        if not all(screen.answerfile(out, "repaired", r).is_file() for r in batch):
            screen.worker(session, out, "repaired", batch)


def _copy_patch(patch, out, checksum):
    frozen = out / "patch.safetensors"
    shutil.copyfile(patch, frozen)
    if screen.digest(frozen) != checksum:
        raise ValueError("Patch changed while being copied")


def _run_worker(session, out, rows):
    request = out / "worker-input.json"
    screen.save(request, rows)
    subprocess.run(
        [
            str(screen.ROOT / ".venv-mlx/bin/python"),
            "-m",
            "quiblet.screen_selection",
            str(session.resolve()),
            str(out),
            str(request),
        ],
        cwd=screen.ROOT,
        check=True,
    )


def _measure_groups(session, manifest, groups, patch, checksum, root, ids):
    """An interrupted cohort is never a cache hit. Filters change only the returned rows."""
    result = {}
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name in ("fit", "verify"):
            group = groups[name]
            members = {r["id"] for r in group}
            requested = [key for key in ids if key in members]
            if not requested:
                continue
            path = root / (name + ".json")
            identity = [root.parent.name, checksum, manifest["cohorts"][name]]
            hit = path.exists()
            if hit:
                saved = screen.read(path)
                records = saved["answers"]
                if saved["sha256"] != fingerprint([identity, records]):
                    raise ValueError("Cached candidate answers changed")
            else:
                with tempfile.TemporaryDirectory(dir=root) as tmp:
                    out = Path(tmp)
                    (out / "repaired").mkdir()
                    _copy_patch(patch, out, checksum)
                    _run_worker(session, out, group)
                    catalog.grading_pass(session, manifest["profile"], out, ("repaired",))
                    records = screen.observed(out, "repaired")
            if records.keys() != members:
                raise ValueError("Incomplete patch measurement")
            for row in group:
                record = records[row["id"]]
                protocol.validate_answer(record, row, "repaired", manifest["profile"]["packs"], graded=True)
                catalog.check_completion(record, manifest["profile"]["packs"])
                grade_score(row, record, "repaired")
            if not hit:
                screen.save(path, {"answers": records, "sha256": fingerprint([identity, records])})
            for i, key in enumerate(requested):
                result[key] = {**records[key], "generated_questions": len(group) if not hit and i == 0 else 0}
    return {key: result[key] for key in ids}


def measure_reserved(session, patch, destination):
    """Trusted final checker only. No deferred endpoint is written into the public screen."""
    manifest, rows = _frozen_inputs(session)
    if "protocol" not in manifest or "learning_split" in manifest["profile"]:
        raise ValueError("Expected a frozen public census")
    _check_versions(manifest)
    group = protocol.cohorts(manifest, rows)["heldout"]
    if not group:
        raise ValueError("Missing reserved examples")
    checksum = screen.digest(patch)
    out = destination / checksum / "heldout"
    out.mkdir(parents=True)
    _copy_patch(patch, out, checksum)
    with safe_open(str(out / "patch.safetensors"), framework="np") as handle:
        empty = not handle.keys()
    roles = ("original", "updated") if empty else ("original", "updated", "repaired")
    for role in roles:
        (out / role).mkdir()
        if role == "repaired":
            _repair_worker(session, manifest, out, group)
        else:
            screen_engine.worker(session, out, role, group)
    catalog.grading_pass(session, manifest["profile"], out, roles)
    records = {role: screen.observed(out, role) for role in roles}
    for role, answers in records.items():
        if answers.keys() != {r["id"] for r in group}:
            raise ValueError("Incomplete reserved cohort")
        for r in group:
            protocol.validate_answer(answers[r["id"]], r, role, manifest["profile"]["packs"], graded=True)
    if empty:
        records["repaired"] = {k: dict(v, role="repaired") for k, v in records["updated"].items()}
    return records


def measure_selection(session, patch, ids, cache, *, partition="development"):
    """Return individual records. Only a trusted final checker can select heldout."""
    session, patch, cache = map(Path, (session, patch, cache))
    ids = list(ids)
    if partition not in ("development", "heldout") or not ids or len(ids) != len(set(ids)):
        raise ValueError("Expected unique question IDs and a single screen partition")
    manifest, rows = _frozen_inputs(session)
    if "protocol" in manifest and partition != "development":
        raise ValueError("Reserved rows require the independent checker")
    groups = protocol.cohorts(manifest, rows) if "protocol" in manifest else None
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

    namespace = hashlib.sha256(
        (screen.digest(session / "manifest.json") + screen.digest(Path(__file__))).encode()
    ).hexdigest()
    if groups:
        return _measure_groups(
            session, manifest, groups, patch, checksum, cache.resolve() / namespace / checksum, ids
        )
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
            batch = rows[start : start + 6]
            selected = [r["id"] for r in batch if r["id"] in requested]
            if selected and not all(screen.answerfile(out, "repaired", r).is_file() for r in batch):
                missing.extend(batch)
                costs[selected[0]] = len(batch)
        if missing:
            _run_worker(session, out, missing)
        screen.grading_pass(session, manifest["profile"], out, ("repaired",))
        result = {}
        for key in ids:
            record = screen.read(screen.answerfile(out, "repaired", by_id[key]))
            if (
                record["id"] != key
                or record["split"] != partition
                or record["role"] != "repaired"
                or record["task"] != by_id[key]["task"]
                or "grade" not in record
            ):
                raise ValueError("Missing or inconsistent candidate measurement")
            result[key] = {**record, "generated_questions": costs.get(key, 0)}
        return result


if __name__ == "__main__":
    folder, destination, request = map(Path, sys.argv[1:])
    _generate(folder, destination, screen.read(request))
