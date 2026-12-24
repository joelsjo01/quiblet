"""Branch exclusively from a sealed, unaided state at a committed tool boundary."""

import shutil
import stat
from pathlib import Path

from .. import investigator as gen
from ..research_workspace import copy_public_tree
from ..supervision import fingerprint
from ..team_audit import verify_session
from .failures import require_healthy_workers

_CARRIED = ("workspace", "public-scores", "artifacts")
_CACHES = (".inspect-predictions", ".screen-measurements", "benchmarks/.quiblet-benchmark")


def _inventory(root):
    """Files, permissions and even empty directories affect later tool calls."""
    entries = {}

    def visit(path):
        info = path.lstat()
        name = path.relative_to(root).as_posix()
        mode = stat.S_IMODE(info.st_mode)
        if stat.S_ISDIR(info.st_mode):
            entries[name] = {"mode": mode}
            for entry in path.iterdir():
                visit(entry)
        elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and path != root:
            entries[name] = {"mode": mode, "sha256": gen.sha(path)}
        else:
            raise ValueError("Invalid snapshot entry or link")

    visit(root)
    return entries


def mutable_state(session):
    """Include carried files, clocks, history, pending calls and cycle detectors."""
    return {
        "session_sha256": gen.sha(session / "session.json"),
        **{name: _inventory(session / name) for name in _CARRIED},
        **{name: _inventory(session / name) if (session / name).exists() else None for name in _CACHES},
    }


def verify_pause(session):
    path = session.parent / "pause.json"
    if not path.is_file() or gen.read(path) != mutable_state(session):
        raise ValueError("Paused state changed before resume")


def branchable(record):
    """Expected sampling outcomes can preclude branching without invalidating the study."""
    return (
        record["phase"] == "stopped"
        and record["termination"] == "turn_limit"
        and not record["interruptions"]
        and bool(record["turns"])
        and bool(record["turns"][-1]["actions"])
        and record["generations"][-1].get("status") == "response_ready"
        and record["generations"][-1].get("finish_reason") == "stop"
        and int(record["learning"]["wall_seconds"] - record["active_wall_seconds"]) > 0
    )


def seal(session):
    session = Path(session).resolve()
    record = verify_session(session)
    require_healthy_workers(record)
    meta = record["learning"]
    if (
        meta["actor"] != "student"
        or meta["split"] != "train"
        or meta["assisted"]
        or meta["start_turn"]
        or record["interruptions"]
        or record["research"]
        or record["selection"] is not None
        or not branchable(record)
    ):
        raise ValueError("A branch needs an uninterrupted student prefix ending at a tool boundary")
    remaining = int(meta["wall_seconds"] - record["active_wall_seconds"])
    return {
        "directory": str(session),
        **mutable_state(session),
        "case_sha256": meta["case_sha256"],
        "config_sha256": record["config_sha256"],
        "turns": len(record["turns"]),
        "prefix_seed": meta["arm_seed"],
        "remaining": remaining,
        "deadline": meta["deadline"],
    }


def _rebase(value, old, new):
    # Relocate host-owned evidence paths only. Never edit user text, model
    # responses, prompt tokens, commands, executable code or public observations.
    if isinstance(value, dict):
        return {key: _rebase(v, old, new) for key, v in value.items()}
    if isinstance(value, list):
        return [_rebase(v, old, new) for v in value]
    if isinstance(value, str) and (value == old or value.startswith(old + "/")):
        return new + value[len(old) :]
    return value


def restore(state, destination, case, config):
    """Clone mutable files privately, discard cache state and re-audit the copy."""
    source = Path(state["directory"])
    destination = Path(destination).resolve()
    if (
        destination.is_relative_to(source)
        or state["case_sha256"] != fingerprint(case)
        or state["config_sha256"] != gen.sha(config)
        or seal(source) != state
    ):
        raise ValueError("Branch origin or budget changed")
    _copy_verified(state, destination)


def _copy_verified(state, destination):
    """Relocate an already validated snapshot without deciding who may branch."""
    source = Path(state["directory"])
    destination.mkdir()
    for entry in source.iterdir():
        if entry.name in ("LOCK", "STOP", "PAUSE", "INTERRUPT") or entry.name.startswith("prefix-cache-"):
            continue
        if entry.is_symlink() or entry.is_file() and entry.stat().st_nlink != 1:
            raise ValueError("Snapshot link")
        target = destination / entry.name
        if entry.is_dir():
            copy_public_tree(entry, target)
        elif entry.is_file():
            shutil.copyfile(entry, target)
        else:
            raise ValueError("Invalid snapshot evidence")

    old, new = str(source), str(destination)
    if gen.sha(destination / "session.json") != state["session_sha256"]:
        raise ValueError("Branch session changed during restoration")
    record = gen.read(destination / "session.json")
    for row in record["turns"]:
        for key in ("protocol", "generation"):
            row[key] = _rebase(row[key], old, new)
    for key in ("tests", "commands", "recoveries"):
        record[key] = _rebase(record[key], old, new)
    for pattern in (
        "command-*/execution.json",
        "test-*/run/execution/execution.json",
        "test-*/development.process.json",
        "test-*/test.json",
        "benchmarks/*/result.process.json",
    ):
        for path in destination.glob(pattern):
            gen.write(path, _rebase(gen.read(path), old, new))
    for name in (*_CARRIED, *_CACHES):
        # copy_public_tree preserves directory modes, but its file-copy
        # fallback uses the host's umask. Restore the sealed file modes too.
        root = destination / name
        if state[name] is None:
            if root.exists():
                raise ValueError(f"Unexpected branch cache {name}")
            continue
        for relative, item in state[name].items():
            if "sha256" in item:
                (root / relative).chmod(item["mode"])
        if _inventory(root) != state[name]:
            raise ValueError(f"Branch {name} changed during restoration")
    record.update(
        phase="paused",
        active_wall_seconds=0,
        cpu={},
        branch_origin={"directory": old, "turns": state["turns"], "session_sha256": state["session_sha256"]},
    )
    gen.write(destination / "session.json", record)
    verify_session(destination)
