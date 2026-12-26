"""Share disk blocks for byte-identical completed patches on the local Mac."""

import os
import stat
import sys
import tempfile
from pathlib import Path

from quiblet import investigator as gen
from quiblet.research_workspace import copy_asset


def _private(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or path.resolve() != path:
        raise ValueError(f"Expected an independent regular patch: {path}")
    return info


def _clone(original, duplicate, expected):
    # A worker has already produced BOTH files independently. Never use a
    # clone as a substitute for execution, scoring or replay. Comparing the
    # destination first prevents a bad replay from being silently repaired.
    _private(original)
    prior = _private(duplicate)
    if gen.sha(duplicate) != expected:
        raise ValueError("Changed patch before storage optimization")
    with tempfile.TemporaryDirectory(dir=duplicate.parent) as temp:
        path = Path(temp) / "copy"
        copy_asset(original, path)
        _private(path)
        if gen.sha(path) != expected or not os.path.samestat(prior, _private(duplicate)):
            raise ValueError("Changed source or destination while sharing patch blocks")
        path.chmod(stat.S_IMODE(prior.st_mode))
        os.replace(path, duplicate)


def coalesce(attempt, result, saved):
    """Run after workers exit, before the outer job is committed."""
    if sys.platform != "darwin" or "grade" not in result:
        return
    session = attempt / "session"
    record = gen.read(session / "session.json")
    grade = result["grade"]
    patches = [
        (session / f"test-{i:03d}" / "run/work/fix.safetensors", test["patch_sha256"])
        for i, test in enumerate(record["tests"])
        if test["valid"]
    ]
    if grade["replayed"]:
        # A replay can serialize identical tensors in a different order.
        replay = gen.read(attempt / "grade/replay.json")
        patches.append((attempt / "grade/patch.safetensors", grade["patch_sha256"]))
        patches.append((attempt / "grade/replay/work/fix.safetensors", replay["patch_sha256"]))
    for path, digest in patches:
        if _private(path).st_size < 1024**2:
            continue
        if digest in saved:
            _clone(saved[digest], path, digest)
        elif gen.sha(path) != digest:
            raise ValueError("Patch disagrees with recorded digest")
        else:
            saved[digest] = path
