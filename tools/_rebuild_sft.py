"""Bridge the v1 audit's original absolute evidence paths into its isolated source tree."""

import hashlib
import json
import sys
from pathlib import Path

# The audit can only import the exact Python sources and configuration in v1.
TREE = "62c58adf32a14e4fd930c55c88af6f18f13c3138b6551337bce56129aaf8a167"


def main():
    root = Path(__file__).resolve().parents[1]
    archive = Path.cwd()
    if archive == root or not sys.flags.isolated:
        raise SystemExit("Run python -m tools.sft_dataset --rebuild instead")
    files = {
        str(path.relative_to(archive)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in archive.rglob("*")
        if path.is_file()
    }
    encoded = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(encoded).hexdigest() != TREE:
        raise ValueError("Unexpected v1 source tree")
    # Ensure an installed package called tools cannot shadow the archived namespace.
    (archive / "tools/__init__.py").touch(exist_ok=False)
    sys.path.insert(0, str(archive))
    from tools import sft_dataset
    from tools.edit_study import design

    # v1 binds the source tree and evidence to a single checkout. Redirect only
    # evidence reads. Keep every source check and the rebuilt output in the archive.
    output = design.output

    def evidence(name):
        path = root / output(name).relative_to(archive)
        if path.resolve() != path:
            raise ValueError("Unexpected collection alias")
        return path

    design.output = evidence
    sft_dataset.ROOT = root
    sft_dataset.rebuild()


if __name__ == "__main__":
    main()
