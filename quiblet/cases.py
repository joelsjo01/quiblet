"""Local artifact identity and atomic result publication."""

import hashlib
import json
import os
import tempfile
from pathlib import Path


QUALIFIED_CAUSAL_CHECKPOINTS = "causal_checkpoints_v2"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def read_json(path):
    return json.loads(Path(path).read_text())


def publish_json(path, value):
    """Publish a complete immutable JSON record within one filesystem."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".publish-") as directory:
        temporary = Path(directory) / path.name
        write_json(temporary, value)
        os.link(temporary, path)
