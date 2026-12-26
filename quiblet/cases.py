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


def verified_bytes(path, expected):
    """Authenticate and consume the same bytes, even if a file is replaced during review."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Changed input {path.name}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Changed input {path.name}")
    return data


def verified_json(path, expected):
    return json.loads(verified_bytes(path, expected))


def read_json_with_digest(path):
    """Record the exact bytes parsed, even across a concurrent replacement."""
    data = Path(path).read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def atomic_json(path, value, *, sort_keys=False, ensure_ascii=True, newline=True, replace=True):
    """Commit a complete JSON file without sharing staging names across writers.

    The historical wire formats differ. Their exact bytes identify experiments.
    Stage beside the destination so both replace and create-only publication are atomic.
    """
    path = Path(path)
    temporary = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    )
    try:
        with temporary as stream:
            # A long session can include hundreds of turns. Avoid materializing
            # a second copy of the complete history on every checkpoint.
            json.dump(
                value, stream, indent=2, sort_keys=sort_keys, ensure_ascii=ensure_ascii, allow_nan=False
            )
            if newline:
                stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(temporary.name, path)
        else:
            os.link(temporary.name, path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, value, sort_keys=True)


def read_json(path):
    return json.loads(Path(path).read_text())


def publish_json(path, value):
    """Publish a complete immutable JSON record within one filesystem."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, value, sort_keys=True, replace=False)
