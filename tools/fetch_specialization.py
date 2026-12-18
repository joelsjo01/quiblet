"""Fetch or verify the pinned SmolLM2 repair pair and SQuAD v1.1 train file."""
import argparse
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from quiblet.cases import digest, read_json, write_json
from .reading_guard import SQUAD_SHA256, SQUAD_URL


MANIFEST = Path(__file__).resolve().parents[1] / "configs/smollm2_json.json"
SQUAD = {"bytes": 30_288_272, "sha256": SQUAD_SHA256}
RECEIPT = "quiblet-download.json"


def _verify(path, expected):
    if (path.is_symlink() or not path.is_file() or path.stat().st_size != expected["bytes"]
            or digest(path) != expected["sha256"]):
        raise ValueError(f"Existing file does not match pinned content: {path}")


def _download(url, path, expected):
    checksum = hashlib.sha256()
    with urlopen(url, timeout=120) as response, path.open("xb") as output:
        while chunk := response.read(1024 * 1024):
            if output.tell() + len(chunk) > expected["bytes"]:
                raise ValueError(f"Download exceeded expected size: {path.name}")
            output.write(chunk)
            checksum.update(chunk)
        if output.tell() != expected["bytes"] or checksum.hexdigest() != expected["sha256"]:
            raise ValueError(f"Download failed validation: {path.name}")


def verify_checkpoint(folder, receipt):
    """Verify local files without attempting a download or changing the directory."""
    files = receipt["files"]
    if (folder.is_symlink() or not folder.is_dir()
            or {p.name for p in folder.iterdir()} != set(files) | {RECEIPT}
            or (folder / RECEIPT).is_symlink() or not (folder / RECEIPT).is_file()
            or read_json(folder / RECEIPT) != receipt):
        raise ValueError(f"Refusing to use unverified checkpoint: {folder}")
    for name, spec in files.items():
        _verify(folder / name, spec)


def _checkpoint(folder, receipt):
    if folder.is_symlink() or folder.exists():
        return verify_checkpoint(folder, receipt)
    print(f"Downloading {receipt['source']} at {receipt['revision']}", flush=True)
    base = f"https://huggingface.co/{receipt['source']}/resolve/{receipt['revision']}"
    with TemporaryDirectory(dir=folder.parent) as tmp:
        stage = Path(tmp) / folder.name
        stage.mkdir()
        for name, spec in receipt["files"].items():
            if Path(name).name != name or name.startswith("."):
                raise ValueError(f"Unexpected checkpoint file: {name}")
            _download(f"{base}/{name}", stage / name, spec)
        write_json(stage / RECEIPT, receipt)
        stage.rename(folder)


def fetch(models: Path, squad: Path):
    pins = read_json(MANIFEST)
    targets = {models / pins[key]["source"].split("/")[1]: pins[key] for key in ("original", "updated")}
    if any(squad.resolve().is_relative_to(folder.resolve()) or
           folder.resolve().is_relative_to(squad.resolve()) for folder in targets):
        raise ValueError("Keep the SQuAD file separate from the checkpoints")
    models.mkdir(parents=True, exist_ok=True)
    for folder, receipt in targets.items():
        _checkpoint(folder, receipt)
        print(f"Verified {folder}", flush=True)
    if squad.is_symlink() or squad.exists():
        _verify(squad, SQUAD)
    else:
        squad.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=squad.parent) as tmp:
            stage = Path(tmp) / "squad.json"
            _download(SQUAD_URL, stage, SQUAD)
            os.link(stage, squad)
    print(f"Verified {squad}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("data/cache/targets"))
    parser.add_argument("--squad", type=Path, default=Path("data/cache/benchmarks/squad-train-v1.1.json"))
    args = parser.parse_args()
    fetch(args.models, args.squad)
