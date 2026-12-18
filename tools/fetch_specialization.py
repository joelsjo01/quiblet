"""Fetch or verify the SmolLM2 JSON study or the Qwen3 arithmetic study."""
import argparse
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from quiblet.cases import digest, read_json, write_json
from .reading_guard import SQUAD_SHA256, SQUAD_URL


MANIFEST = Path(__file__).resolve().parents[1] / "configs/smollm2_json.json"
ARITHMETIC = MANIFEST.with_name("qwen3_arithmetic.json")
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


def verify_receipt(folder, receipt):
    """Verify local files without attempting a download or changing the directory."""
    files = receipt["files"]
    if (folder.is_symlink() or not folder.is_dir()
            or {p.name for p in folder.iterdir()} != set(files) | {RECEIPT}
            or (folder / RECEIPT).is_symlink() or not (folder / RECEIPT).is_file()
            or read_json(folder / RECEIPT) != receipt):
        raise ValueError(f"Refusing to use unverified directory: {folder}")
    for name, spec in files.items():
        _verify(folder / name, spec)


verify_checkpoint = verify_receipt


def _checkpoint(folder, receipt, *, dataset=False):
    if folder.is_symlink() or folder.exists():
        return verify_receipt(folder, receipt)
    print(f"Downloading {receipt['source']} at {receipt['revision']}", flush=True)
    prefix = "datasets/" if dataset else ""
    base = f"https://huggingface.co/{prefix}{receipt['source']}/resolve/{receipt['revision']}"
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as tmp:
        stage = Path(tmp) / folder.name
        stage.mkdir()
        for name, spec in receipt["files"].items():
            if Path(name).name != name or name.startswith("."):
                raise ValueError(f"Unexpected file in manifest: {name}")
            _download(f"{base}/{name}", stage / name, spec)
        write_json(stage / RECEIPT, receipt)
        stage.rename(folder)


def _fetch_models(models, dataset, pins):
    targets = {models / pins[key]["source"].split("/")[1]: pins[key] for key in ("original", "updated")}
    if any(dataset.resolve().is_relative_to(folder.resolve()) or
           folder.resolve().is_relative_to(dataset.resolve()) for folder in targets):
        raise ValueError("Keep the dataset separate from the checkpoints")
    for folder, receipt in targets.items():
        _checkpoint(folder, receipt)
        print(f"Verified {folder}", flush=True)


def fetch_arithmetic(models: Path, operands: Path):
    pins = read_json(ARITHMETIC)
    _fetch_models(models, operands, pins["models"])
    _checkpoint(operands, pins["operands"], dataset=True)
    print(f"Verified {operands}")


def fetch(models: Path, squad: Path):
    _fetch_models(models, squad, read_json(MANIFEST))
    if squad.is_symlink() or squad.exists():
        _verify(squad, SQUAD)
    else:
        squad.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=squad.parent) as tmp:
            stage = Path(tmp) / "squad.json"
            _download(SQUAD_URL, stage, SQUAD)
            os.link(stage, squad)
    print(f"Verified {squad}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("data/cache/targets"))
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--arithmetic", action="store_true", help="Fetch the Qwen3 pair and published operand files")
    study.add_argument("--squad", type=Path, default=Path("data/cache/benchmarks/squad-train-v1.1.json"))
    parser.add_argument("--operands", type=Path, help="Arithmetic dataset directory")
    args = parser.parse_args(argv)
    if args.arithmetic:
        fetch_arithmetic(args.models, args.operands or Path("data/cache/benchmarks/three-digit-multiplication"))
    elif args.operands is not None:
        parser.error("--operands requires --arithmetic")
    else:
        fetch(args.models, args.squad)


if __name__ == "__main__":
    main()
