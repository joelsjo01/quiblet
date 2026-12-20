"""Fetch or verify the SmolLM2 JSON study or the Qwen3 arithmetic study."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from quiblet.cases import digest, read_json, write_json

from .reading_guard import SQUAD_SHA256, SQUAD_URL

MANIFEST = Path(__file__).resolve().parents[1] / "configs/smollm2_json.json"
ARITHMETIC = MANIFEST.with_name("qwen3_arithmetic.json")
SQUAD = {"bytes": 30_288_272, "sha256": SQUAD_SHA256}
RECEIPT = "quiblet-download.json"


def generation_stop(folder, config):
    """Resolve the generation override first, preserving its scalar or list representation."""
    generation = read_json(folder / "generation_config.json")
    eos = generation.get("eos_token_id", config.get("eos_token_id"))
    ids = eos if isinstance(eos, list) else [eos]
    if not ids or any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("Invalid generation stops")
    return eos


def staging_config(folder):
    """Supply the model default required by the frozen screen without modifying the download."""
    config = read_json(folder / "config.json")
    config.setdefault("eos_token_id", generation_stop(folder, config))
    return config


def _verify(path, expected):
    if (
        path.is_symlink()
        or not path.is_file()
        or path.stat().st_size != expected["bytes"]
        or digest(path) != expected["sha256"]
    ):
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


def fetch_file(path, url, pin):
    """Fetch once without replacing a cache entry, then verify the published file."""
    if not path.exists() and not path.is_symlink():
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as tmp:
            stage = Path(tmp) / path.name
            _download(url, stage, pin)
            path.hardlink_to(stage)
    _verify(path, pin)


def verify_receipt(folder, receipt):
    """Verify local files without attempting a download or changing the directory."""
    files = receipt["files"]
    if (
        folder.is_symlink()
        or not folder.is_dir()
        or {p.name for p in folder.iterdir()} != set(files) | {RECEIPT}
        or (folder / RECEIPT).is_symlink()
        or not (folder / RECEIPT).is_file()
        or read_json(folder / RECEIPT) != receipt
    ):
        raise ValueError(f"Refusing to use unverified directory: {folder}")
    for name, spec in files.items():
        _verify(folder / name, spec)


def _checkpoint(folder, receipt, *, dataset=False, download=True):
    if not download or folder.is_symlink() or folder.exists():
        return verify_receipt(folder, receipt)
    # Validate the whole manifest before requesting a potentially large first shard.
    # The default macOS volume treats names differing only in case as aliases.
    files = receipt["files"]
    names = {name.casefold() for name in files}
    if (
        not files
        or len(names) != len(files)
        or RECEIPT in names
        or any(not name or Path(name).name != name or name.startswith(".") for name in files)
    ):
        raise ValueError("Invalid or conflicting filenames in download manifest")
    print(f"Downloading {receipt['source']} at {receipt['revision']}", flush=True)
    prefix = "datasets/" if dataset else ""
    base = f"https://huggingface.co/{prefix}{receipt['source']}/resolve/{receipt['revision']}"
    if "subfolder" in receipt:
        subfolder = receipt["subfolder"]
        if not subfolder or Path(subfolder).name != subfolder or subfolder.startswith("."):
            raise ValueError("Invalid checkpoint subfolder")
        base += f"/{subfolder}"
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as tmp:
        stage = Path(tmp) / folder.name
        stage.mkdir()
        for name, spec in files.items():
            _download(f"{base}/{name}", stage / name, spec)
        write_json(stage / RECEIPT, receipt)
        verify_receipt(stage, receipt)
        stage.rename(folder)


def _fetch_models(models, dataset, pins):
    targets = {}
    for role in ("original", "updated"):
        pin = pins[role]
        owner, name = pin["source"].split("/")
        if not owner or not name or name.startswith("."):
            raise ValueError("Expected a checkpoint repository owner and name")
        targets[models / name] = pin
    if len({p.name.casefold() for p in targets}) != 2:
        raise ValueError("The original and updated checkpoints require distinct local names")
    if any(
        dataset.resolve().is_relative_to(folder.resolve())
        or folder.resolve().is_relative_to(dataset.resolve())
        for folder in targets
    ):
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
    fetch_file(squad, SQUAD_URL, SQUAD)
    print(f"Verified {squad}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("data/cache/targets"))
    study = parser.add_mutually_exclusive_group()
    study.add_argument(
        "--arithmetic", action="store_true", help="Fetch the Qwen3 pair and published operand files"
    )
    study.add_argument("--squad", type=Path, default=Path("data/cache/benchmarks/squad-train-v1.1.json"))
    parser.add_argument("--operands", type=Path, help="Arithmetic dataset directory")
    args = parser.parse_args(argv)
    if args.arithmetic:
        fetch_arithmetic(
            args.models, args.operands or Path("data/cache/benchmarks/three-digit-multiplication")
        )
    elif args.operands is not None:
        parser.error("--operands requires --arithmetic")
    else:
        fetch(args.models, args.squad)


if __name__ == "__main__":
    main()
