"""Verify or reproduce the private Quiblet SFT dataset. No teacher or optimizer runs."""

import argparse
import io
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from quiblet.cases import atomic_json, read_json
from quiblet.supervision import fingerprint

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/generated/quiblet-sft-v1.json"
# Pin every prompt, label, weight and source mapping, separately from the reconstruction code.
RELEASE = "fe67a9a0f77e2419ea18677555ede80b24b1480e9c1af59c95404ff91fd74a81"
COLLECTION = "7bf84bb44a036d00967cbb11d7ff75166422a9b1"


def _check(dataset):
    if fingerprint(dataset) != RELEASE:
        raise ValueError("This is not the reviewed Quiblet SFT dataset")
    return dataset


def load(path=DATASET):
    """Load independently of the collection directories. Only items go to the optimizer."""
    return _check(read_json(path))


def _reconstruct():
    """Run the registered sources in a separate interpreter without switching the checkout."""
    try:
        archive = subprocess.check_output(
            [
                "git",
                "--no-replace-objects",
                "archive",
                "--format=tar",
                COLLECTION,
                "quiblet",
                "tools",
                "configs",
            ],
            cwd=ROOT,
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        raise RuntimeError(f"Rebuilding requires Git and collection commit {COLLECTION}") from error
    with tempfile.TemporaryDirectory() as work:
        with tarfile.open(fileobj=io.BytesIO(archive)) as files:
            files.extractall(work, filter="data")
        subprocess.run([sys.executable, "-IB", str(ROOT / "tools/_rebuild_sft.py")], cwd=work, check=True)
        return read_json(Path(work) / DATASET.relative_to(ROOT))


def rebuild():
    """Verify all six collections before publishing a missing file. Never replace a release."""
    dataset = _check(_reconstruct())
    DATASET.parent.mkdir(parents=True, exist_ok=True)
    if not DATASET.exists():
        atomic_json(DATASET, dataset, replace=False)
    return load(DATASET)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true", help="Replay the original admission and weighting")
    args = parser.parse_args()
    dataset = rebuild() if args.rebuild else load()
    print(DATASET)
    print(f"{len(dataset['items'])} decisions, {dataset['audit']['tokens']} labelled tokens")
    print(f"Verified package fingerprint {RELEASE}")
