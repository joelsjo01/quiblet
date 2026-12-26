"""Shared requirements for tests that run local workers."""

import shutil
import sys

import pytest

from quiblet.benchmark import INSPECT_PYTHON

requires_seatbelt = pytest.mark.skipif(
    sys.platform != "darwin" or not shutil.which("sandbox-exec"), reason="macOS Seatbelt required"
)
requires_inspect = pytest.mark.skipif(
    not INSPECT_PYTHON.is_file(), reason="Causal scoring needs the Inspect environment"
)
