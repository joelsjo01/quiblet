"""Package a student's exact Python edit as an ordinary replayable strategy."""

import tempfile
from contextlib import contextmanager
from pathlib import Path

FILENAME = "edit.py"
MAX_TESTS = 4


def source(code):
    """Encode untrusted input as a literal. Only the strategy worker compiles it."""
    if not isinstance(code, str) or not code.strip():
        raise ValueError("Supply nonempty Python code for the edit")
    return f"""from pathlib import Path
import torch
from lab import ResearchCase

EDIT = {code!r}


def investigate(case_dir, output_dir):
    case = ResearchCase(case_dir)
    model = case.load("updated")
    scope = dict(case=case, model=model, torch=torch, Path=Path, __name__="__main__")
    with torch.no_grad():
        exec(compile(EDIT, "<edit>", "exec"), scope)
    if case.model is not model or scope.get("model") is not model:
        raise ValueError("Edit the supplied model in place without reloading or replacing it")
    return case.save_patch(Path(output_dir) / "fix.safetensors")
""".encode("utf-8")


@contextmanager
def workspace(code):
    """Only this file enters the test snapshot. Keep the live workspace untouched."""
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary).resolve()
        (directory / FILENAME).write_bytes(source(code))
        yield directory
