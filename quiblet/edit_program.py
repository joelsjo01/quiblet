"""Package a student's exact Python edit as an ordinary replayable strategy."""

import tempfile
from contextlib import contextmanager
from pathlib import Path

FILENAME = "edit.py"
ATTEMPTS = {4: "four", 6: "six"}


def limit(config):
    """Resolve the same edit budget for dispatch, prompts and independent replay."""
    if not config.get("edit_study"):
        if "edit_tests" in config or "edit_probe" in config:
            raise ValueError("Edit options require the edit workspace")
        return None
    count = config.get("edit_tests", 4)
    if type(count) is not int or count not in ATTEMPTS or type(config.get("edit_probe", False)) is not bool:
        raise ValueError("Expected four or six edit tests and a boolean probe flag")
    return count


def _program(code):
    """Share the exact execution scope. Only an isolated worker compiles the student's code."""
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
"""


def probe_source(code):
    """Run the same script body as a test without publishing a patch or invoking graders."""
    return _program(code) + "\ninvestigate(CASE_DIR, None)\n"


def source(code):
    return (
        _program(code)
        + """    if case.model is not model or scope.get("model") is not model:
        raise ValueError("Edit the supplied model in place without reloading or replacing it")
    return case.save_patch(Path(output_dir) / "fix.safetensors")
"""
    ).encode("utf-8")


@contextmanager
def workspace(code):
    """Only this file enters the test snapshot. Keep the live workspace untouched."""
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary).resolve()
        (directory / FILENAME).write_bytes(source(code))
        yield directory
