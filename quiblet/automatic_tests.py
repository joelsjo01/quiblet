"""Bounded public feedback for the training-case harness comparison.

The host recognizes a declaration, never imports a student's module, and never
chooses a submission. Both arms archive the same evidence for later replay.
"""

import io
import re
import tokenize

from . import research_investigator as flow
from .cases import verified_bytes

MAX_AUTOMATIC_TESTS = 4
_MAX_FILES = 16
_MAX_BYTES = 128 * 1024


def enabled(meta, config):
    """Keep automatic observations out of teacher examples and policy gradients."""
    automatic = meta.get("automatic_tests", False)
    screen = config.get("feedback_screen", False)
    if type(automatic) is not bool or type(screen) is not bool or (automatic and not screen):
        raise ValueError("Invalid automatic test flag")
    if screen:
        team = config["team"]
        if (
            meta.get("actor") != "student"
            or meta.get("assisted") is not automatic
            or meta.get("split") != "train"
            or meta.get("capture") is not False
            or meta.get("start_turn") != 0
            or config.get("learning_offline") is not True
            or team.get("opening") != "workspace"
            or not team.get("continuity", {}).get("track_patches")
        ):
            raise ValueError(
                "Automatic feedback requires a fresh offline training comparison with explicit assistance"
            )
        return True
    return False


def declares_strategy(data):
    """Recognize top-level functions, including broken drafts, without compiling them."""
    try:
        stream = io.StringIO(data.decode("utf-8-sig"), newline=None)
        tokens = tokenize.generate_tokens(stream.readline)
        for token in tokens:
            if token.start[1] == 0 and token.type == tokenize.NAME and token.string == "def":
                if next(tokens).string == "investigate" and next(tokens).string == "(":
                    return True
    except (UnicodeError, SyntaxError, tokenize.TokenError, StopIteration):
        pass
    return False


def scan(directory, previous, sources, *, recorded=None):
    """Read bounded, hash-checked source. Audit uses only the historical archive."""
    archive = directory / "candidate-sources"
    if recorded is None:
        archive.mkdir(mode=0o700, exist_ok=True)
    if archive.is_symlink() or not archive.is_dir():
        raise ValueError("Missing or unsafe candidate archive")
    order = sorted(sources, key=lambda p: (previous.get(p) == sources[p], p != "method.py", p))
    sizes, strategies = {}, []
    for name in order[:_MAX_FILES]:
        sha = sources[name]
        if not re.fullmatch("[0-9a-f]{64}", sha):
            raise ValueError("Invalid Python source identity")
        target = archive / sha
        if recorded is None:
            path = flow.relative_file(directory / "workspace", name)
            sizes[name] = path.stat().st_size
            if sizes[name] <= _MAX_BYTES and not target.exists():
                with target.open("xb") as out:
                    out.write(verified_bytes(path, sha))
        else:
            sizes[name] = recorded["sizes"][name]
        if type(sizes[name]) is not int or sizes[name] < 0:
            raise ValueError("Invalid source size")
        if sizes[name] > _MAX_BYTES:
            continue
        if target.stat().st_size != sizes[name]:
            raise ValueError("Archived Python source size changed")
        if not name.startswith(("case:", "workspace:")) and declares_strategy(verified_bytes(target, sha)):
            strategies.append(name)
    skipped = len(sources) - len(sizes) + sum(size > _MAX_BYTES for size in sizes.values())
    return {"sizes": sizes, "strategies": strategies, "skipped": skipped}


def choose(turns, sources, strategies):
    """At most one test per changed Python tree, including revisions to helpers."""
    automatic = [t for t in turns if "automatic_test" in t]
    if len(automatic) >= MAX_AUTOMATIC_TESTS or not strategies:
        return None
    if any(t["python_sources"] == sources for t in automatic):
        return None
    return {"action": "test", "strategy": strategies[0]}
