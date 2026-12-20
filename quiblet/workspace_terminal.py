"""Foreground terminal pipelines for the offline workspace.

The host starts each stage under Seatbelt and supplies anonymous pipes. It never
interprets user shell text or opens user-selected files. Expansion and redirects
take place inside each isolated stage. Children cannot fork.
"""

import re
import shutil
from pathlib import Path

# Limit the number of simultaneous processes sharing a single worker's RSS budget.
MAX_STAGES = 16
COMMANDS = (
    "awk",
    "basename",
    "cat",
    "cp",
    "cut",
    "diff",
    "dirname",
    "echo",
    "find",
    "grep",
    "head",
    "jq",
    "ls",
    "mkdir",
    "mv",
    "paste",
    "printf",
    "pwd",
    "rg",
    "rm",
    "rmdir",
    "sed",
    "sort",
    "tail",
    "tee",
    "touch",
    "tr",
    "uniq",
    "wc",
)
_WORD = re.compile(r"""(?:'[^']*'|"(?:\\.|[^"\\])*"|\\.|[^\s;&|<>`'"\\])+""", re.DOTALL)
_OPERATORS = {"|", "<", ">", ">>"}
_PIPELINE_HELP = (
    'Use one foreground pipeline per terminal call, e.g. ls "$CASE_DIR". '
    'Split commands into separate calls. "cd", "&&", "||" and ";" are unavailable. '
    'For Python use python(code="print(CASE_DIR)") with the Path constant.'
)


def executable_paths():
    commands = {
        name: path
        for name in COMMANDS
        if (path := shutil.which(name, path="/usr/bin:/bin:/opt/homebrew/bin"))
    }
    # Use the installed Codex rg on machines where Homebrew rg isn't present.
    if "rg" not in commands and (rg := shutil.which("rg")):
        commands["rg"] = str(Path(rg).resolve())
    return commands


def pipeline(command, executables):
    if not isinstance(command, str) or not command.strip() or "\0" in command:
        raise ValueError("terminal needs one nonempty foreground command")
    stages = [{"argv": [], "redirect": {}}]
    redirect = None
    pos = 0
    while pos < len(command):
        char = command[pos]
        if char.isspace():
            if char == "\n" and command[pos:].strip():
                raise ValueError(_PIPELINE_HELP)
            pos += 1
            continue
        if char == "#" and redirect is None:
            if "\n" in command[pos:].rstrip():
                raise ValueError(_PIPELINE_HELP)
            break
        match = _WORD.match(command, pos)
        if match:
            word, pos = match.group(), match.end()
            if word.isdecimal() and pos < len(command) and command[pos] in "<>":
                raise ValueError(
                    "Numbered file descriptor redirects are unavailable. stdout and stderr are recorded separately; use > or >> for output."
                )
            if redirect:
                stages[-1]["redirect"][redirect] = word
                redirect = None
            else:
                stages[-1]["argv"].append(word)
            continue
        op = ">>" if command.startswith(">>", pos) else char
        if op not in _OPERATORS or redirect or command.startswith("||", pos):
            raise ValueError("Unsupported terminal syntax. " + _PIPELINE_HELP)
        pos += len(op)
        if op == "|":
            if not stages[-1]["argv"] or len(stages) >= MAX_STAGES:
                raise ValueError(f"Each pipeline needs 1 to {MAX_STAGES} nonempty foreground stages.")
            stages.append({"argv": [], "redirect": {}})
        else:
            if op in stages[-1]["redirect"] or (
                op in (">", ">>") and {">", ">>"} & stages[-1]["redirect"].keys()
            ):
                raise ValueError("Use one input and one output redirect per stage.")
            redirect = op
    if redirect or any(not stage["argv"] for stage in stages):
        raise ValueError("Incomplete pipeline or redirection")
    for stage in stages:
        name = stage["argv"][0]
        if name == "cd":
            raise ValueError(_PIPELINE_HELP)
        if name not in {*executables, "python", "python3", "help"}:
            raise ValueError(
                "Unknown program "
                + repr(name)
                + ". Use terminal(command='help') for available commands or python for custom tools."
            )
    return stages


def run_stage(stages, programs, paths):
    """Copied verbatim into the isolated interpreter; all input-controlled I/O occurs here."""
    import glob
    import os
    import re
    import runpy
    import signal
    import sys
    import types
    from pathlib import Path

    def expand(raw):
        # Keep quoted operators/whitespace literal; expand only inside this sandbox.
        value, pattern = [], []
        quote = ""
        pos = 0
        while pos < len(raw):
            char = raw[pos]
            pos += 1
            if char in ("'", '"') and (not quote or quote == char):
                quote = "" if quote else char
                continue
            if char == "\\" and quote != "'" and pos < len(raw):
                if not quote or raw[pos] in ('"', "$", "`", "\\", "\n"):
                    char = raw[pos]
                    pos += 1
                    if char == "\n":
                        continue
                    value.append(char)
                    pattern.append(glob.escape(char))
                    continue
            if quote != "'" and char == "$":
                match = re.match(r"\{([A-Za-z_]\w*)\}|([A-Za-z_]\w*)", raw[pos:])
                if match:
                    char = os.environ.get(match[1] or match[2], "")
                    pos += match.end()
                elif raw[pos : pos + 1] == "(":
                    raise ValueError(
                        "Command substitution is unavailable; use Python or another terminal call."
                    )
            value.append(char)
            pattern.append(glob.escape(char) if quote else char)
        value, pattern = "".join(value), "".join(pattern)
        return (sorted(glob.glob(pattern)) or [value]) if glob.has_magic(pattern) else [value]

    stage = stages[int(sys.argv[1])]
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    for operator, raw in stage["redirect"].items():
        matches = expand(raw)
        if len(matches) != 1:
            raise ValueError("Ambiguous redirect: " + raw)
        fd, mode = (0, "rb") if operator == "<" else (1, "ab" if operator == ">>" else "wb")
        with open(matches[0], mode) as stream:
            os.dup2(stream.fileno(), fd)
    name, *args = (arg for raw in stage["argv"] for arg in expand(raw))
    if name == "help":
        print("Programs:", " ".join(sorted([*programs, "python", "python3"])))
        print(
            "One foreground command or pipeline. Quoting, globs, $CASE_DIR, $WORKSPACE_DIR, <, > and >> are supported. "
            "Use separate calls for multiple commands or python for control flow and multiline code."
        )
        return
    if name in programs:
        os.execv(programs[name], [name, *args])

    sys.path[:0] = paths
    if args and args[0] in ("-V", "--version"):
        print("Python", sys.version.split()[0])
        return
    while args and args[0] in ("-u", "-B"):
        args = args[1:]
    main = types.ModuleType("__main__")
    main.CASE_DIR = Path(os.environ["CASE_DIR"]) if "CASE_DIR" in os.environ else None
    main.WORKSPACE_DIR = Path(os.environ["WORKSPACE_DIR"])
    if "SCORES_DIR" in os.environ:
        main.SCORES_DIR = Path(os.environ["SCORES_DIR"])
    sys.modules["__main__"] = main
    if args[:1] == ["-m"] and len(args) >= 2:
        sys.argv = args[1:]
        runpy.run_module(args[1], init_globals=main.__dict__, run_name="__main__", alter_sys=True)
        return
    if args[:1] == ["-c"] and len(args) >= 2:
        name, source, sys.argv = "<string>", args[1], ["-c", *args[2:]]
    elif not args or args[0] == "-":
        name, source, sys.argv = "<stdin>", sys.stdin.buffer.read(), ["-", *args[1:]]
    elif args[0].startswith("-"):
        raise ValueError(
            "Supported Python invocations: python script.py [args], -c 'code', -m module, - or --version."
        )
    else:
        name, sys.argv = args[0], args
        source = Path(name).read_bytes()
        sys.path.insert(0, str(Path(name).resolve().parent))
        main.__file__ = name
    exec(compile(source, name, "exec"), main.__dict__)
