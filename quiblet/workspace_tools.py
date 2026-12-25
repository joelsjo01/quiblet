"""The investigator's model-visible workspace protocol, in prompt order."""

from .public_scores import MAX_PAGE_ROWS, VIEWS
from .team_prompts import guide_catalog

EXCLUSIVE = ("benchmark", "test", "finish", "stop")
MAX_PAGE_CHARACTERS = 16000


def team_tools(role="lead", config=None):
    """Build fresh schemas. Field order, descriptions and defaults affect tokenization."""
    if role != "lead":
        raise ValueError("Only the solo investigator can act")
    config = config or {}
    offline = config.get("learning_offline", False)
    text = {"type": "string", "minLength": 1}
    string = {"type": "string"}
    ordinal = {"type": "integer", "minimum": 0}
    offset = {**ordinal, "default": 0}
    positive = {"type": "integer", "minimum": 1}
    page = {
        **positive,
        "default": 12000,
        "description": f"Requested Unicode characters. Each reply returns up to {MAX_PAGE_CHARACTERS}. Continue at next_offset.",
    }
    stream = {"type": "string", "enum": ["stdout", "stderr"]}
    split = {"type": "string", "enum": ["fit", "verify"]}
    tools = []

    def add(name, description, properties, required=None, **constraints):
        parameters = {
            "type": "object",
            "properties": properties,
            "required": list(properties) if required is None else required,
            "additionalProperties": False,
            **constraints,
        }
        tools.append(
            {"type": "function", "function": dict(name=name, description=description, parameters=parameters)}
        )

    def add_finish():
        add(
            "finish",
            "Submit a tested strategy by its test number and end the session. Call alone.",
            dict(test=ordinal, reason=string),
            required=["test"],
        )

    def add_stop():
        add("stop", "End the session without a submission. Call alone.", dict(reason=string), required=[])

    def add_retrieval():
        add(
            "recall",
            "Read immutable evidence or an archived exchange by artifact ID. Authored claims are not "
            "established facts.",
            dict(id=text, offset=offset, length=page),
            required=["id"],
        )
        add(
            "search",
            (
                "Find past tool calls and results by text. Empty query lists calls. Excludes search and "
                "recall. Use recall(id) on a match for the original call and result."
                if config.get("edit_study")
                else "Search your investigation history and saved evidence. Use scores(id=...) for benchmark "
                "questions. Empty query lists history. Use recall for full content."
            ),
            dict(query={**string, "default": ""}, offset=offset),
            required=[],
        )

    def add_inspect_test():
        if config.get("edit_probe"):
            add(
                "inspect_test",
                "Read your saved edit.py from an existing test number. No scripts exist before the first test.",
                dict(
                    test=ordinal,
                    path={**text, "default": "edit.py", "enum": ["edit.py"]},
                    offset=offset,
                    length=page,
                ),
                required=["test"],
            )
            return
        add(
            "inspect_test",
            "Read the exact immutable file from a tested workspace. Use a relative path, workspace: alias "
            "or absolute shared-workspace path; it resolves inside the selected snapshot.",
            dict(test=ordinal, path=text, offset=offset, length=page),
            required=["test", "path"],
        )

    def add_inspect(description):
        add(
            "inspect",
            description,
            dict(command=ordinal, stream=stream, offset=offset, length=page, test=ordinal),
            required=["stream"],
            oneOf=[{"required": ["command"]}, {"required": ["test"]}],
        )

    score_options = dict(
        split=split,
        behavior=text,
        id=text,
        row=ordinal,
        field=text,
        view={"type": "string", "enum": list(VIEWS)},
        offset=ordinal,
        limit={**positive, "maximum": MAX_PAGE_ROWS},
    )

    if config.get("edit_study"):
        # One self-contained edit is the unit of execution and replay.
        add(
            "test",
            "Run your Python weight edit on a fresh updated model and measure both public splits. "
            "Supply the entire script body. model, case, torch and Path are ready. Modify model "
            "in place under the supplied no_grad context. The host saves the patch. Call alone.",
            dict(code=text),
        )
        add_finish()
        add(
            "scores",
            "Read public fit or verify grades. Omit test for baselines. Use losses or gains for "
            "the update, fixes or newly_wrong for a measured test. Page with offset and limit.",
            dict(test=ordinal, **score_options),
            required=[],
        )
        if config.get("edit_probe"):
            add(
                "python",
                "Inspect a fresh model using Python. Same model, case, torch and Path as test. "
                "Print results. Changes and files are discarded. No grading or test attempt. Call alone.",
                dict(code=text),
            )
            add_inspect("Read stdout or stderr by python command number or test number.")
        else:
            add(
                "inspect",
                "Read stdout or stderr of an edit by test number.",
                dict(test=ordinal, stream=stream, offset=offset, length=page),
                required=["test", "stream"],
            )
        add_inspect_test()
        add_retrieval()
        add_stop()
        return tools

    guides = [g["name"] for g in guide_catalog() if not offline or g["name"] != "methods"]
    file_page = {**page, "default": config.get("read_page_characters", page["default"])}
    add(
        "python",
        "Execute arbitrary Python in the writable workspace. CASE_DIR and WORKSPACE_DIR are Path "
        "constants. Each call starts a fresh process: files persist, variables do not. Errors and "
        "complete logs remain available.",
        dict(code=text),
    )
    add(
        "write",
        "Create or atomically replace a workspace text file without executing it. Returns the "
        "previous and new hashes. Use edit for one exact text replacement. Use a workspace filename, "
        "workspace: alias or absolute workspace path.",
        dict(path=text, content=string),
    )
    add(
        "edit",
        "Replace exactly one occurrence of old text in a workspace file with new text. Fails without "
        "changing the file if old is missing or ambiguous. Use a workspace filename, workspace: alias "
        "or absolute workspace path.",
        dict(path=text, old=text, new=string),
    )
    add(
        "run",
        "Execute a saved workspace Python script in a fresh process with CASE_DIR and WORKSPACE_DIR. "
        "Reuse and edit your files across calls; Python variables do not persist. Use a workspace "
        "filename, workspace: alias or absolute workspace path.",
        dict(path=text),
    )
    if not offline:
        add(
            "research",
            "Search the public web, read a page, save a public file or install a package in this "
            "workspace. Use search WORDS, papers WORDS, read https://... [offset=N length=N], download "
            "https://... as relative/path, or package NAME[==VERSION]. Read the returned sources and "
            "limitations. Use search (the separate tool) for your own history.",
            dict(query=text),
        )
    add(
        "read",
        "Read a text file page. Use case:lab.py or workspace:method.py, or an existing permitted "
        "absolute path. Directories use list. No parent traversal or symlinks.",
        dict(path=text, offset=offset, length=file_page),
        required=["path"],
    )
    add_inspect(
        "Read captured stdout or stderr. Give either a command number (python/run/terminal) or a test "
        "number (strategy execution)."
    )
    add(
        "test",
        "Run investigate(case_dir, output_dir) from your saved Python file. Return public scores and "
        "a test number for scores(test=N) and finish(test=N). Omit limit for both full splits, or "
        "select the first N per split. Call alone. Use a workspace filename, workspace: alias or "
        "absolute workspace path.",
        dict(strategy=text, limit=positive),
        required=["strategy"],
    )
    add_finish()
    add_stop()
    add(
        "list",
        "List files in the workspace (default) or case:. Accepts relative workspace directories and "
        "permitted absolute directories.",
        dict(path={**text, "default": "workspace:"}, offset=offset),
        required=[],
    )
    add(
        "guide",
        "Load focused technical guidance relevant to your work; available guides are listed in your "
        "instructions.",
        dict(name={"type": "string", "enum": guides}),
    )
    add(
        "remember",
        "Save or replace your working note. Older versions can be retrieved. Optionally cite "
        "comma-separated artifact IDs.",
        dict(note=text, evidence={**string, "default": ""}),
        required=["note"],
    )
    add_retrieval()
    add_inspect_test()
    add(
        "inspect_source",
        "Read the exact source executed by a python/run command, even if its workspace file has been "
        "edited or deleted.",
        dict(command=ordinal, offset=offset, length=page),
        required=["command"],
    )
    add("publish", "Preserve a workspace text file as immutable evidence.", dict(path=text, description=text))
    add(
        "terminal",
        "One foreground command or pipeline in the workspace. Use $CASE_DIR for inputs. No cd, && or "
        "semicolons. Use python(code=...) for scripts or help for supported commands.",
        dict(command=text),
    )
    add(
        "find_output",
        "Search captured stdout or stderr for literal text.",
        dict(command=ordinal, stream=stream, query=text, offset=offset),
        required=["command", "stream", "query"],
    )
    add(
        "scores",
        "Read saved public grades. Use test=N for a valid strategy test, result=N for a benchmark, or "
        "neither for baselines. Defaults to fit summary or the benchmark's split. gains/losses "
        "compare original to updated, fixes/newly_wrong compare updated to candidate. Filter by "
        "behavior, page with offset/limit. Use id or row for one question, field for one value. When "
        "rows_file is present, Python can read SCORES_DIR / rows_file.",
        dict(test=ordinal, result=ordinal, **score_options),
        required=[],
    )
    benchmark = dict(
        patch=text,
        split=split,
        behavior=text,
        size={"type": "string", "enum": ["half", "full"]},
        limit=positive,
        seed=ordinal,
        ids={"type": "array", "items": text, "minItems": 1, "uniqueItems": True},
    )
    if config.get("team", {}).get("continuity", {}).get("track_patches"):
        benchmark["method"] = {
            **text,
            "description": "Optional brief description of how you made this exact patch.",
        }
    add(
        "benchmark",
        "Call alone with the saved patch path to grade all public fit questions. With saved "
        "baselines, returns losses recovered, gains kept and stable answers broken as [count, "
        "eligible], plus metric changes and a result number for scores.",
        benchmark,
        required=["patch"],
    )
    return tools
