"""Run one Bonsai investigator with durable tools, context and independently auditable evidence."""

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import resource
import time
import zipfile

from . import investigator as gen
from . import research_investigator as flow
from . import continuity
from .public_scores import MAX_PAGE_ROWS, VIEWS
from .supervision import ControlledInterrupt, CycleDetector, ExecutionControl, fingerprint
from .team_memory import (ArtifactStore, compact_briefing_refs, load_encoder, project_context,
                          rebuild_context, segment_projection)
from .team_prompts import system_prompt, task_message as role_task, guide_catalog, read_guide


ROOT = Path(__file__).resolve().parents[1]
MAX_PUBLISHED_TEXT_BYTES = 16 << 20
EXCLUSIVE = ("benchmark", "test", "finish", "stop")
ACTIVITY_ACTIONS = {"write", "edit", "python", "run", "terminal", "benchmark", "test", "research", "publish"}


def team_tools(role="lead", config=None):
    if role != "lead":
        raise ValueError("Only the solo investigator can act")
    tools = flow.native_tools()
    offline = (config or {}).get("learning_offline", False)
    if offline:
        tools = [t for t in tools if t["function"]["name"] != "research"]
    text, optional = {"type": "string", "minLength": 1}, {"type": "string"}
    ordinal = {"type": "integer", "minimum": 0}
    page = flow.page_length_schema()
    for tool in tools:
        function = tool["function"]
        if function["name"] == "research":
            function["description"] = ("Search the public web, read a page, save a public file or install a package in this workspace. "
                "Use search WORDS, papers WORDS, read https://... [offset=N length=N], download https://... as relative/path, "
                "or package NAME[==VERSION]. Read the returned sources and limitations. Use search (the separate tool) for your own history.")
        if function["name"] == "read":
            function["description"] = ("Read a text file page. Use case:lab.py or workspace:method.py, or an existing permitted absolute path. Directories use list. No parent traversal or symlinks.")
        if function["name"] == "inspect":
            function["description"] = "Read captured stdout or stderr. Give either a command number (python/run/terminal) or a test number (strategy execution)."
            params = function["parameters"]
            params["properties"]["test"] = ordinal
            params["required"].remove("command")
            params["oneOf"] = [{"required": ["command"]}, {"required": ["test"]}]
        if function["name"] == "test":
            function["parameters"]["properties"]["limit"] = {"type": "integer", "minimum": 1}
            function["description"] = ("Run investigate(case_dir, output_dir) from your saved Python file. "
                                       "Return public scores and a test number for scores(test=N) and finish(test=N). "
                                       "Omit limit for both full splits, or select the first N per split. Call alone.")
        if function["name"] in ("write", "edit", "run", "test"):
            function["description"] = function["description"].replace(" Relative paths only.", "")
            function["description"] += " Use a workspace filename, workspace: alias or absolute workspace path."
    entries = [
        ("list", "List files in the workspace (default) or case:. Accepts relative workspace directories and permitted absolute directories.",
         {"path": text, "offset": ordinal}),
        ("guide", "Load focused technical guidance relevant to your work; available guides are listed in your instructions.",
         {"name": {"type": "string", "enum": [g["name"] for g in guide_catalog()
                                                if not offline or g["name"] != "methods"]}}),
        ("remember", "Save or replace your working note. Older versions can be retrieved. Optionally cite comma-separated artifact IDs.",
         {"note": text, "evidence": optional}),
        ("recall", "Read immutable evidence or an archived exchange by artifact ID. Authored claims are not established facts.",
         {"id": text, "offset": ordinal, "length": page}),
        ("search", "Search your investigation history and saved evidence. Use scores(id=...) for benchmark questions. Empty query lists history. Use recall for full content.",
         {"query": optional, "offset": ordinal}),
        ("inspect_test", "Read the exact immutable file from a tested workspace. Use a relative path, workspace: alias or absolute shared-workspace path; it resolves inside the selected snapshot.",
         {"test": ordinal, "path": text, "offset": ordinal, "length": page}),
        ("inspect_source", "Read the exact source executed by a python/run command, even if its workspace file has been edited or deleted.",
         {"command": ordinal, "offset": ordinal, "length": page}),
        ("publish", "Preserve a workspace text file as immutable evidence.", {"path": text, "description": text}),
        ("terminal", "One foreground command or pipeline in the workspace. Use $CASE_DIR for inputs. "
         "No cd, && or semicolons. Use python(code=...) for scripts or help for supported commands.", {"command": text}),
        ("find_output", "Search captured stdout or stderr for literal text.", {"command": ordinal,
         "stream": {"type": "string", "enum": ["stdout", "stderr"]}, "query": text, "offset": ordinal}),
    ]
    for name, description, properties in entries:
        tools.append({"type": "function", "function": {"name": name, "description": description,
                      "parameters": {"type": "object", "properties": properties,
                                     "required": list(properties), "additionalProperties": False}}})
    defaults = {"list": ("path", "workspace:"), "search": ("query", ""), "remember": ("evidence", "")}
    for tool in tools:
        params = tool["function"]["parameters"]
        if tool["function"]["name"] in defaults:
            key, default = defaults[tool["function"]["name"]]
            params["properties"][key] = {**params["properties"][key], "default": default}
            params["required"].remove(key)
        if "length" in params["properties"]:
            params["properties"].update(length=page, offset={**ordinal, "default": 0})
            if tool["function"]["name"] == "read" and "read_page_characters" in (config or {}):
                # The default changes only a bare file read. Explicit lengths,
                # next_offset, archived evidence and command logs stay intact.
                params["properties"]["length"] = {**page, "default": config["read_page_characters"]}
            params["required"] = [key for key in params["required"] if key not in ("offset", "length")]
        elif "offset" in params["properties"]:
            params["properties"]["offset"] = {**ordinal, "default": 0}
            params["required"].remove("offset")
    split = {"type": "string", "enum": ["fit", "verify"]}
    benchmark_tools = [
        ("scores", "Read saved public grades. Use test=N for a valid strategy test, result=N for a benchmark, "
         "or neither for baselines. Defaults to fit summary or the benchmark's split. "
         "gains/losses compare original to updated, fixes/newly_wrong compare updated to candidate. "
         "Filter by behavior, page with offset/limit. Use id or row for one question, field for one value. "
         "When rows_file is present, Python can read SCORES_DIR / rows_file.",
         {"test": ordinal, "result": ordinal, "split": split, "behavior": text, "id": text, "row": ordinal, "field": text,
          "view": {"type": "string", "enum": list(VIEWS)},
          "offset": ordinal, "limit": {"type": "integer", "minimum": 1, "maximum": MAX_PAGE_ROWS}}, []),
        ("benchmark", "Call alone with the saved patch path to grade all public fit questions. "
         "With saved baselines, returns losses recovered, gains kept and stable answers broken "
         "as [count, eligible], plus metric changes and a result number for scores.",
         {"patch": text, "split": split, "behavior": text, "size": {"type": "string", "enum": ["half", "full"]},
          "limit": {"type": "integer", "minimum": 1}, "seed": ordinal,
          "ids": {"type": "array", "items": text, "minItems": 1, "uniqueItems": True}}, ["patch"]),
    ]
    for name, description, properties, required in benchmark_tools:
        if name == "benchmark" and (config or {}).get("team", {}).get("continuity", {}).get("track_patches"):
            properties["method"] = {**text, "description": "Optional brief description of how you made this exact patch."}
        tools.append({"type": "function", "function": {"name": name, "description": description,
                      "parameters": {"type": "object", "properties": properties, "required": required,
                                     "additionalProperties": False}}})
    return tools


def execution_outcome(command):
    """Identify repeated failures independent of changing launcher paths."""
    value = {"status": command["status"], "returncode": command.get("returncode"),
             "stdout_sha256": command.get("stdout", {}).get("sha256")}
    if command["status"] == "ok":
        return {**value, "stderr_sha256": command.get("stderr", {}).get("sha256")}
    diagnostic = command.get("error", command["status"])
    path = command.get("stderr", {}).get("path")
    if path:
        page = flow.read_page(path, 0, 4000)
        if page["more"]:
            page = flow.read_page(path, max(0, page["characters"] - 4000), 4000)
        lines = [line.strip().lstrip("| ") for line in page["text"].splitlines() if line.strip()]
        if lines:
            diagnostic = lines[-1]
            for line in reversed(lines):
                name = line.split(":", 1)[0]
                if (name.endswith(("Error", "Exception")) or name in ("KeyboardInterrupt", "SystemExit")) and " " not in name:
                    diagnostic = line
                    break
        diagnostic = diagnostic.replace(str(Path(path).parent), "<execution>")
    return {**value, "diagnostic": diagnostic}


def find_output(commands, action):
    """Search in bounded chunks. Offsets match inspect's decoded character stream."""
    index, start, query, stream = (action[k] for k in ("command", "offset", "query", "stream"))
    if not 0 <= index < len(commands) or start < 0 or stream not in ("stdout", "stderr") or not query:
        raise ValueError("Expected an executed command, stdout or stderr, a search string and a nonnegative offset")
    path = Path(commands[index][stream]["path"])
    hits, scanned, tail = [], 0, ""
    with path.open(errors="replace") as log:
        while chunk := log.read(65536):
            content = tail + chunk
            base = scanned - len(tail)
            pos = max(0, start - base)
            while (found := content.find(query, pos)) >= 0:
                hits.append({"offset": base + found, "excerpt": content[max(0, found-90):found+len(query)+120][:420]})
                pos = found + len(query)
                if len(hits) == 8:
                    return {"matches": hits, "next_offset": base + pos}
            scanned += len(chunk)
            tail = content[-(len(query)-1):] if len(query) > 1 else ""
    return {"matches": hits, "next_offset": None}


def recent_commands(turns):
    recent = []
    for turn in reversed(turns):
        for action, obs in reversed(list(zip(turn["actions"], turn["observations"]))):
            if action["action"] not in ("python", "run", "terminal") or type(obs.get("command")) is not int:
                continue
            item = {"command": obs["command"], "source": action.get("path", action["action"]),
                    "status": obs["status"], "stdout_excerpt": obs.get("stdout", {}).get("text", "")[:400]}
            if obs["status"] != "ok":
                item["stderr_excerpt"] = (obs.get("stderr_tail") or obs.get("stderr", {})).get("text", "")[-400:]
            recent.append(item)
            if len(recent) == 4:
                return recent[::-1]
    return recent[::-1]


def atomic_write(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".new")
    with temporary.open("w") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _sources():
    return {str(p.relative_to(ROOT)): gen.sha(p) for p in sorted((ROOT / "quiblet").rglob("*.py"))}


def validate_config(config):
    gen.validate_reasoning_format(config, "qwen")
    gen.long_turn_cache_options(config)
    if "read_page_characters" in config:
        page = config["read_page_characters"]
        if type(page) is not int or not 1 <= page <= flow.MAX_PAGE_CHARACTERS:
            raise ValueError("File read page size must be within the supported character limit")
    if (config.get("action_protocol") != "qwen3_coder" or config.get("response_mode") != "workspace"
            or config.get("generation_policy") != "native_context"):
        raise ValueError("Solo investigations require the native Bonsai workspace protocol")
    if config.get("record_logprobs"):
        raise ValueError("This investigator runs frozen weights and does not record training trajectories")
    team, supervision = config.get("team", {}), config.get("supervision", {})
    if (team.get("mode") != "solo" or config.get("research_policy") != "open_workspace"
            or config.get("research_provider") != "public_web"):
        raise ValueError("Expected the solo investigator with the public research workspace")
    if team.get("opening", "current") not in ("current", "program_first", "workspace"):
        raise ValueError("Unknown investigator opening")
    if (set(team) - {"rebuild_prompt_tokens", "continuity", "opening"} != {"mode", "max_prompt_tokens", "context_rationale"}
            or type(team["max_prompt_tokens"]) is not int or team["max_prompt_tokens"] < 1
            or not isinstance(team["context_rationale"], str) or not team["context_rationale"].strip()):
        raise ValueError("Declare the working-context budget and its rationale")
    if "continuity" in team:
        policy = team["continuity"]
        if ("rebuild_prompt_tokens" not in team or not isinstance(policy, dict)
                or set(policy) - {"test_memory", "rebuild_after_test"} != {"keep_reasoning", "track_patches"}
                or not all(type(policy[k]) is bool for k in ("keep_reasoning", "track_patches"))):
            raise ValueError("Continuity requires a rebuild budget and boolean keep_reasoning and track_patches")
        if policy.get("test_memory", "current") not in ("current", "compact", "detailed"):
            raise ValueError("Unknown test memory policy")
        if type(policy.get("rebuild_after_test", False)) is not bool:
            raise ValueError("rebuild_after_test must be boolean")
    if "rebuild_prompt_tokens" in team and (
            type(team["rebuild_prompt_tokens"]) is not int
            or not 0 < team["rebuild_prompt_tokens"] < team["max_prompt_tokens"]
            or "device_context_tokens" not in config):
        raise ValueError("The context rebuild target must leave headroom within the device-bounded working window")
    seconds = supervision.get("wall_seconds")
    if "device_context_tokens" in config:
        limit = config["device_context_tokens"]
        if type(limit) is not int or limit <= team["max_prompt_tokens"]:
            raise ValueError("Device-bounded solo generation requires room for a reply")
    if (type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0
            or not supervision.get("rationale")):
        raise ValueError("Declare one investigation wall budget and rationale")
    CycleDetector(max_period=supervision["cycle_max_period"], min_repeats=supervision["cycle_repeats"])


def _public_feedback(value):
    """Development scores are public; host/private provenance and paths are not."""
    if isinstance(value, list):
        return [_public_feedback(v) for v in value]
    if not isinstance(value, dict):
        return value
    return {k: _public_feedback(v) for k, v in value.items()
            if k not in {"private_sha256", "private_manifest", "private", "request_path", "receipt_path",
                         "control", "source_archive_sha256"}}


def _cycle_feedback(value):
    """New ledger IDs are not progress when the actual observation is unchanged."""
    if isinstance(value, list):
        return [_cycle_feedback(v) for v in value]
    if isinstance(value, dict):
        if "report_sha256" in value and "rows_file" in value:
            value = {k: v for k, v in value.items() if k not in {"result", "rows_file"}}
        return {k: _cycle_feedback(v) for k, v in value.items()
                if k not in {"artifact", "evidence_artifact", "saved", "turn", "activation"}}
    return value


def public_alias(workspace, bundle, name, *, directory=False):
    """Short, explicit public roots without requiring copied machine paths."""
    root, relative = None, None
    for prefix, candidate in (("case:", bundle), ("workspace:", workspace)):
        if name.startswith(prefix):
            root, relative = Path(candidate).resolve(), name[len(prefix):]
            break
    if root is None:
        if not directory:
            return flow.public_file(workspace, bundle, name)
        requested = Path(name)
        if not requested.is_absolute():
            root, relative = Path(workspace).resolve(), name
        for candidate in (workspace, bundle):
            candidate = Path(candidate).resolve()
            if requested.is_absolute() and requested.is_relative_to(candidate):
                root, relative = candidate, str(requested.relative_to(candidate))
                break
        if root is None:
            raise ValueError("Directory must be inside the public case or workspace; use case: or workspace:")
    if not directory:
        return flow.relative_file(root, relative)
    if Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise ValueError("Directory leaves its public root")
    path = root / relative
    if any(p.is_symlink() for p in (path, *path.parents)) or not path.resolve().is_relative_to(root):
        raise ValueError("Directory links and escapes are forbidden")
    if not path.is_dir():
        raise ValueError("No such public directory")
    return path


def workspace_path(workspace, name):
    """Normalize public file coordinates; the operation checks its actual root.

Snapshot readers use the same coordinates but read their immutable snapshot,
never the current workspace. No input is resolved before traversal validation.
"""
    root = Path(workspace).resolve()
    if not isinstance(name, str) or not name or name.startswith("case:"):
        raise ValueError("Use a shared-workspace file; the public case is read-only")
    if name.startswith("workspace:"):
        name = name[len("workspace:"):]
        if Path(name).is_absolute():
            raise ValueError("workspace: must be followed by a relative path")
    path = Path(name)
    if ".." in path.parts:
        raise ValueError("Parent traversal is forbidden")
    if path.is_absolute():
        if not path.is_relative_to(root):
            raise ValueError("File path is outside the shared workspace")
        path = path.relative_to(root)
    if str(path) == ".":
        raise ValueError("Expected a workspace file, not its root directory")
    return path.as_posix()



class Team:
    def require_case(self, *, resume, exploratory):
        from .causal_case import load_private, require_qualification, validate_public_case
        if exploratory:
            private, _ = load_private(self.case / "private.json")
            if Path(private["bundle"]).resolve() != self.case / "bundle":
                raise ValueError("The exploratory case does not match its registered public bundle")
        elif resume:
            validate_public_case(self.case / "bundle")
        else:
            require_qualification(self.case / "private.json")

    def __init__(self, config, model, case, output, *, seed=1,
                 execution_interpreter=None, inference_interpreter=None, resume=False, exploratory=False):
        self.output = Path(output).resolve()
        self.config_path, self.model, self.case = (Path(p).resolve() for p in (config, model, case))
        self.config = gen.read(self.config_path)
        validate_config(self.config)
        if exploratory != (self.config.get("study_kind") == "exploratory_improvement"):
            raise ValueError("The exploratory launcher and its task configuration must agree")
        self.seed = seed
        self.execution_interpreter = str(Path(execution_interpreter or ROOT / ".venv/bin/python").absolute())
        self.inference_interpreter = str(Path(inference_interpreter or ROOT / ".venv-mlx/bin/python").absolute())
        source_bundle = self.case / "bundle"
        self.bundle, self.workspace = self.output / "case", self.output / "workspace"
        if not (self.case / "private.json").is_file() or not source_bundle.is_dir():
            raise ValueError("A prepared public bundle and private provenance are required")
        self.require_case(resume=resume, exploratory=exploratory)
        if resume:
            if not self.output.is_dir():
                raise ValueError("No investigator checkpoint to resume")
        else:
            self.output.mkdir(parents=True, exist_ok=False)
        self.lock = (self.output / "LOCK").open("a+")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock.close()
            raise ValueError("Another controller owns this investigator session") from None
        self.started, self.cpu_before = time.monotonic(), self._cpu()
        self.encoders, self.cycles = {}, {}
        try:
            if resume:
                self.record = gen.read(self.output / "session.json")
                self._resume()
            else:
                self.workspace.mkdir()
                from .causal_case import validate_public_case
                from .research_workspace import copy_public_tree
                copy_public_tree(source_bundle, self.bundle)
                manifest_hash = gen.read(self.case / "private.json")["bundle_sha256"]
                public_info = validate_public_case(self.bundle, expected=manifest_hash)
                from .score_tools import baseline_exports
                baseline_exports(self.bundle, self.output / "public-scores")
                files = _sources()
                with zipfile.ZipFile(self.output / "source.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
                    for name in files:
                        archive.write(ROOT / name, name)
                    archive.write(self.config_path, "config.json")
                self.record = {
                    "session_type": "solo_v1", "phase": "developing", "kind": "qwen", "seed": seed,
                    "paid_usd": 0, "model_directory": str(self.model), "config_sha256": gen.sha(self.config_path),
                    "model_manifest_sha256": gen.sha(self.model / "quiblet-manifest.json"),
                    "sources": files, "source_archive_sha256": gen.sha(self.output / "source.zip"),
                    "case_directory": str(self.case), "bundle_files": {**public_info["files"], "case.json": manifest_hash},
                    "private_sha256": gen.sha(self.case / "private.json"), "action_protocol": "qwen3_coder",
                    "execution_interpreter": self.execution_interpreter, "inference_interpreter": self.inference_interpreter,
                    "deadline_unix_seconds": time.time() + self.config["supervision"]["wall_seconds"],
                    "active_role": "lead", "activation": 0,
                    "memories": {}, "role_history": {"lead": []}, "activity": [],
                    "turns": [], "generations": [], "commands": [], "research": [], "tests": [],
                    "test_evidence": {},
                    "selection": None, "interruptions": [], "recoveries": [], "pending": None,
                    "active_wall_seconds": 0, "cpu": {}, "resume_count": 0,
                    "cycle_states": {},
                    "briefings": [],
                    "interpretation": "Frozen solo investigator on a development case.",
                }
                self.record["research_policy"] = "open_workspace"
                if exploratory:
                    self.record["study_kind"] = self.config["study_kind"]
                    self.record["interpretation"] = "Exploratory capability improvement on an unqualified pair."
            self.prior_wall = self.record["active_wall_seconds"]
            self.prior_cpu = dict(self.record["cpu"])
            for role, state in self.record["cycle_states"].items():
                detector = CycleDetector(max_period=1 if role.startswith("execution:") else self.config["supervision"]["cycle_max_period"],
                                         min_repeats=self.config["supervision"]["cycle_repeats"])
                detector.history, detector.count = state["history"], state["count"]
                self.cycles[role] = detector
            self.store = ArtifactStore(self.output / "artifacts")
            self.control = ExecutionControl(stop_path=self.output / "STOP", interrupt_path=self.output / "INTERRUPT",
                                            deadline_unix_seconds=self.record["deadline_unix_seconds"])
            self.control.outside(self.workspace)
            self.actions = flow.WorkspaceActions(output=self.output, workspace=self.workspace, bundle=self.bundle,
                private_manifest=self.case / "private.json", record=self.record,
                execution_interpreter=self.execution_interpreter, control=self.control,
                handle_control=self.handle_control, save=self.save, research_provider=self.config["research_provider"],
                research_policy=self.config["research_policy"], scores_directory=self.output / "public-scores")
            self.save()
        except BaseException:
            self.lock.close()
            raise

    @staticmethod
    def _cpu():
        own, children = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
        return {"parent_user_seconds": own.ru_utime, "parent_system_seconds": own.ru_stime,
                "children_user_seconds": children.ru_utime, "children_system_seconds": children.ru_stime}

    def save(self):
        self.record["active_wall_seconds"] = self.prior_wall + time.monotonic() - self.started
        self.record["wall_seconds"] = self.record["active_wall_seconds"]
        current = self._cpu()
        self.record["cpu"] = {k: self.prior_cpu.get(k, 0) + current[k] - self.cpu_before[k] for k in current}
        self.record["cycle_states"] = {r: {"history": d.history, "count": d.count} for r, d in self.cycles.items()}
        atomic_write(self.output / "session.json", self.record)

    def guard(self):
        if _sources() != self.record["sources"] or gen.sha(self.config_path) != self.record["config_sha256"]:
            raise ValueError("Source or configuration changed during the investigation")
        if (flow.tree_identity(self.bundle, immutable=True) != self.record["bundle_files"]
                or gen.sha(self.case / "private.json") != self.record["private_sha256"]):
            raise ValueError("Case changed during the investigation")
        if gen.sha(self.model / "quiblet-manifest.json") != self.record["model_manifest_sha256"]:
            raise ValueError("Investigator manifest changed")

    def _resume(self):
        row = self.record
        if row.get("session_type") != "solo_v1" or row.get("phase") not in ("paused", "failed"):
            raise ValueError("Only a paused or failed unsubmitted investigator checkpoint can resume")
        if row.get("selection") is not None or row.get("pending") is not None:
            raise ValueError("Uncertain in-flight work requires reconciliation; it is never automatically replayed")
        if (row["seed"] != self.seed or row["model_directory"] != str(self.model)
                or row["case_directory"] != str(self.case)
                or row["execution_interpreter"] != self.execution_interpreter
                or row["inference_interpreter"] != self.inference_interpreter):
            raise ValueError("Resume identities differ from the saved team")
        self.guard()
        if (self.output / "STOP").exists() or (self.output / "PAUSE").exists():
            raise ValueError("Remove the host STOP/PAUSE request before explicitly resuming")
        row.update(phase="developing", resume_count=row["resume_count"] + 1)
        row.pop("error", None)
        # The original deadline, artifacts, histories and all costs are retained.

    def handle_control(self, event, turn, operation):
        self.record["interruptions"].append({**event, "turn": turn, "operation": operation,
                                             "role": self.record["active_role"], "activation": self.record["activation"]})
        if event["scope"] == "session":
            self.record.update(phase="stopped", termination=event["reason"])

    def notice_indices(self, role):
        return [i for i, row in enumerate(self.record["interruptions"])
                if row["operation"] == "between_turns" and row["scope"] == "operation"
                and row["role"] == role and row["activation"] == self.record["activation"]]

    def refs(self, text):
        refs = [item.strip() for item in text.split(",") if item.strip()]
        self.store.validate_refs(refs)
        return refs

    def active_tools(self, role):
        return team_tools(role, self.config)

    def context_time(self):
        return time.time()

    def pinned(self, role, now=None):
        if now is None:
            now = self.context_time()
        task = role_task(self.bundle, self.workspace, role, self.config)
        note = self.record["memories"].get(role)
        if note:
            note = {**note, "evidence": note["evidence"][-12:]}
        # Recent exchange references are chronological; search also reaches all
        # older artifacts by literal text. Store index ordering is content-based.
        index = {"recent_exchanges": [r["exchange"] for r in self.record["turns"][-6:]],
                 "retrieval": "search(query, offset) retrieves prior public evidence, including failed work"}
        briefing = {"role": role, "activity": self.record["activity"][-12:],
                    "command_index": recent_commands(self.record["turns"]),
                    "host_notices": [{k: self.record["interruptions"][i][k] for k in ("reason", "scope", "message")}
                                     for i in self.notice_indices(role)],
                    "memory": note, "public_artifact_index_page": index,
                    "tested_candidates": [{"test": i, "valid": t["valid"], "strategy": t["strategy"],
                                           "evidence": self.record["test_evidence"].get(str(i), [])}
                                          for i, t in enumerate(self.record["tests"])][-12:],
                    "snapshot_unix_seconds": now,
                    "deadline_unix_seconds": self.record["deadline_unix_seconds"],
                    "remaining_wall_seconds_at_snapshot": max(0, int(self.record["deadline_unix_seconds"] - now))}
        if self.record["recoveries"] and self.record["recoveries"][-1]["turn"] == len(self.record["turns"]) - 1:
            last = self.record["recoveries"][-1]
            briefing["loop_notice"] = {"turn": last["turn"], "evidence": last["evidence"]["id"],
                "message": "The supervisor detected repetition on the last turn. Use recall on the evidence ID for details."}
        policy = self.config["team"].get("continuity")
        if "learning_max_turns" in self.config:
            briefing["turns_left"] = self.config["learning_max_turns"] - len(self.record["turns"])
        if policy:
            turns = self.record["turns"]
            continuity.compact_briefing(briefing, turns, turns[-1].get("patch_versions") if turns else {},
                                        track_patches=policy["track_patches"],
                                        test_memory=continuity.test_memory_policy(policy, self.record, len(turns)),
                                        workspace_tests=self.record["tests"] if self.workspace_view else None)
        elif "device_context_tokens" in self.config:
            compact_briefing_refs(briefing)
        return [{"role": "system", "content": system_prompt(self.config)}, task,
                {"role": "user", "content": "CURRENT INVESTIGATION\n" + json.dumps(briefing, ensure_ascii=False)}]

    @property
    def workspace_view(self):
        team = self.config["team"]
        return team.get("opening") == "workspace" and team.get("continuity", {}).get("track_patches", False)

    def context(self, role):
        key = role
        if key not in self.encoders:
            self.encoders[key] = load_encoder(self.model, self.config, self.active_tools(role))
        exchanges = self.record["role_history"][role]
        briefing = next((b for b in reversed(self.record["briefings"])
                         if b["activation"] == self.record["activation"]), None)
        team = self.config["team"]
        now = self.context_time()
        if policy := team.get("continuity"):
            exchanges = continuity.history_view(exchanges, self.record["turns"], policy, now,
                                                self.record["deadline_unix_seconds"],
                                                max_turns=self.config.get("learning_max_turns"), workspace=self.workspace_view)
        options = {"encode": self.encoders[key], "max_prompt_tokens": team["max_prompt_tokens"]}
        rebuild_target = team.get("rebuild_prompt_tokens")
        notices = self.notice_indices(role)
        recovery = self.record["recoveries"][-1] if self.record["recoveries"] else None
        refresh = (briefing is None or notices != briefing["notice_indices"]
                   or self.record.get("harness_diagnostic", {}).get("turns") == len(exchanges)
                   or continuity.rebuild_after_test(policy, self.record["turns"][-1] if exchanges else None)
                   or recovery is not None and recovery["turn"] + 1 >= briefing["turn"])
        if not refresh:
            if rebuild_target is None:
                projection = project_context(briefing["messages"], exchanges, **options,
                                             compact_workspace="device_context_tokens" in self.config)
                omitted = projection[1]["omitted_exchange_ids"]
                refresh = bool(omitted and omitted != briefing["omitted_at_refresh"])
            else:
                projection = segment_projection(briefing["messages"], exchanges, len(briefing["omitted_at_refresh"]),
                                                briefing["history_forms"], **options)
                refresh = projection is None
        if refresh:
            pinned = self.pinned(role, now)
            added = {}
            if rebuild_target is None:
                projection = project_context(pinned, exchanges, **options,
                                             compact_workspace="device_context_tokens" in self.config)
            else:
                forms, projection = rebuild_context(pinned, exchanges, **options, rebuild_prompt_tokens=rebuild_target)
                added["history_forms"] = forms
            briefing = {"id": len(self.record["briefings"]), "role": role, "activation": self.record["activation"],
                        "turn": len(self.record["turns"]), "messages": pinned, "notice_indices": notices,
                        "omitted_at_refresh": projection[1]["omitted_exchange_ids"], **added}
            self.record["briefings"].append(briefing)
        self.current_briefing = briefing["id"]
        if policy:
            projection[1]["presented_at"] = now
        return projection

    def execute(self, action, turn, role):
        name = action["action"]
        if name not in {t["function"]["name"] for t in self.active_tools(role)} or role != self.record["active_role"]:
            raise ValueError("Action is unavailable to the active role")
        if name in ("write", "edit", "run", "test", "publish", "inspect_test"):
            field = "strategy" if name == "test" else "path"
            action = {**action, field: workspace_path(self.workspace, action[field])}
        if name == "guide":
            return read_guide(action["name"])
        if name == "scores":
            from .score_tools import lookup
            previous = {row["turn"]: row["observations"][0] for row in self.record["turns"]
                        if row["actions"] and row["actions"][0]["action"] == "benchmark"
                        and "result" in row["observations"][0]}
            return lookup(self.output / "public-scores", action, previous, self.record["tests"])
        if name == "benchmark":
            from .public_patch import run_patch_benchmark
            from .score_tools import benchmark_observation, candidate_file, candidate_rows
            action = {**action, "patch": workspace_path(self.workspace, action["patch"])}
            action.pop("method", None)  # Only the weight file and sampling options go to the evaluator.
            directory = self.output / "benchmarks" / str(turn)
            try:
                report = run_patch_benchmark(self.bundle, self.workspace, action, directory,
                                             interpreter=self.execution_interpreter, control=self.control,
                                             private_manifest=self.case / "private.json",
                                             episode_cache="learning" in self.record)
            except ControlledInterrupt as error:
                self.handle_control(error.evidence, turn, "benchmark")
                return {"status": "not_executed", "reason": error.evidence["reason"]}
            try:
                gen.write(self.output / "public-scores" / candidate_file(turn), candidate_rows(self.bundle, report))
            except OSError as error:
                raise ValueError("The host could not save these public scores") from error
            return benchmark_observation(report, turn, directory / "result.json")
        if name == "edit":
            return flow.write_workspace_file(self.workspace, action, show_mismatch=True)
        if name == "find_output":
            return find_output(self.record["commands"], action)
        if name == "read":
            return flow.read_page(public_alias(self.workspace, self.bundle, action["path"]), action["offset"], action["length"])
        if name == "list":
            directory = public_alias(self.workspace, self.bundle, action["path"], directory=True)
            entries = sorted(directory.iterdir(), key=lambda p: p.name)
            prefix = action["path"].rstrip("/")
            page = [{"name": p.name, "path": prefix + ("" if prefix.endswith(":") else "/") + p.name,
                     "type": "blocked_link" if p.is_symlink() else "directory" if p.is_dir() else "file",
                     "bytes": p.lstat().st_size} for p in entries[action["offset"]:action["offset"] + 100]]
            end = action["offset"] + len(page)
            return {"entries": page, "total": len(entries), "next_offset": end if end < len(entries) else None}
        if name == "recall":
            return self.store.read(action["id"], action["offset"], action["length"])
        if name == "search":
            return self.store.index(action["query"], action["offset"], limit=10)
        if name == "publish":
            path = flow.relative_file(self.workspace, action["path"])
            if path.stat().st_size > MAX_PUBLISHED_TEXT_BYTES:
                raise ValueError("Text snapshot exceeds the 16 MiB host-memory safeguard. The original remains intact; read pages or publish a focused excerpt.")
            artifact = self.store.publish({"path": action["path"], "sha256": gen.sha(path), "text": path.read_text()},
                                          kind="workspace_snapshot", producer=role, description=action["description"][:240])
            return {"artifact": artifact}
        if name == "inspect_source":
            if action["command"] >= len(self.record["commands"]):
                raise ValueError("No such command")
            command = self.record["commands"][action["command"]]
            source = command.get("script")
            path = Path(source["source"]) if source else Path(command["stdout"]["path"]).parent / "source.py"
            expected = source["sha256"] if source else command["source_sha256"]
            if gen.sha(path) != expected:
                raise ValueError("Executed source changed")
            return flow.read_page(path, action["offset"], action["length"])
        if name == "inspect_test":
            if action["test"] >= len(self.record["tests"]):
                raise ValueError("No such tested snapshot")
            test = self.record["tests"][action["test"]]
            path = flow.relative_file(test["snapshot"], action["path"])
            if gen.sha(path) != test["files"].get(action["path"]):
                raise ValueError("Tested file changed")
            return flow.read_page(path, action["offset"], action["length"])
        if name == "remember":
            note = {"note": action["note"], "evidence": self.refs(action["evidence"]),
                    "status": "model_authored_unverified", "role": role, "turn": turn}
            artifact = self.store.publish(note, kind="memory", producer=role, description=action["note"][:160])
            self.record["memories"][role] = {"excerpt": action["note"][:2400], "artifact": artifact,
                                              "evidence": note["evidence"], "status": note["status"]}
            return {"saved": artifact}
        feedback = _public_feedback(self.actions.execute(action, turn))
        if name == "finish" and "reason" in action:
            self.record["selection_reason"] = action["reason"]
        if name == "test" and feedback.get("valid"):
            selected = flow.select_test(self.record["tests"], feedback["test"])
            sources, omitted, total_bytes = {}, [], 0
            for relative in selected["files"]:
                if relative.endswith(".py") or relative == selected["strategy"]:
                    path = flow.relative_file(selected["snapshot"], relative)
                    size = path.stat().st_size
                    if total_bytes + size <= MAX_PUBLISHED_TEXT_BYTES:
                        sources[relative] = path.read_text(errors="replace")
                        total_bytes += size
                    else:
                        omitted.append(relative)
            artifact = self.store.publish({"test": feedback["test"], "strategy": selected["strategy"],
                                          "files": selected["files"], "python_sources": sources,
                                          "page_with_inspect_test": omitted,
                                          "patch_sha256": selected["patch_sha256"]},
                                         kind="tested_snapshot", producer="host", description=f"Exact executed code for test {feedback['test']}")
            feedback["tested_snapshot"] = artifact
            self.record["test_evidence"][str(feedback["test"])] = [artifact["id"]]
        return feedback

    def work_state(self):
        return fingerprint({"workspace": flow.tree_identity(self.workspace, skip_benchmark_cache=True),
                             "benchmarks": sorted({gen.sha(path) for path in (self.output / "public-scores").glob("result-*.json")}),
                             "tests": sorted({fingerprint({"valid": t["valid"], "patch": t.get("patch_sha256"),
                                 "development": flow.cycle_observation(_public_feedback(t.get("development")))})
                                 for t in self.record["tests"]}),
                             "observations": sorted({fingerprint(execution_outcome(c)) for c in self.record["commands"]}),
                             "research": sorted({r.get("response_sha256", "") for r in self.record["research"]})})

    def recover_loop(self, role, turn, evidence):
        previous = self.record["recoveries"]
        if previous and previous[-1]["turn"] == turn:
            # Multiple observers can recognize the same turn. A second observer
            # is not a second failed attempt at recovery.
            return
        state = self.work_state()
        repeated = any(r["state"] == state for r in previous)
        directory = self.output / ("terminal-recovery" if repeated else f"recovery-{len(previous):03d}")
        directory.mkdir()
        snapshot = directory / "snapshot"
        files = flow.snapshot(self.workspace, snapshot)
        if self.work_state() != state:
            raise ValueError("Work changed while preserving recovery evidence")
        receipt = {"turn": turn, "role": role, "state": state, "snapshot": str(snapshot), "files": files}
        if repeated:
            artifact = self.store.publish(evidence, kind="loop_evidence", producer="host",
                                          description="Repeated stagnation with no change to the preserved work state")
            self.record.update(phase="stopped", termination="repeated_stagnation",
                               terminal_recovery={**receipt, "evidence": artifact})
            return
        artifact = self.store.publish(evidence, kind="loop_evidence", producer="host",
                                      description="Repeated unchanged work; requires a changed approach")
        previous.append({**receipt, "evidence": artifact})

    def repeated_failure(self, role, actions, observations):
        """Watch consecutive executions across intervening reads/edits, not rounds."""
        evidence, outcome = None, None
        for action, observation in zip(actions, observations):
            index = observation.get("command")
            if action["action"] not in ("python", "run", "terminal") or type(index) is not int:
                continue
            command = self.record["commands"][index]
            if command.get("supervision"):
                continue
            outcome = execution_outcome(command)
            detector = self.cycles.setdefault("execution:" + role, CycleDetector(
                max_period=1, min_repeats=self.config["supervision"]["cycle_repeats"]))
            observed = detector.observe("execute", outcome, None)
            evidence = observed if command["status"] != "ok" else None
        if evidence:
            interrupted_turns = {event["turn"] for event in self.record["interruptions"] if event["scope"] == "operation"}
            commands = [json.loads(self.store._load(a["artifact"]["id"])[1])["observation"]["command"]
                        for a in self.record["activity"] if a["action"] in ("python", "run", "terminal")
                        and a["turn"] not in interrupted_turns]
            commands = [index for index in commands if not self.record["commands"][index].get("supervision")]
            return {**evidence, "scope": "repeated_execution_failure", "commands": commands[-evidence["repeats"]:],
                    "outcome": outcome,
                    "interpretation": "Consecutive executions returned the same failure and stdout despite intervening actions. Seek a fresh assessment; no incapability claim."}
        return None

    def generate_turn(self, protocol, turn, role, folder, **options):
        return gen.generate(protocol, self.model, "qwen", self.seed, folder,
                            self.inference_interpreter, **options)

    def after_turn(self):
        """Called only after durable commit, including the updated cycle detectors."""

    def run(self):
        try:
            while self.record["phase"] == "developing":
                self.guard()
                if (self.output / "PAUSE").exists():
                    self.record["phase"] = "paused"
                    break
                turn, role, activation = len(self.record["turns"]), self.record["active_role"], self.record["activation"]
                event = self.control.poll()
                if event:
                    self.handle_control(event, turn, "between_turns")
                    if event["scope"] == "session":
                        break
                messages, projection = self.context(role)
                protocol = self.output / f"protocol-{turn:03d}.json"
                gen.prepare_messages(self.config_path, messages, protocol, tools=self.active_tools(role))
                self.record["pending"] = {"operation": "generation", "turn": turn, "role": role,
                                            "protocol": str(protocol), "started_unix_seconds": time.time()}
                self.save()
                options = {"control": self.control, "sampling_seed": flow.turn_sampling_seed(self.seed, turn)}
                if self.config.get("prefix_cache"):
                    prior = next((r for r in reversed(self.record["turns"]) if r["role"] == role), None)
                    options.update(prefix_cache_directory=self.output / ("prefix-cache-" + role),
                                   prefix_cache_parent=prior["generation"] if prior else None)
                folder = self.output / f"turn-{turn:03d}"
                generation = self.generate_turn(protocol, turn, role, folder, **options)
                self.record["generations"].append(generation)
                prompt_path = folder / "prompt-tokens.json"
                if generation.get("status") != "error" and not generation.get("supervision") and not prompt_path.is_file():
                    raise ValueError("Generation omitted the exact prompt-token evidence; no calls may execute")
                if prompt_path.exists() and fingerprint(gen.read(prompt_path)) != projection["prompt_tokens_sha256"]:
                    raise ValueError("Context projection differs from the actual inference tokenizer")
                self.record["pending"] = {"operation": "dispatch", "turn": turn, "role": role}
                self.save()
                final = generation.get("final_response") or ""
                observations, actions, messages_out = [], [], []
                track = self.config["team"].get("continuity", {}).get("track_patches")
                experiments = {}
                if track:
                    prior = self.record["turns"][-1] if turn else {}
                    versions = prior.get("patch_versions", {})
                    experiments = {"patch_changes": [], "patch_versions": versions}
                workspace_after = None
                completed = generation.get("status") == "response_ready" and generation.get("finish_reason") == "stop"
                extraction_error = (generation.get("status") == "generated" and generation.get("finish_reason") == "stop"
                                    and generation.get("extraction_error") and not generation.get("final_response"))
                failure = not (completed or extraction_error)
                if generation.get("supervision"):
                    self.handle_control(generation["supervision"], turn, "generation")
                    failure = True
                if failure:
                    feedback = {"type": "generation_not_executed", "reason": generation.get("termination_detail", generation.get("finish_reason", generation.get("error"))),
                                "executed_calls": 0, "next": "Review the preserved work and choose a complete new action."}
                    if generation.get("supervision"):
                        feedback["host_notice"] = {k: generation["supervision"][k] for k in ("reason", "scope", "message")}
                    memory_boundary = ("device_context_tokens" in self.config and gen.memory_boundary(generation))
                    if memory_boundary:
                        feedback.update(gen.memory_feedback(folder, generation))
                    observations.append(feedback)
                    messages_out = [{"role": "assistant", "content": final},
                                    {"role": "user", "content": json.dumps(feedback)}]
                    if self.record["phase"] == "developing" and not generation.get("supervision"):
                        if generation.get("finish_reason") == "repetition":
                            self.recover_loop(role, turn, feedback)
                        elif memory_boundary:
                            if turn and gen.memory_boundary(self.record["generations"][-2]):
                                self.record.update(phase="stopped", termination="repeated_device_memory_boundary")
                        else:
                            self.record.update(phase="stopped", termination=generation.get("termination_detail", "generation_failed"))
                else:
                    try:
                        assistant, actions = flow.parse_native_calls(final, turn, tools=self.active_tools(role),
                                                                    exclusive=EXCLUSIVE)
                        assistant["reasoning_content"] = generation.get("reasoning_content", "")
                        messages_out.append(assistant)
                    except (ValueError, TypeError, SyntaxError) as error:
                        feedback = {"type": "action_error", "error": str(error), "executed_calls": 0,
                                    "role": role, "available_tools": [t["function"]["name"] for t in self.active_tools(role)],
                                    "next": "Use the supplied tools. Benchmark, test, finish and stop must be sole calls."}
                        observations.append(feedback)
                        messages_out = [{"role": "assistant", "content": final, "reasoning_content": generation.get("reasoning_content", "")},
                                        {"role": "user", "content": "<tool_response>\n" + json.dumps(feedback) + "\n</tool_response>"}]
                    for i, action in enumerate(actions):
                        before = flow.tree_identity(self.workspace, skip_benchmark_cache=True)
                        self.record["pending"] = {"operation": "action", "turn": turn, "role": role,
                                                    "index": i, "action": action, "before_workspace": before}
                        self.save()
                        if self.record["phase"] != "developing":
                            feedback = {"status": "not_executed", "reason": "Session ended before dispatch"}
                        elif event := self.control.poll():
                            self.handle_control(event, turn, "dispatch")
                            feedback = {"status": "not_executed", "reason": event["reason"]}
                        else:
                            try:
                                feedback = self.execute(action, turn, role)
                            except (ValueError, TypeError, KeyError, SyntaxError, OSError) as error:
                                feedback = {"type": "action_error", "error": type(error).__name__ + ": " + str(error)}
                        if track:
                            workspace_after = (flow.tree_identity(self.workspace, skip_benchmark_cache=True)
                                               if action["action"] in continuity.WRITERS else before)
                            experiments["patch_changes"].extend(continuity.changes(versions, before, None))
                            experiments["patch_changes"].extend(continuity.changes(before, workspace_after, i))
                            versions = {k: v for k, v in workspace_after.items() if k.endswith(".safetensors")}
                            experiments["patch_versions"] = versions
                            if action["action"] == "benchmark" and "result" in feedback:
                                experiments["measurement"] = continuity.measurement(
                                    self.output, self.record["turns"], action, feedback)
                        artifact = self.store.publish({"role": role, "turn": turn, "action": action, "observation": feedback},
                                                      kind="observation", producer=role, description=f"turn {turn}: {action['action']}")
                        if action["action"] == "test" and feedback.get("valid"):
                            self.record["test_evidence"].setdefault(str(feedback["test"]), []).append(artifact["id"])
                        if (action["action"] in ACTIVITY_ACTIONS and feedback.get("type") != "action_error"
                                and feedback.get("status") != "not_executed"):
                            self.record["activity"].append({"turn": turn, "role": role,
                                                            "action": action["action"], "artifact": artifact})
                        feedback = {**feedback, "evidence_artifact": artifact}
                        observations.append(feedback)
                        messages_out.append({"role": "tool", "content": json.dumps(feedback, ensure_ascii=False),
                                             "tool_call_id": assistant["tool_calls"][i]["id"], "name": action["action"]})
                        atomic_write(self.output / f"action-{turn:03d}-{i:03d}.json",
                                     {"action": action, "observation": feedback, "role": role, "turn": turn})
                        self.record["pending"] = {"operation": "committing_turn", "turn": turn, "role": role}
                        self.save()
                if self.workspace_view:
                    # Preserve the version we actually observed, even across a pause or rebuild.
                    if workspace_after is None:
                        workspace_after = flow.tree_identity(self.workspace, skip_benchmark_cache=True)
                    experiments["python_sources"] = {k: v for k, v in workspace_after.items() if k.endswith(".py")}
                exchange = self.store.publish({"role": role, "turn": turn, "activation": activation,
                                               "messages": messages_out, **experiments},
                                              kind="exchange", producer=role, description=f"{role} turn {turn}, activation {activation}")
                self.record["role_history"][role].append({"id": exchange["id"], "messages": messages_out, "activation": activation})
                self.record["turns"].append({"turn": turn, "role": role, "activation": activation,
                    "briefing": self.current_briefing,
                    "protocol": str(protocol), "protocol_sha256": gen.sha(protocol), "context": projection,
                    "prompt_tokens_sha256": projection["prompt_tokens_sha256"], "generation": str(folder / "generation.json"),
                    "generation_sha256": gen.sha(folder / "generation.json"), "exchange": exchange,
                    "actions": actions, "observations": observations, **experiments})
                self.record["pending"] = None
                externally_interrupted = any(r["turn"] == turn and r["scope"] == "operation"
                                             for r in self.record["interruptions"])
                if externally_interrupted:
                    # A host intervention starts a fresh failure series; skipped
                    # successful work must never look like consecutive failures.
                    self.cycles.pop("execution:" + role, None)
                if self.record["phase"] == "developing" and not externally_interrupted:
                    evidence = self.repeated_failure(role, actions, observations)
                    if evidence:
                        self.recover_loop(role, turn, evidence)
                boundary_recorded = self.record["recoveries"] and self.record["recoveries"][-1]["turn"] == turn
                if (self.record["phase"] == "developing" and not failure
                        and not externally_interrupted and not boundary_recorded):
                    detector = self.cycles.setdefault(role, CycleDetector(
                        max_period=self.config["supervision"]["cycle_max_period"],
                        min_repeats=self.config["supervision"]["cycle_repeats"]))
                    comparable = flow.cycle_observation(_cycle_feedback(observations))
                    if workspace_after is None:
                        workspace_after = flow.tree_identity(self.workspace, skip_benchmark_cache=True)
                    evidence = detector.observe(actions or final, comparable, workspace_after)
                    if evidence:
                        self.recover_loop(role, turn, evidence)
                self.save()
                self.after_turn()
            self.guard()
        except BaseException as error:
            self.record.update(phase="failed", error=type(error).__name__ + ": " + str(error))
            raise
        finally:
            self.save()
            self.lock.close()
        return self.record


def run_team(config, model, case, output, **options):
    return Team(config, model, case, output, **options).run()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("model")
    parser.add_argument("case")
    parser.add_argument("output")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--resume", action="store_true", help="Resume a clean paused checkpoint, preserving its original total deadline")
    parser.add_argument("--execution-interpreter")
    parser.add_argument("--inference-interpreter")
    args = parser.parse_args()
    result = run_team(args.config, args.model, args.case, args.output, seed=args.seed, resume=args.resume,
                      execution_interpreter=args.execution_interpreter, inference_interpreter=args.inference_interpreter)
    print(json.dumps({"phase": result["phase"], "termination": result.get("termination"), "turns": len(result["turns"]),
                      "tests": len(result["tests"]), "selection": result["selection"]}))


if __name__ == "__main__":
    main()
