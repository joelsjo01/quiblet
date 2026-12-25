"""Check a frozen solo investigation against the original model responses and tool receipts.

The auditor reconstructs the visible evidence, available actions, exact tested
patch and final selection. It never executes submitted Python.
"""

import hashlib
import json
import math
import zipfile
from pathlib import Path

from . import continuity, edit_program, investigator as gen, research_investigator as flow
from .supervision import ControlledInterrupt, canonical_action, fingerprint
from .team_investigator import recent_commands, team_tools, validate_config
from .team_memory import (
    ArtifactStore,
    compact_briefing_refs,
    load_encoder,
    rebuild_context,
    segment_projection,
    token_ids_sha256,
)
from .team_prompts import system_prompt, task_message

ROOT = Path(__file__).resolve().parents[1]
ROLES = ("lead",)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _file(directory, path):
    path = Path(path)
    _require(
        path.is_absolute() and path.is_relative_to(directory), "Investigation receipt path leaves its session"
    )
    return flow.relative_file(directory, str(path.relative_to(directory)))


def _sources(directory, record):
    expected = {
        str(path.relative_to(ROOT)): gen.sha(path) for path in sorted((ROOT / "quiblet").rglob("*.py"))
    }
    _require(record["sources"] == expected, "Frozen team sources differ from current source")
    archive = _file(directory, directory / "source.zip")
    _require(gen.sha(archive) == record["source_archive_sha256"], "Investigation source archive changed")
    with zipfile.ZipFile(archive) as source:
        names = source.namelist()
        _require(
            len(names) == len(set(names)) and set(names) == set(expected) | {"config.json"},
            "Unexpected team source archive contents",
        )
        for name, checksum in {**expected, "config.json": record["config_sha256"]}.items():
            _require(
                hashlib.sha256(source.read(name)).hexdigest() == checksum,
                "Frozen team source/configuration differs: " + name,
            )
        config = json.loads(source.read("config.json"))
    validate_config(config)
    _require(
        record.get("research_policy") == "open_workspace" and record.get("action_protocol") == "qwen3_coder",
        "Session policies differ from the public native workspace",
    )
    case = Path(record["case_directory"])
    _require(
        flow.tree_identity(case / "bundle")
        == record["bundle_files"]
        == flow.tree_identity(directory / "case")
        and gen.sha(case / "private.json") == record["private_sha256"],
        "Primary team case changed",
    )
    return config


def _artifact(store, metadata):
    # Audit a complete structured receipt in one verified read. Repeated public
    # read() pages would reparse the entire envelope for every page.
    actual, content = store._load(metadata["id"])
    _require(actual == metadata, "Incomplete or changed team artifact metadata")
    _require(actual["format"] == "json", "Investigation exchange must contain JSON")
    return json.loads(content)


def _protocol(directory, record, row, config, tools):
    path = _file(directory, row["protocol"])
    _require(gen.sha(path) == row["protocol_sha256"], "Investigation generation protocol changed")
    protocol = gen.read(path)
    _require(
        protocol.get("config") == config
        and protocol.get("config_sha256") == record["config_sha256"]
        and protocol.get("generator_sha256") == record["sources"]["quiblet/investigator.py"],
        "Investigation generation configuration/source differs",
    )
    _require(
        protocol.get("tools") == tools and protocol.get("tools_sha256") == fingerprint(tools),
        "Investigation role tools differ from declared permissions",
    )
    _require(
        protocol.get("messages_sha256") == fingerprint(protocol["messages"]),
        "Investigation protocol message identity differs",
    )
    return protocol


def _generation(directory, record, row, generation, protocol):
    path = _file(directory, row["generation"])
    _require(
        gen.sha(path) == row["generation_sha256"] and gen.read(path) == generation,
        "Investigation generation receipt changed",
    )
    request_path = _file(directory, path.parent / "request.json")
    _require(
        gen.sha(request_path) == generation["request_sha256"], "Investigation generation request changed"
    )
    request = gen.read(request_path)
    _require(
        request.get("protocol") == protocol
        and request.get("protocol_sha256") == row["protocol_sha256"]
        and request.get("generator_sha256") == record["sources"]["quiblet/investigator.py"]
        and request.get("kind") == record["kind"]
        and request.get("seed") == record["seed"],
        "Investigation generation request identity differs",
    )
    episode = record["seed"]
    if "learning" in record:
        meta = record["learning"]
        if row["turn"] < record.get("harness_diagnostic", {}).get("turns", 0):
            from .harness_diagnostics import verify_scripted_call

            episode = verify_scripted_call(record, row["turn"], request, generation, protocol)
        elif row["turn"] >= meta["start_turn"]:
            episode = meta["arm_seed"]
            if meta["actor"] == "teacher":
                _require(
                    "teacher" in generation
                    and meta["assisted"]
                    and generation["teacher"]["answer_sha256"]
                    == hashlib.sha256(generation["final_response"].encode()).hexdigest(),
                    "Teacher provenance differs",
                )
            else:
                _require(
                    meta["actor"] == "student"
                    and "teacher" not in generation
                    and request["learning"] == {"policy": meta["policy"], "capture": meta["capture"]},
                    "Learning policy differs",
                )
        else:
            episode = meta["prefix_seed"]
            _require("teacher" not in generation, "Assisted history in a student snapshot")
    else:
        _require("teacher" not in generation and "learning" not in request, "Undeclared learning generation")
    _require(
        request.get("sampling_seed") == flow.turn_sampling_seed(episode, row["turn"]),
        "Sampling seed differs from the recorded turn",
    )
    if record.get("model_directory") is not None:
        _require(
            Path(request["model_directory"]).resolve() == Path(record["model_directory"]).resolve(),
            "Investigation generation model directory differs",
        )
    if record.get("model_manifest_sha256") is not None:
        _require(
            request.get("model_manifest_sha256") == record["model_manifest_sha256"]
            and request.get("model_manifest")
            == gen.read(Path(record["model_directory"]) / "quiblet-manifest.json"),
            "Investigation generation model identity differs",
        )
    for filename, key in (
        ("raw-response.txt", "raw_sha256"),
        ("final-response.txt", "final_response_sha256"),
        ("reasoning-response.txt", "reasoning_sha256"),
        ("prompt.txt", "prompt_sha256"),
        ("prompt-tokens.json", "prompt_tokens_sha256"),
        ("response-tokens.json", "response_tokens_sha256"),
        ("tokens.jsonl", "token_log_sha256"),
        ("features.safetensors", "features_sha256"),
    ):
        if key in generation:
            _require(
                gen.sha(_file(directory, path.parent / filename)) == generation[key],
                "Investigation generation content changed: " + filename,
            )
    if "token_log_sha256" in generation:
        interrupted = generation["status"] == "error"
        tokens = list(gen.recorded_tokens(path.parent / "tokens.jsonl", interrupted=interrupted))
        _require(
            generation["recorded_generation_tokens"] == len(tokens),
            "Recorded output count differs from the generation log",
        )
        if not interrupted:
            _require(
                gen.read(_file(directory, path.parent / "response-tokens.json")) == tokens,
                "Recorded output tokens differ from the generation log",
            )
    prompt = path.parent / "prompt-tokens.json"
    if prompt.is_file():
        tokens = gen.read(_file(directory, prompt))
        _require(
            token_ids_sha256(tokens) == row["prompt_tokens_sha256"],
            "Investigation worker prompt differs from exact context projection",
        )
        _require(
            len(tokens) == row["context"]["projected_prompt_tokens"],
            "Investigation worker prompt count differs",
        )
    else:
        _require(
            not row["actions"] and (generation.get("status") == "error" or generation.get("supervision")),
            "Accepted team generation lacks worker prompt tokens",
        )
    return path.parent, request


def _context(row, protocol, previous, briefing, projection):
    receipt = row["context"]
    retained, omitted = receipt["retained_exchange_ids"], receipt["omitted_exchange_ids"]
    _require(
        omitted + retained == [exchange["id"] for exchange in previous],
        "Investigation context omitted or invented role exchanges",
    )
    messages = protocol["messages"]
    pinned = briefing["messages"]
    _require(
        messages[: len(pinned)] == pinned, "Investigation pinned prompt differs from its declared briefing"
    )
    projected, measured = projection
    _require(
        projected == messages and measured == receipt,
        "Investigation context projection or exact token evidence differs",
    )
    _require(
        row["prompt_tokens_sha256"] == receipt["prompt_tokens_sha256"],
        "Investigation prompt-token receipts disagree",
    )


def _notice(event):
    return {key: event[key] for key in ("reason", "scope", "message")}


def _interruptions(directory, record):
    events = record["interruptions"]
    _require(isinstance(events, list), "Investigation interruption receipts must be a list")
    for event in events:
        _require(
            event["role"] in ROLES
            and type(event["activation"]) is int
            and event["activation"] >= 0
            and type(event["turn"]) is int
            and 0 <= event["turn"] <= len(record["turns"]),
            "Investigation interruption role/turn identity differs",
        )
        if event["turn"] < len(record["turns"]):
            row = record["turns"][event["turn"]]
            _require(
                event["role"] == row["role"] and event["activation"] == row["activation"],
                "Investigation interruption was attributed to another role activation",
            )
        if event["scope"] == "operation":
            source = _file(directory, event["receipt_path"])
            _require(
                gen.sha(source) == event["request_sha256"]
                and source.read_bytes().decode("utf-8", errors="replace") == event["message"],
                "Investigation interruption message differs from its host request receipt",
            )
    return events


def _briefing(
    row,
    briefings,
    seen,
    active,
    previous,
    encode,
    max_prompt_tokens,
    interruptions,
    recovery,
    *,
    rebuild_prompt_tokens,
    force_refresh=False,
):
    """Bind activation, compaction and explicit host-notice snapshots."""
    index = row["briefing"]
    _require(type(index) is int and 0 <= index < len(briefings), "Unknown team briefing snapshot")
    briefing = briefings[index]
    fields = {
        "id",
        "role",
        "activation",
        "turn",
        "messages",
        "omitted_at_refresh",
        "notice_indices",
        "history_forms",
    }
    _require(
        set(briefing) == fields
        and briefing["id"] == index
        and briefing["role"] == row["role"]
        and briefing["activation"] == row["activation"],
        "Investigation briefing identity differs",
    )
    notices = [
        index
        for index, event in enumerate(interruptions)
        if event["operation"] == "between_turns"
        and event["scope"] == "operation"
        and event["role"] == row["role"]
        and event["activation"] == row["activation"]
        and event["turn"] <= row["turn"]
    ]
    _require(briefing["notice_indices"] == notices, "Investigation briefing host-notice indices differ")
    snapshots = [
        message["content"].split("\n", 1)[1]
        for message in briefing["messages"]
        if message.get("role") == "user" and message["content"].startswith("CURRENT INVESTIGATION\n")
    ]
    _require(
        len(snapshots) == 1
        and json.loads(snapshots[0])["host_notices"] == [_notice(interruptions[i]) for i in notices],
        "Investigation briefing host notices differ from recorded interruptions",
    )
    prior = active.get(row["activation"])
    refresh = (
        prior is None
        or prior["notice_indices"] != notices
        or force_refresh
        or recovery is not None
        and recovery["turn"] + 1 >= prior["turn"]
    )
    projection = None
    if not refresh:
        projection = segment_projection(
            prior["messages"],
            previous,
            len(prior["omitted_at_refresh"]),
            prior["history_forms"],
            encode=encode,
            max_prompt_tokens=max_prompt_tokens,
        )
    if projection is None:
        forms, projection = rebuild_context(
            briefing["messages"],
            previous,
            encode=encode,
            max_prompt_tokens=max_prompt_tokens,
            rebuild_prompt_tokens=rebuild_prompt_tokens,
        )
        _require(
            forms == briefing["history_forms"],
            "Investigation rebuilt history differs from original exchanges",
        )
        _require(
            index == len(seen) and briefing["turn"] == row["turn"],
            "Investigation briefing refresh lacks a new snapshot at its first turn",
        )
        _require(
            briefing["omitted_at_refresh"] == row["context"]["omitted_exchange_ids"],
            "Investigation briefing compaction receipt differs",
        )
        seen.append(index)
        active[row["activation"]] = briefing
    else:
        _require(
            briefing == prior,
            "Investigation briefing changed without activation or new compaction or a host notice",
        )
    return briefing, projection


def _response(generation_directory, generation, row, exchange, tools, config):
    actions, observations, messages = row["actions"], row["observations"], exchange["messages"]
    _require(
        isinstance(actions, list)
        and isinstance(observations, list)
        and isinstance(messages, list)
        and messages,
        "Invalid investigator exchange lists",
    )
    completed = generation.get("status") == "response_ready" and generation.get("finish_reason") == "stop"
    extraction_error = (
        generation.get("status") == "generated"
        and generation.get("finish_reason") == "stop"
        and generation.get("extraction_error")
        and not generation.get("final_response")
    )
    interrupted = not (completed or extraction_error) or generation.get("supervision")
    if interrupted:
        _require(not actions, "Interrupted or incomplete team generation dispatched actions")
        _require(
            not any(message.get("tool_calls") for message in messages),
            "Interrupted team generation invented accepted calls",
        )
        expected = (
            [
                {"role": "assistant", "content": generation.get("final_response") or ""},
                {"role": "user", "content": json.dumps(observations[0])},
            ]
            if observations
            else []
        )
        _require(
            len(observations) == 1
            and observations[0].get("type") == "generation_not_executed"
            and observations[0].get("executed_calls") == 0
            and messages == expected,
            "Interrupted team generation feedback differs",
        )
        notice = _notice(generation["supervision"]) if generation.get("supervision") else None
        _require(
            observations[0].get("host_notice") == notice,
            "Investigation generation host notice differs from its supervision receipt",
        )
        boundary = gen.memory_boundary(generation)
        _require(
            bool(observations[0].get("memory_boundary")) == boundary,
            "Investigation memory boundary differs from the worker receipt",
        )
        if boundary:
            feedback = gen.memory_feedback(generation_directory, generation)
            _require(
                all(observations[0].get(k) == v for k, v in feedback.items()),
                "Memory recovery differs from the original incomplete generation",
            )
        return expected
    _require("raw_sha256" in generation, "Accepted team response lacks original raw evidence")
    # Universal-newline decoding would change CRLF inside a tool argument.
    raw = (generation_directory / "raw-response.txt").read_bytes().decode("utf-8")
    _require(generation.get("finish_reason") == "stop", "Investigation response did not complete naturally")
    try:
        final, reasoning = gen.extract_native_response(
            raw, "stop", config["enable_thinking"], reasoning_format=config.get("reasoning_format")
        )
    except ValueError:
        _require(
            not actions and generation.get("extraction_error") and not generation.get("final_response"),
            "Investigation accepted a response that failed raw extraction",
        )
        final, reasoning = "", generation.get("reasoning_content", "")
    else:
        _require(
            final == generation.get("final_response")
            and reasoning == generation.get("reasoning_content", ""),
            "Investigation final/reasoning content differs from original raw output",
        )
    try:
        assistant, parsed = flow.parse_native_calls(final, row["turn"], tools=tools)
    except ValueError:
        _require(
            not actions and len(observations) == 1 and observations[0].get("type") == "action_error",
            "Rejected team response was recorded as accepted actions",
        )
        _require(
            messages[0] == {"role": "assistant", "content": final, "reasoning_content": reasoning},
            "Rejected team response differs from original output",
        )
        _require(
            len(messages) == 2 and messages[1].get("role") == "user",
            "Rejected team response has unexpected messages",
        )
        feedback = messages[1]["content"]
        if feedback.startswith("<tool_response>\n") and feedback.endswith("\n</tool_response>"):
            feedback = feedback[len("<tool_response>\n") : -len("\n</tool_response>")]
        _require(json.loads(feedback) == observations[0], "Rejected team response feedback differs")
        return [
            {"role": "assistant", "content": final, "reasoning_content": reasoning},
            {"role": "user", "content": messages[1]["content"]},
        ]
    assistant["reasoning_content"] = reasoning
    _require(
        generation.get("status") == "response_ready" and parsed == actions and messages[0] == assistant,
        "Investigation actions/assistant differ from original native response",
    )
    _require(
        len(observations) == len(actions) and len(messages) == len(actions) + 1,
        "Investigation native batch has missing or extra observations",
    )
    # The Qwen template iterates argument dictionaries. Artifact JSON sorts keys
    # for content addressing, so only the original native response establishes
    # the token-significant parameter order. Rebuild host message envelopes too.
    reconstructed = [assistant]
    for call, action, observation, message in zip(
        assistant["tool_calls"], actions, observations, messages[1:], strict=False
    ):
        _require(
            message.get("role") == "tool"
            and message.get("tool_call_id") == call["id"]
            and message.get("name") == action["action"]
            and json.loads(message["content"]) == observation,
            "Investigation tool observation identity/order/content differs",
        )
        reconstructed.append(
            {
                "role": "tool",
                "content": message["content"],
                "tool_call_id": call["id"],
                "name": action["action"],
            }
        )
    return reconstructed


def _references(store, text):
    _require(isinstance(text, str), "Investigation evidence references must be text")
    refs = [value.strip() for value in text.split(",") if value.strip()]
    store.validate_refs(refs)
    return refs


def _tested_snapshot(selected, test_index):
    from .team_investigator import MAX_PUBLISHED_TEXT_BYTES

    sources, omitted, total_bytes = {}, [], 0
    for name in selected["files"]:
        if name.endswith(".py") or name == selected["strategy"]:
            path = flow.relative_file(selected["snapshot"], name)
            size = path.stat().st_size
            if total_bytes + size <= MAX_PUBLISHED_TEXT_BYTES:
                sources[name] = path.read_text(errors="replace")
                total_bytes += size
            else:
                omitted.append(name)
    return {
        "test": test_index,
        "strategy": selected["strategy"],
        "files": selected["files"],
        "python_sources": sources,
        "page_with_inspect_test": omitted,
        "patch_sha256": selected["patch_sha256"],
    }


def _execution(directory, receipt, folder):
    """Verify preserved worker bytes without importing or executing its code."""
    path = _file(directory, folder / "execution.json")
    original = gen.read(path)
    # A run receipt additionally identifies the captured editable script. Those
    # host fields are recorded after the isolated executor writes its receipt.
    _require(
        {key: value for key, value in receipt.items() if key != "script"} == original,
        "Investigation command differs from its isolated execution receipt",
    )
    for name, key in (
        ("source.py", "source_sha256"),
        ("bootstrap.py", "bootstrap_sha256"),
        ("sandbox.sb", "sandbox_profile_sha256"),
    ):
        if key in receipt:
            _require(
                gen.sha(_file(directory, folder / name)) == receipt[key],
                "Investigation execution source or sandbox receipt changed",
            )
    for stream in ("stdout", "stderr"):
        if stream in receipt:
            evidence = receipt[stream]
            path = _file(directory, evidence["path"])
            _require(
                path == folder / (stream + ".txt")
                and gen.sha(path) == evidence["sha256"]
                and path.stat().st_size == evidence["bytes"],
                "Investigation execution output evidence changed",
            )
    return original


def _workspace_path(workspace, name):
    """Independently normalize public path spelling without reading mutable files."""
    _require(isinstance(name, str) and name, "Investigation workspace path must be nonempty text")
    _require(not name.startswith("case:"), "Investigation writable path refers to the read-only case")
    if name.startswith("workspace:"):
        name = name[len("workspace:") :]
        _require(
            name and not Path(name).is_absolute(), "Investigation workspace alias requires a relative path"
        )
    path = Path(name)
    _require(".." not in path.parts, "Investigation workspace path contains parent traversal")
    if path.is_absolute():
        _require(path.is_relative_to(workspace), "Investigation workspace path leaves its permitted root")
        path = path.relative_to(workspace)
    relative = path.as_posix()
    _require(relative not in ("", "."), "Investigation workspace path must identify a file")
    return relative


def _execution_outcome(command, *, probe=False):
    """Reconstruct failure evidence from original streams, not its host summary."""
    outcome = {
        "status": command["status"],
        "returncode": command.get("returncode"),
        "stdout_sha256": command.get("stdout", {}).get("sha256"),
    }
    if command["status"] == "ok":
        if probe:
            return outcome
        return {**outcome, "stderr_sha256": command.get("stderr", {}).get("sha256")}
    diagnostic = command.get("error", command["status"])
    path = command.get("stderr", {}).get("path")
    if path:
        page = flow.read_page(path, 0, 4000)
        if page["characters"] > 4000:
            page = flow.read_page(path, page["characters"] - 4000, 4000)
        lines = [line.strip().lstrip("| ") for line in page["text"].splitlines() if line.strip()]
        if lines:
            diagnostic = lines[-1]
            for line in reversed(lines):
                name = line.partition(":")[0]
                if " " not in name and (
                    name.endswith(("Error", "Exception")) or name in ("KeyboardInterrupt", "SystemExit")
                ):
                    diagnostic = line
                    break
        diagnostic = diagnostic.replace(str(Path(path).parent), "<execution>")
    return {**outcome, "diagnostic": diagnostic}


def _command(directory, action, observation, receipt, index, historical_workspace, *, probe=False):
    from .team_investigator import _public_feedback

    folder = directory / f"command-{index:03d}"
    _execution(directory, receipt, folder)
    source = _file(directory, folder / "source.py").read_bytes().decode("utf-8")
    if action["action"] in ("python", "terminal"):
        field = "command" if action["action"] == "terminal" else "code"
        requested = edit_program.probe_source(action["code"]) if probe else action[field]
        _require(
            "script" not in receipt and source == requested,
            "Investigation executed source differs from the actual model call",
        )
    else:
        script = receipt["script"]
        captured = _file(directory, script["source"])
        _require(
            script["path"] == action["path"]
            and captured == directory / f"command-{index:03d}-script.py"
            and gen.sha(captured) == script["sha256"],
            "Investigation run differs from its immutable script",
        )
        path = historical_workspace / action["path"]
        code = (
            f"import sys\n__file__ = {str(path)!r}\nsys.argv = [__file__]\n"
            f"_quiblet_captured_script_bytes = {captured.read_bytes()!r}\n"
            "exec(compile(_quiblet_captured_script_bytes, __file__, 'exec'), globals())\n"
        )
        _require(source == code, "Investigation run launcher differs from its captured script")
    # A branch copies immutable evidence. Only the original execution's
    # launcher text and public cwd use the old path. All reads stay local.
    expected = _public_feedback(
        flow.execution_feedback({**receipt, "workspace": str(historical_workspace)}, index, probe=probe)
    )
    if "script" in receipt:
        expected["script"] = {key: receipt["script"][key] for key in ("path", "sha256")}
    actual = {key: value for key, value in observation.items() if key != "evidence_artifact"}
    _require(actual == expected, "Investigation command observation differs from executed evidence")


def _observations(directory, row, store):
    """Bind every public observation to its original call and commit receipt."""
    for index, (action, observation) in enumerate(zip(row["actions"], row["observations"], strict=False)):
        evidence = observation.get("evidence_artifact")
        _require(
            isinstance(evidence, dict)
            and evidence.get("kind") == "observation"
            and evidence.get("producer") == row["role"],
            "Missing team observation provenance",
        )
        public = {key: value for key, value in observation.items() if key != "evidence_artifact"}
        _require(
            _artifact(store, evidence)
            == {"role": row["role"], "turn": row["turn"], "action": action, "observation": public},
            "Investigation observation artifact differs from the executed call",
        )
        action_path = _file(directory, directory / f"action-{row['turn']:03d}-{index:03d}.json")
        _require(
            gen.read(action_path)
            == {"action": action, "observation": observation, "role": row["role"], "turn": row["turn"]},
            "Investigation action commit receipt differs",
        )


def _audit_experiments(directory, turns, row, exchange):
    """Reconstruct file versions in call order. Never use the final workspace for prior prompts."""
    versions = turns[-1]["patch_versions"].copy() if turns else {}
    _require(exchange.pop("patch_changes") == row["patch_changes"], "Patch change receipt differs")
    last = -1
    for delta in row["patch_changes"]:
        name, call = delta["path"], delta["call"]
        _require(
            name.endswith(".safetensors")
            and not Path(name).is_absolute()
            and ".." not in Path(name).parts
            and versions.get(name) == delta["before"]
            and delta["before"] != delta["after"],
            "Patch version history differs",
        )
        if call is not None:
            _require(
                type(call) is int
                and last <= call < len(row["actions"])
                and call >= 0
                and row["actions"][call]["action"] in continuity.WRITERS,
                "Invalid patch writer",
            )
            last = call
        if delta["after"] is None:
            versions.pop(name)
        else:
            _require(
                len(delta["after"]) == 64 and all(c in "0123456789abcdef" for c in delta["after"]),
                "Invalid patch SHA-256",
            )
            versions[name] = delta["after"]
    _require(
        exchange.pop("patch_versions") == row["patch_versions"] == versions,
        "Patch versions differ from committed changes",
    )
    if row["actions"] and row["actions"][0]["action"] == "benchmark" and "result" in row["observations"][0]:
        expected = continuity.measurement(directory, turns, row["actions"][0], row["observations"][0])
        _require(
            versions.get(expected["file"]) == expected["sha256"]
            and exchange.pop("measurement") == row["measurement"] == expected,
            "Benchmark summary or measured file version differs",
        )
    else:
        _require("measurement" not in row, "Invented public measurement")


def _briefing_contents(directory, record, row, briefing, replay, config, recovery):
    """Bind a fresh role context to the evidence available before that turn."""
    role, turn = row["role"], row["turn"]
    messages = briefing["messages"]
    deadline = record["deadline_unix_seconds"]
    _require(
        len(messages) == 3
        and messages[:2]
        == [
            {"role": "system", "content": system_prompt(config)},
            task_message(Path(record["case_directory"]) / "bundle", replay.workspace(), role, config),
        ],
        "Investigation briefing role contract or public task differs from frozen sources",
    )
    actual = json.loads(messages[-1]["content"].split("\n", 1)[1])
    expected = {
        "role": role,
        "activity": replay.activity[-12:],
        "command_index": recent_commands(record["turns"][:turn]),
        "host_notices": [_notice(record["interruptions"][index]) for index in briefing["notice_indices"]],
        "memory": (
            {**replay.memories[role], "evidence": replay.memories[role]["evidence"][-12:]}
            if role in replay.memories
            else None
        ),
        "public_artifact_index_page": {
            "recent_exchanges": [item["exchange"] for item in record["turns"][max(0, turn - 6) : turn]],
            "retrieval": "search(query, offset) retrieves prior public evidence, including failed work",
        },
        "tested_candidates": [
            {
                "test": index,
                "valid": record["tests"][index]["valid"],
                "strategy": record["tests"][index]["strategy"],
                "evidence": replay.test_evidence.get(str(index), []),
            }
            for index in replay.tests
        ][-12:],
        "deadline_unix_seconds": deadline,
    }
    if "learning_max_turns" in config:
        expected["turns_left"] = config["learning_max_turns"] - turn
        _require(
            type(actual.get("turns_left")) is int and expected["turns_left"] > 0,
            "Investigation exceeded its declared turn allowance",
        )
    if recovery and recovery["turn"] == turn - 1:
        expected["loop_notice"] = {
            "turn": recovery["turn"],
            "evidence": recovery["evidence"]["id"],
            "message": "The supervisor detected repetition on the last turn. Use recall on the evidence ID for details.",
        }
    if policy := config["team"].get("continuity"):
        previous = record["turns"][:turn]
        workspace = config["team"].get("opening") == "workspace" and policy["track_patches"]
        continuity.compact_briefing(
            expected,
            previous,
            previous[-1].get("patch_versions") if previous else {},
            track_patches=policy["track_patches"],
            test_memory=continuity.test_memory_policy(policy, record, turn),
            workspace_tests=record["tests"][: len(replay.tests)] if workspace else None,
            edit_limit=edit_program.limit(config),
        )
        _require(
            actual["snapshot_unix_seconds"] == row["context"]["presented_at"],
            "Investigation briefing clock differs",
        )
    else:
        compact_briefing_refs(expected)
    _require(
        {
            key: value
            for key, value in actual.items()
            if key not in {"snapshot_unix_seconds", "remaining_wall_seconds_at_snapshot"}
        }
        == expected,
        "Investigation briefing differs from independently replayed assignment, report or evidence state",
    )
    timestamp, remaining = actual["snapshot_unix_seconds"], actual["remaining_wall_seconds_at_snapshot"]
    _require(
        isinstance(timestamp, (float, int))
        and math.isfinite(timestamp)
        and type(remaining) is int
        and remaining >= 0
        and abs(remaining - max(0, int(deadline - timestamp))) <= 1,
        "Investigation briefing wall-time snapshot is inconsistent",
    )


def _edit_receipt(directory, tests, index, code):
    """Verify every edit, including discarded failures, against the saved public evidence."""
    from .score_tools import lookup

    test = tests[index]
    folder = directory / f"test-{index:03d}"
    snapshot = folder / "snapshot"
    expected = hashlib.sha256(edit_program.source(code)).hexdigest()
    _require(
        Path(test["snapshot"]) == snapshot
        and not snapshot.is_symlink()
        and test["files"] == {edit_program.FILENAME: expected}
        and flow.tree_identity(snapshot) == test["files"],
        "Tested edit differs from the investigator's code",
    )
    if not test["valid"]:
        return
    process = gen.read(_file(directory, folder / "development.process.json"))
    log = _file(directory, folder / "development.log")
    _require(
        test["execution"]["status"] == "ok"
        and process == test["development_process"]
        and process["status"] == "ok"
        and process["returncode"] == 0
        and process["log"] == str(log)
        and process["log_sha256"] == gen.sha(log),
        "Edit measurement differs from its public worker receipt",
    )
    # Validate the rows even if the investigator never asked for a score page.
    for split in ("fit", "verify"):
        page = lookup(directory / "public-scores", {"test": index, "split": split}, {}, tests)
        _require(page["coverage"] == "full", "Edit omitted public questions")


class _Replay:
    """Reconstruct scheduler state from verified calls, never from mutable ledgers."""

    def __init__(self, directory, record, store, config):
        self.directory, self.record, self.store = directory, record, store
        self.edit_study = config.get("edit_study", False)
        self.edit_limit = edit_program.limit(config)
        self.edit_probe = config.get("edit_probe", False)
        self.role, self.activation = "lead", 0
        self.activity, self.memories = [], {}
        self.available = set()
        self.tests, self.test_evidence, self.commands, self.research = [], {}, [], []
        self.benchmarks = {}
        self.execution_history = {"lead": []}
        self.action_cycle_history = {"lead": []}

    def workspace(self):
        return self.directory / "workspace"

    def refs(self, text):
        refs = list(dict.fromkeys(_references(self.store, text)))
        _require(
            set(refs) <= self.available, "Investigation evidence references an unpublished or future artifact"
        )
        return refs

    def artifact(self, metadata, kind, producer, payload):
        _require(
            metadata.get("kind") == kind
            and metadata.get("producer") == producer
            and _artifact(self.store, metadata) == payload,
            f"Investigation {kind} artifact differs from actual calls and evidence",
        )
        self.available.add(metadata["id"])
        return metadata

    def inspect(self, action, observation):
        name = action["action"]
        if name == "recall":
            _require(action["id"] in self.available, "Investigation recalled unpublished evidence")
            expected = self.store.read(action["id"], action["offset"], action["length"])
            identity = action["id"]
        elif name == "inspect_test":
            identity = action["test"]
            _require(identity in self.tests, "Investigation inspected a candidate before testing it")
            test = self.record["tests"][identity]
            path = flow.relative_file(test["snapshot"], action["path"])
            _require(
                gen.sha(path) == test["files"].get(action["path"]),
                "Investigation inspected tested snapshot changed",
            )
            expected = flow.read_page(path, action["offset"], action["length"])
        else:
            identity = action["command"]
            _require(identity in self.commands, "Investigation inspected source before command execution")
            command = self.record["commands"][identity]
            path = (
                _file(self.directory, command["script"]["source"])
                if "script" in command
                else _file(self.directory, self.directory / f"command-{identity:03d}" / "source.py")
            )
            checksum = command["script"]["sha256"] if "script" in command else command["source_sha256"]
            _require(gen.sha(path) == checksum, "Investigation inspected executed source changed")
            expected = flow.read_page(path, action["offset"], action["length"])
        _require(
            observation == expected, "Investigation evidence inspection differs from archived original bytes"
        )

    def verify_execution_failure(self, explanation, turn, config):
        repeats = config["supervision"]["cycle_repeats"]
        history = self.execution_history[self.role]
        suffix = history[-repeats:]
        _require(
            len(suffix) == repeats
            and suffix[-1]["turn"] == turn
            and all(item["outcome"]["status"] != "ok" for item in suffix)
            and all(item["outcome"] == suffix[0]["outcome"] for item in suffix),
            "Failure recovery lacks consecutive executions with the same error",
        )
        outcome = suffix[0]["outcome"]
        expected = {
            "reason": "repeated_action_cycle",
            "period_actions": 1,
            "repeats": repeats,
            "start_action": len(history) - repeats,
            "end_action_exclusive": len(history),
            "state_fingerprints": [
                fingerprint({"action": "execute", "observation": outcome, "workspace": None})
            ],
            "scope": "repeated_execution_failure",
            "commands": [item["command"] for item in suffix],
            "outcome": outcome,
            "interpretation": "Consecutive executions returned the same failure and stdout despite intervening actions. Seek a fresh assessment; no incapability claim.",
        }
        _require(
            explanation == expected,
            "Investigation failure recovery differs from its actual eligible commands and canonical outcomes",
        )

    def observe_action_cycle(self, row, generation, boundary):
        """Retain original eligible turns; workspace history stays on disk only at recovery."""
        if (
            self.role != row["role"]
            or self.activation != row["activation"]
            or generation.get("finish_reason") != "stop"
            or generation.get("status") not in ("response_ready", "generated")
            or any(event["turn"] == row["turn"] for event in self.record["interruptions"])
            or any(item.get("status") in ("finished", "stopped") for item in row["observations"])
        ):
            return
        if (
            boundary
            and _artifact(self.store, boundary["evidence"]).get("scope") == "repeated_execution_failure"
        ):
            return
        from .team_investigator import _cycle_feedback

        self.action_cycle_history[row["role"]].append(
            {
                "action": canonical_action(row["actions"] or generation.get("final_response") or ""),
                "observation": flow.cycle_observation(_cycle_feedback(row["observations"])),
            }
        )

    def call(self, action, observation, turn):
        name, role = action["action"], self.role
        origin = self.record.get("branch_origin")
        historical_workspace = (
            Path(origin["directory"]) / "workspace" if origin and turn < origin["turns"] else self.workspace()
        )
        artifact = observation["evidence_artifact"]
        public = {key: value for key, value in observation.items() if key != "evidence_artifact"}
        accepted = public.get("type") != "action_error" and public.get("status") != "not_executed"
        probe = self.edit_probe and name == "python"
        if probe and not accepted:
            _require(
                any(event["turn"] == turn for event in self.record["interruptions"]),
                "Edit inspection was dropped before execution",
            )
        if self.edit_study and name == "test" and not accepted:
            _require(
                len(self.tests) >= self.edit_limit
                or any(event["turn"] == turn for event in self.record["interruptions"]),
                "Edit test was dropped before reaching the attempt limit",
            )
        if accepted:
            # Raw action dictionaries were already checked against the native
            # response and immutable observation artifact. Only execution uses
            # this copy, matching the host's public path contract independently.
            if name == "test" and self.edit_study:
                _require(len(self.tests) < self.edit_limit, "Edit attempts exceed the study limit")
                _require(set(action) == {"action", "code"}, "Unexpected edit test")
                action = dict(action, strategy=edit_program.FILENAME)
            elif name in {"write", "edit", "run", "test", "publish", "inspect_test"}:
                field = "strategy" if name == "test" else "path"
                action = {**action, field: _workspace_path(historical_workspace, action[field])}
            if name == "scores":
                from .score_tools import lookup

                prior_tests = self.record["tests"][: len(self.tests)]
                _require(
                    public == lookup(self.directory / "public-scores", action, self.benchmarks, prior_tests),
                    "Score lookup differs from the saved public evidence",
                )
            elif name == "benchmark":
                from .score_tools import benchmark_observation, candidate_file, candidate_rows

                folder = self.directory / "benchmarks" / str(turn)
                receipt = _file(self.directory, folder / "result.json")
                report = gen.read(receipt)
                bundle = self.directory / "case"
                expected_action = {**action, "patch": _workspace_path(historical_workspace, action["patch"])}
                expected_action.pop("method", None)
                process = gen.read(_file(self.directory, folder / "result.process.json"))
                log_path = _file(self.directory, folder / "result.log")
                _require(
                    process["status"] == "ok"
                    and process["returncode"] == 0
                    and process["log"] == str(log_path)
                    and process["log_sha256"] == gen.sha(log_path)
                    and gen.read(_file(self.directory, folder / "request.json"))
                    == report["request"]
                    == expected_action
                    and report["case_sha256"] == gen.sha(bundle / "case.json")
                    and public == benchmark_observation(report, turn, receipt),
                    "Patch benchmark receipt differs from the requested measurement",
                )
                rows = _file(self.directory, self.directory / "public-scores" / candidate_file(turn))
                _require(
                    gen.read(rows) == candidate_rows(bundle, report), "Published patch score rows changed"
                )
                self.benchmarks[turn] = public
            elif name == "search" and self.edit_study:
                _require(
                    public
                    == continuity.edit_history(
                        self.record["turns"][:turn], action["query"], action["offset"]
                    ),
                    "Search differs from the preceding public calls",
                )
            elif name == "find_output":
                from .team_investigator import find_output

                _require(
                    action["command"] in self.commands
                    and public == find_output(self.record["commands"], action),
                    "Output search differs from the previously executed command",
                )
            elif name == "inspect":
                if "test" in action:
                    index = action["test"]
                    _require(index in self.tests, "Inspection references a future test")
                    stream = self.record["tests"][index]["execution"][action["stream"]]
                else:
                    index = action["command"]
                    _require(index in self.commands, "Inspection references a future command")
                    stream = self.record["commands"][index][action["stream"]]
                _require(
                    public
                    == flow.read_page(
                        _file(self.directory, stream["path"]), action["offset"], action["length"]
                    ),
                    "Inspected output differs from captured command bytes",
                )
            elif name in ("recall", "inspect_test", "inspect_source"):
                self.inspect(action, public)
            elif name == "remember":
                self.refs(action["evidence"])
                note = {
                    "note": action["note"],
                    "evidence": _references(self.store, action["evidence"]),
                    "status": "model_authored_unverified",
                    "role": role,
                    "turn": turn,
                }
                saved = self.artifact(public["saved"], "memory", role, note)
                self.memories[role] = {
                    "excerpt": action["note"][:2400],
                    "artifact": saved,
                    "evidence": note["evidence"],
                    "status": note["status"],
                }
            elif name == "publish":
                payload = _artifact(self.store, public["artifact"])
                _require(
                    payload["path"] == action["path"],
                    "Investigation publication path differs from actual call",
                )
                self.artifact(public["artifact"], "workspace_snapshot", role, payload)
            elif name in ("python", "run", "terminal"):
                index = len(self.commands)
                _require(
                    public["command"] == index, "Investigation command ledger differs from actual executions"
                )
                command = self.record["commands"][index]
                if probe:
                    scratch = Path(command["workspace"])
                    _require(
                        scratch.parent == self.workspace()
                        and scratch.name.startswith(f"probe-{index:03d}-")
                        and not scratch.exists()
                        and not scratch.is_symlink()
                        and command["case_directory"] == str(self.directory / "case"),
                        "Inspection workspace was shared, retained or pointed at a different case",
                    )
                else:
                    _require(
                        command.get("workspace") == str(self.workspace()),
                        "Command ran outside its assigned workspace",
                    )
                _require(
                    command.get("readonly")
                    == [str(self.directory / name) for name in ("case", "public-scores")],
                    "Command has an unexpected read-only mount",
                )
                _command(
                    self.directory, action, observation, command, index, historical_workspace, probe=probe
                )
                self.commands.append(index)
                if not command.get("supervision") and not any(
                    event["turn"] == turn for event in self.record["interruptions"]
                ):
                    self.execution_history[role].append(
                        {"command": index, "turn": turn, "outcome": _execution_outcome(command, probe=probe)}
                    )
            elif name == "test":
                _require("test" in public, "Accepted test has no public test number")
                index = public["test"]
                _require(
                    role == "lead"
                    and type(index) is int
                    and index == len(self.tests)
                    and index < len(self.record["tests"]),
                    "Investigation test ledger differs from actual investigator tests",
                )
                test = self.record["tests"][index]
                if self.edit_study:
                    _edit_receipt(self.directory, self.record["tests"], index, action["code"])
                _require(
                    test["strategy"] == action["strategy"]
                    and test["valid"] == public.get("valid")
                    and test.get("public_limit_per_split") == action.get("limit"),
                    "Investigation test receipt differs from actual test",
                )
                self.tests.append(index)
                from .team_investigator import _public_feedback

                expected = _public_feedback(
                    {
                        "test": index,
                        "valid": test["valid"],
                        "development": flow.public_development(test.get("development")),
                        "error": test.get("error"),
                        "execution": flow.execution_feedback(test["execution"], None),
                    }
                )
                if self.edit_probe and test["valid"]:
                    expected["patch_tensors"] = len(test["validation"]["names"])
                _require(
                    {key: value for key, value in public.items() if key != "tested_snapshot"} == expected,
                    "Investigation test observation differs from its original execution and development receipt",
                )
                if public.get("valid"):
                    selected = flow.select_test(self.record["tests"], index)
                    snapshot = public["tested_snapshot"]
                    self.artifact(snapshot, "tested_snapshot", "host", _tested_snapshot(selected, index))
                    self.test_evidence[str(index)] = [snapshot["id"], artifact["id"]]
            elif name == "research":
                index = len(self.research)
                item = self.record["research"][index]
                request_path = _file(self.directory, item["request"])
                _require(
                    request_path == self.directory / f"research-{index:03d}" / "request.json"
                    and item["query"] == action["query"],
                    "Investigation research request differs from actual model call",
                )
                request = gen.read(request_path)
                _require(
                    request["query"] == action["query"]
                    and request["turn"] == turn
                    and request["request_sha256"] == flow.fingerprint(action),
                    "Investigation research request identity differs",
                )
                if "response_sha256" in item:
                    response = _file(self.directory, request_path.parent / "response.json")
                    _require(
                        gen.sha(response) == item["response_sha256"],
                        "Investigation public research source evidence changed",
                    )
                    from .web_workspace import verify_receipt

                    _require(
                        gen.sha(_file(self.directory, request_path.parent / "retrieval.json"))
                        == item.get("retrieval_sha256"),
                        "Public web acquisition receipt changed",
                    )
                    verify_receipt(request_path)
                    from .team_investigator import _public_feedback

                    _require(
                        public
                        == _public_feedback(
                            {"type": "public_research", "untrusted_source_material": gen.read(response)}
                        ),
                        "Investigation public research observation differs from retrieved evidence",
                    )
                self.research.append(index)
            elif name == "finish":
                _require(
                    action["test"] in self.tests and self.record["tests"][action["test"]]["valid"],
                    "The investigator selected a candidate before a valid test",
                )
        self.available.add(artifact["id"])
        if accepted and name in {
            "write",
            "edit",
            "python",
            "run",
            "terminal",
            "benchmark",
            "test",
            "research",
            "publish",
        }:
            self.activity.append({"turn": turn, "role": role, "action": name, "artifact": artifact})

    def finish(self):
        from .public_scores import score_rows
        from .score_tools import candidate_file

        directory = self.directory / "public-scores"
        files = {p.name for p in directory.iterdir()}
        expected_files = {"fit.json", "verify.json"} | {candidate_file(turn) for turn in self.benchmarks}
        _require(files == expected_files, "Unexpected or missing published score files")
        for split in ("fit", "verify"):
            rows = _file(self.directory, directory / f"{split}.json")
            _require(
                gen.read(rows) == score_rows(self.directory / "case", split),
                "Published baseline scores differ from frozen public answers",
            )
        for key, expected in (
            ("activity", self.activity),
            ("memories", self.memories),
            ("test_evidence", self.test_evidence),
        ):
            _require(self.record[key] == expected, f"Session {key} differs from independently replayed calls")
        _require(
            len(self.tests) == len(self.record["tests"]),
            "Investigation test lacks an actual investigator test action",
        )
        _require(
            len(self.commands) == len(self.record["commands"]),
            "Investigation command lacks an actual worker execution",
        )
        _require(
            len(self.research) == len(self.record["research"]),
            "Investigation research lacks an actual model request",
        )


def _recovery(directory, replay, row, generation, recovery, config, snapshot):
    """Bind loop routing and the complete scientific state at this boundary."""
    from .team_investigator import _public_feedback

    role, index, activation = row["role"], row["turn"], row["activation"]
    store = replay.store
    _require(
        recovery["snapshot"] == str(snapshot)
        and snapshot.is_dir()
        and not any(path.is_symlink() for path in (snapshot, snapshot.parent)),
        "Investigation recovery snapshot leaves its immutable directory",
    )
    files = flow.tree_identity(snapshot)
    _require(files == recovery["files"], "Investigation recovery workspace snapshot changed")
    for name in files:
        flow.relative_file(snapshot, name)
    state = fingerprint(
        {
            "workspace": files,
            "benchmarks": sorted(
                {
                    gen.sha(directory / "public-scores" / obs["rows_file"])
                    for obs in replay.benchmarks.values()
                }
            ),
            "tests": sorted(
                {
                    fingerprint(
                        {
                            "valid": replay.record["tests"][i]["valid"],
                            "patch": replay.record["tests"][i].get("patch_sha256"),
                            "development": flow.cycle_observation(
                                _public_feedback(replay.record["tests"][i].get("development"))
                            ),
                        }
                    )
                    for i in replay.tests
                }
            ),
            "observations": sorted(
                {
                    fingerprint(_execution_outcome(replay.record["commands"][i], probe=replay.edit_probe))
                    for i in replay.commands
                }
            ),
            "research": sorted(
                {replay.record["research"][i].get("response_sha256", "") for i in replay.research}
            ),
        }
    )
    _require(
        recovery["state"] == state,
        "Investigation recovery state differs from its immutable workspace and executed evidence",
    )
    evidence = recovery["evidence"]
    _require(
        evidence.get("kind") == "loop_evidence" and evidence.get("producer") == "host",
        "Investigation recovery lacks host loop evidence",
    )
    explanation = _artifact(store, evidence)
    _require(
        explanation.get("reason") == "repeated_action_cycle"
        or (
            explanation.get("type") == "generation_not_executed"
            and generation.get("finish_reason") == "repetition"
        ),
        "Investigation recovery evidence does not describe the recorded loop",
    )
    _require(
        recovery["role"] == role and replay.role == role and replay.activation == activation,
        "Investigation recovery conflicts with an actual scheduled transition",
    )
    if explanation.get("scope") == "repeated_execution_failure":
        replay.verify_execution_failure(explanation, index, config)
    elif explanation.get("reason") == "repeated_action_cycle":
        period, repeats = explanation["period_actions"], explanation["repeats"]
        _require(
            type(period) is int
            and 1 <= period <= config["supervision"]["cycle_max_period"]
            and repeats == config["supervision"]["cycle_repeats"],
            "Investigation action recovery cycle bounds differ",
        )
        sequence = replay.action_cycle_history[role]
        suffix = sequence[-period * repeats :]
        _require(
            len(suffix) == period * repeats
            and suffix == suffix[:period] * repeats
            and explanation["start_action"] == len(sequence) - len(suffix)
            and explanation["end_action_exclusive"] == len(sequence)
            and explanation["state_fingerprints"]
            == [fingerprint({**item, "workspace": files}) for item in suffix[:period]],
            "Investigation action recovery lacks matching original repeated actions, observations and archived state",
        )
    if generation.get("finish_reason") == "repetition":
        _require(
            explanation == row["observations"][0],
            "Investigation recovery differs from the interrupted generation evidence",
        )
    return evidence


def _verify_costs(record):
    """Local generations are free. Only measured teacher charges may accumulate."""
    usd = eur = 0
    for call in record["generations"]:
        receipt = call.get("teacher", {"paid_usd": 0, "paid_eur": 0})
        _require(
            isinstance(receipt, dict) and {"paid_usd", "paid_eur"} <= receipt.keys(),
            "Incomplete teacher receipt costs",
        )
        dollars, euros = receipt["paid_usd"], receipt["paid_eur"]
        _require(
            all(type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in (dollars, euros))
            and call.get("paid_usd", 0) == dollars
            and call.get("paid_eur", euros) == euros,
            "Generation costs disagree with teacher receipt",
        )
        usd += dollars
        eur += euros
    _require(
        record["paid_usd"] == usd and record.get("paid_eur", 0) == eur,
        "Session costs disagree with generation receipts",
    )


def verify_session(directory, *, control=None):
    """Return an audited session without executing any investigator-written code."""
    directory = Path(directory).resolve()
    try:
        record = gen.read(_file(directory, directory / "session.json"))
        _require(record.get("session_type") == "solo_v1", "Unknown solo session type")
        config = _sources(directory, record)
        if "harness_diagnostic" in record:
            from .harness_diagnostics import verify_diagnostic

            verify_diagnostic(record, config)
        _require(set(record["role_history"]) == set(ROLES), "Unknown or missing team role history")
        _require(
            len(record["turns"]) == len(record["generations"]),
            "Investigation turns and generation receipts disagree",
        )
        _verify_costs(record)
        _require(record.get("pending") is None, "Investigation has uncertain uncommitted work")
        interruptions = _interruptions(directory, record)
        artifact_root = directory / "artifacts"
        _require(artifact_root.is_dir(), "Investigation artifact store is missing")
        store = ArtifactStore(artifact_root)
        if record.get("model_manifest_sha256") is not None:
            _require(
                gen.sha(Path(record["model_directory"]) / "quiblet-manifest.json")
                == record["model_manifest_sha256"],
                "Investigation investigator model identity changed",
            )
        tests = record["tests"]
        for index, test in enumerate(tests):
            receipt = _file(directory, directory / f"test-{index:03d}" / "test.json")
            _require(gen.read(receipt) == test, "Investigation test receipt changed")
            execution = directory / f"test-{index:03d}" / "run" / "execution"
            if test["execution"] == {"status": "not_executed"}:
                _require(
                    test["valid"] is False
                    and test.get("error")
                    and not (execution / "execution.json").exists(),
                    "A test marked unexecuted conflicts with its worker evidence",
                )
            else:
                _execution(directory, test["execution"], execution)
            if test.get("valid"):
                _file(directory, test["patch"])
                flow.select_test(tests, index)
                report = gen.read(_file(directory, receipt.with_name("development.json")))
                _require(
                    report == test["development"]
                    and report["patch"]["sha256"] == test["patch_sha256"]
                    and report["private_sha256"] == record["private_sha256"],
                    "Investigation public test measurement differs from the original case or patch",
                )
        histories = {role: [] for role in ROLES}
        encoder, seen_exchanges = None, set()
        replay = _Replay(directory, record, store, config)
        briefings, seen_briefings, active_briefings = record["briefings"], [], {}
        _require(isinstance(briefings, list), "Investigation briefing snapshots must be a list")
        recoveries = record.get("recoveries", [])
        _require(
            len({recovery["turn"] for recovery in recoveries}) == len(recoveries),
            "Duplicate team recovery transition",
        )
        seen_recoveries = []
        terminal = record.get("terminal_recovery")
        seen_terminal = None
        for index, (row, generation) in enumerate(zip(record["turns"], record["generations"], strict=True)):
            if control is not None and (event := control.poll()) is not None:
                raise ControlledInterrupt(event)
            _require(
                type(row["turn"]) is int
                and row["turn"] == index
                and row["role"] == replay.role
                and type(row["activation"]) is int
                and row["activation"] == replay.activation,
                "Investigation role/turn/activation progression differs",
            )
            role, activation = row["role"], replay.activation
            tools = team_tools(role, config)
            protocol = _protocol(directory, record, row, config, tools)
            generation_directory, request = _generation(directory, record, row, generation, protocol)
            if generation.get("supervision"):
                _require(
                    {
                        **generation["supervision"],
                        "turn": index,
                        "operation": "generation",
                        "role": role,
                        "activation": activation,
                    }
                    in interruptions,
                    "Investigation generation supervision differs from its interruption ledger",
                )
            if encoder is None:
                encoder = load_encoder(request["model_directory"], config, tools)
            previous = histories[role]
            policy = config["team"].get("continuity")
            workspace = config["team"].get("opening") == "workspace" and policy and policy["track_patches"]
            if policy:
                now = row["context"]["presented_at"]
                _require(type(now) in (float, int) and math.isfinite(now), "Invalid presentation timestamp")
                previous = continuity.history_view(
                    previous,
                    record["turns"][:index],
                    policy,
                    now,
                    record["deadline_unix_seconds"],
                    max_turns=config.get("learning_max_turns"),
                    workspace=workspace,
                    edit_limit=edit_program.limit(config),
                )
            _require(
                row["context"]["max_prompt_tokens"] == config["team"]["max_prompt_tokens"],
                "Investigation working-context budget differs",
            )
            recovery = seen_recoveries[-1] if seen_recoveries else None
            briefing, projection = _briefing(
                row,
                briefings,
                seen_briefings,
                active_briefings,
                previous,
                encoder,
                config["team"]["max_prompt_tokens"],
                interruptions,
                recovery,
                rebuild_prompt_tokens=config["team"]["rebuild_prompt_tokens"],
                force_refresh=(
                    record.get("harness_diagnostic", {}).get("turns") == index
                    or continuity.rebuild_after_test(policy, record["turns"][index - 1] if index else None)
                ),
            )
            if policy:
                projection[1]["presented_at"] = now
            _context(row, protocol, previous, briefing, projection)
            if briefing["turn"] == index:
                _briefing_contents(directory, record, row, briefing, replay, config, recovery)
            metadata = row["exchange"]
            _require(
                metadata["id"] not in seen_exchanges
                and metadata.get("kind") == "exchange"
                and metadata.get("producer") == role,
                "Duplicate or misattributed investigator exchange",
            )
            seen_exchanges.add(metadata["id"])
            exchange = _artifact(store, metadata)
            _require(
                exchange["role"] == role
                and exchange["turn"] == index
                and exchange["activation"] == activation,
                "Investigation exchange identity differs",
            )
            messages = _response(generation_directory, generation, row, exchange, tools, config)
            _observations(directory, row, store)
            for action, observation in zip(row["actions"], row["observations"], strict=False):
                replay.call(action, observation, index)
            if policy and policy["track_patches"]:
                _audit_experiments(directory, record["turns"][:index], row, exchange)
            if workspace:
                sources = row["python_sources"]
                _require(
                    exchange.pop("python_sources", None) == sources
                    and all(
                        name.endswith(".py")
                        and ".." not in Path(name).parts
                        and not Path(name).is_absolute()
                        and len(digest) == 64
                        and all(c in "0123456789abcdef" for c in digest)
                        for name, digest in sources.items()
                    ),
                    "Python source inventory differs",
                )
                if not any(a["action"] in continuity.WRITERS for a in row["actions"]):
                    _require(
                        sources == (record["turns"][index - 1]["python_sources"] if index else {}),
                        "Python files changed without a writer",
                    )
                if (
                    row["actions"]
                    and row["actions"][0]["action"] == "test"
                    and row["observations"][0].get("valid")
                    and not replay.edit_study  # Self-contained edits were checked in replay.call.
                ):
                    files = record["tests"][row["observations"][0]["test"]]["files"]
                    _require(
                        sources == {k: v for k, v in files.items() if k.endswith(".py")},
                        "Tested Python files differ from recorded workspace",
                    )
            _require(
                set(exchange) == {"role", "turn", "activation", "messages"},
                "Unexpected investigation exchange metadata",
            )
            histories[role].append({"id": metadata["id"], "messages": messages, "activation": activation})
            replay.available.add(metadata["id"])
            if any(event["turn"] == index and event["scope"] == "operation" for event in interruptions):
                replay.execution_history[role] = []
            boundary = next((item for item in recoveries if item["turn"] == index), None)
            if terminal is not None and terminal["turn"] == index:
                boundary = terminal
            replay.observe_action_cycle(row, generation, boundary)
            for recovery in recoveries:
                if recovery["turn"] != index:
                    continue
                evidence = _recovery(
                    directory,
                    replay,
                    row,
                    generation,
                    recovery,
                    config,
                    directory / f"recovery-{len(seen_recoveries):03d}" / "snapshot",
                )
                replay.available.add(evidence["id"])
                seen_recoveries.append(recovery)
            if terminal is not None and terminal["turn"] == index:
                _require(
                    index == len(record["turns"]) - 1
                    and record["phase"] == "stopped"
                    and record["termination"] == "repeated_stagnation"
                    and not any(item["turn"] == index for item in seen_recoveries),
                    "Investigation terminal recovery is not the final recorded loop stop",
                )
                evidence = _recovery(
                    directory,
                    replay,
                    row,
                    generation,
                    terminal,
                    config,
                    directory / "terminal-recovery" / "snapshot",
                )
                _require(
                    any(item["state"] == terminal["state"] for item in seen_recoveries),
                    "Investigation terminal recovery lacks a prior independently verified identical state",
                )
                replay.available.add(evidence["id"])
                seen_terminal = terminal
        _require(seen_terminal == terminal, "Investigation terminal recovery references an absent turn")
        boundaries = [gen.memory_boundary(g) for g in record["generations"]]
        repeated = [i for i in range(1, len(boundaries)) if boundaries[i] and boundaries[i - 1]]
        expected = (
            [len(boundaries) - 1] if record.get("termination") == "repeated_device_memory_boundary" else []
        )
        _require(repeated == expected, "Repeated memory stop differs from consecutive worker receipts")
        _require(
            record.get("termination") != "repeated_stagnation" or seen_terminal is not None,
            "Investigation repeated-stagnation stop lacks its terminal recovery evidence",
        )
        _require(seen_recoveries == recoveries, "Investigation recovery references an absent turn")
        _require(
            json.dumps(histories, ensure_ascii=False)
            == json.dumps(record["role_history"], ensure_ascii=False),
            "Investigation role histories differ from original ordered exchanges",
        )
        _require(
            len(seen_briefings) == len(briefings), "Investigation briefing snapshot has no corresponding turn"
        )
        replay.finish()
        finished = record.get("phase") == "finished" and record.get("termination") == "model_finish"
        if finished:
            selection = record["selection"]
            _require(selection is not None and record["turns"], "Investigation finish lacks a selected test")
            _require(
                flow.select_test(tests, selection["test"]) == selection,
                "Investigation selection differs from exact tested strategy",
            )
            final = record["turns"][-1]
            action = {"action": "finish", "test": selection["test"]}
            if "selection_reason" in record:
                action["reason"] = record["selection_reason"]
            _require(
                final["role"] == "lead" and final["actions"] == [action],
                "Investigation selection lacks an actual final lead FINISH",
            )
            observation = final["observations"][0]
            _require(
                observation.get("status") == "finished"
                and observation.get("selected_test") == selection["test"]
                and observation.get("patch_sha256") == selection["patch_sha256"],
                "Investigation FINISH observation differs from selection",
            )
        else:
            _require(
                record.get("selection") is None and "selection_reason" not in record,
                "Unfinished team has a selected strategy",
            )
        return record
    except (KeyError, TypeError, IndexError, AttributeError, OSError, json.JSONDecodeError) as error:
        raise ValueError("Invalid or missing session audit evidence: " + str(error)) from error
