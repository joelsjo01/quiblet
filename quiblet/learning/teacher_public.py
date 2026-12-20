"""Export an authorized web-free Team training view, never a request file or the checkout.

The host must start from a public training bundle and isolated scratch space.
This projection is not a sandbox for arbitrary transcripts or private workloads.
"""

import json
import re
from pathlib import PurePosixPath

from ..research_investigator import validate_native_action

LOCAL_ONLY = {"research", "recall", "search"}
_OBSERVATION = set(
    """
    type status error command returncode script stdout stderr stdout_tail stderr_tail
    test valid development execution path bytes sha256 before_sha256 entries total
    offset next_offset more text characters repeated_page excerpt_start excerpt_end
    omitted_characters matches split totals comparison result questions correct
    generated_questions baseline_reused reference_correct updated_correct patch_sha256
    coverage split_questions recovered gains_kept stable_broken metric_delta_vs_updated
    rows_file baseline_available by_behavior view matching example examples row field
    filter_scope failures_for
""".split()
)
_BLOCK = re.compile(
    r"(?i)https?://|file://|<\|im_|</?think>|reasoning_content|untrusted_source_material|"
    r"private_manifest|private\.json|openai_api_key|authorization:\s*bearer|"
    r"\b(?:sk-|hf_)[\w-]{10,}|-----BEGIN [\w ]*PRIVATE KEY|[A-Za-z0-9+/=_-]{256,}|\ufffd"
)
_PATH = re.compile(r"/(?:Users|private|home|var|tmp|Volumes|opt|Library)/[^\s'\"<>:]+")
_OMIT = {
    "evidence_artifact",
    "tested_snapshot",
    "host_notice",
    "interruption",
    "execution_working_directory",
    "private",
    "private_sha256",
    "private_manifest",
    "reasoning_content",
    "source_archive_sha256",
    "untrusted_source_material",
    "recall",
    "host_notices",
    "panel",
    "reserved",
    "evaluation",
    "checker",
}


def _clean(value):
    if isinstance(value, dict):
        # File inventories can carry a local path in the key itself. Omit
        # those entries entirely instead of merging unrelated redacted keys.
        return {
            key: _clean(v)
            for key, v in value.items()
            if key.casefold() not in _OMIT and not _PATH.search(key)
        }
    if isinstance(value, list):
        return [_clean(v) for v in value]
    if isinstance(value, str):
        return _PATH.sub("[local path]", value)
    return value


def _select(value, keys):
    return {k: v for k, v in value.items() if k in keys}


def _result(action, message):
    name = action["action"]
    if message["name"] != name:
        raise ValueError("Mismatched teacher tool result")
    if name in LOCAL_ONLY or name == "publish":
        return {"tool": name, "omitted": True}
    if name in ("read", "inspect_test"):
        # Permit reading back workspace programs, not arbitrary documents.
        path = PurePosixPath(action["path"].removeprefix("workspace:"))
        if path.is_absolute() or ":" in str(path) or ".." in path.parts or path.suffix != ".py":
            return {"tool": name, "omitted": True}
    result = json.loads(message["content"])
    if not isinstance(result, dict) or result.get("split", "fit") not in ("fit", "verify"):
        raise ValueError("Invalid public training result")
    if result.get("development") is not None:
        scores = result["development"]["scores"]
        if name != "test" or not isinstance(scores, dict) or set(scores) - {"fit", "verify"}:
            raise ValueError("Nonpublic test result in teacher history")
        result["development"] = {"scores": scores}
    return {"call": action, "result": _select(result, _OBSERVATION)}


def _update(content):
    if content.startswith("Host update "):
        update = json.loads(content.removeprefix("Host update "))
        return _select(update, ("turn", "turns_left", "seconds_left", "public_experiment", "changed_files"))
    notice = json.loads(content.removeprefix("<tool_response>\n").removesuffix("\n</tool_response>"))
    if notice.get("type") not in ("action_error", "archived_exchange", "generation_not_executed"):
        raise ValueError("Unknown user message in teacher context")
    return _select(notice, ("type", "executed_calls", "memory_boundary"))


def public_state(protocol):
    messages = protocol["messages"]
    if (
        len(messages) < 3
        or messages[2]["role"] != "user"
        or not messages[2]["content"].startswith("CURRENT INVESTIGATION\n")
    ):
        raise ValueError("Missing public Team briefing")
    briefing = json.loads(messages[2]["content"].split("\n", 1)[1])
    if briefing["role"] != "lead":
        raise ValueError("Unknown teacher role")
    state = _select(
        briefing,
        ("public_experiments", "earlier_results", "turns_left", "remaining_wall_seconds_at_snapshot"),
    )
    state["commands"] = [_select(c, ("command", "status")) for c in briefing["command_index"]]
    state["tests"] = [_select(c, ("test", "strategy", "valid")) for c in briefing["tested_candidates"]]
    if briefing.get("memory"):
        state["unverified_note"] = briefing["memory"].get("excerpt")
    task, boundary, interface = messages[1]["content"].partition(
        "Paid services and substantial training are outside this run."
    )
    if not boundary:
        raise ValueError("Unknown public task format")
    state["assignment"] = task.replace(" and recall or search for earlier evidence", "")
    state["interface"] = [s for s in interface.splitlines() if s.startswith("case.")]
    events, pending = [], {}
    for msg in messages[3:]:
        if msg["role"] == "assistant":
            # Never include assistant prose, hidden reasoning, or invalid XML.
            for call in msg.get("tool_calls", ()):
                function = call["function"]
                pending[call["id"]] = validate_native_action(
                    function["name"], function["arguments"], tools=protocol["tools"]
                )
        elif msg["role"] == "tool":
            events.append(_result(pending.pop(msg["tool_call_id"]), msg))
        elif msg["role"] == "user":
            events.append(_update(msg["content"]))
        else:
            raise ValueError("Unexpected system instruction in teacher history")
    data = json.dumps(
        _clean({**state, "history": events}), ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    if _BLOCK.search(data) or len(data.encode()) > 1 << 20:
        raise ValueError("Public training export contained disallowed or oversized material")
    return data
