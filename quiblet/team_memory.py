"""Immutable public evidence and recoverable working context for a single investigator.

The host must publish only permitted public content and keep this directory out
of investigator filesystem mounts. This module does not sanitize arbitrary data
or authenticate a model's claims. It never imports a file named by a caller.
"""

import copy
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile

from .research_investigator import MAX_PAGE_CHARACTERS


_ARTIFACT_ID = re.compile(r"art_[0-9a-f]{64}\Z")
_MODEL_NOTES = {"memory", "note", "summary", "memory_note", "working_summary", "handoff"}


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def _bounded_integer(value, name, minimum, maximum=None):
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{name} must be an integer from {minimum} to {maximum}")


class ArtifactStore:
    """Host-published immutable text/JSON, addressed exclusively by opaque IDs.

    Metadata and content are bound by the ID; content has its own SHA-256. A
    publication records provenance, not factual verification. Notes explicitly
    remain model-authored and nonauthoritative. Concurrent identical publication
    is safe, but the enclosing supervisor owns case visibility and authorization.
    """

    def __init__(self, root):
        root = Path(root)
        if root.is_symlink():
            raise ValueError("Artifact root must not be a symlink")
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.root = root.resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("Artifact root must be a directory")

    def _path(self, artifact_id):
        if not isinstance(artifact_id, str) or not _ARTIFACT_ID.fullmatch(artifact_id):
            raise ValueError("Expected an opaque artifact ID, never a filesystem path")
        return self.root / (artifact_id + ".json")

    def _load(self, artifact_id):
        path = self._path(artifact_id)
        try:
            descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        except OSError as error:
            raise ValueError(f"Artifact unavailable: {artifact_id}") from error
        with os.fdopen(descriptor, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError("Artifact is not a regular file")
            try:
                envelope = json.load(stream)
                metadata, content = envelope["artifact"], envelope["content"]
                if not isinstance(metadata, dict) or not isinstance(content, str):
                    raise ValueError("Invalid artifact envelope")
                identity = {key: value for key, value in metadata.items() if key != "id"}
                encoded = content.encode("utf-8")
                if (set(envelope) != {"artifact", "content"}
                        or metadata["id"] != artifact_id
                        or "art_" + _sha(_canonical(identity)) != artifact_id
                        or metadata["sha256"] != _sha(encoded)
                        or metadata["bytes"] != len(encoded)):
                    raise ValueError("Artifact integrity mismatch")
            except (KeyError, TypeError, UnicodeError, json.JSONDecodeError) as error:
                raise ValueError("Invalid artifact envelope") from error
        return metadata, content

    def publish(self, value, *, kind, producer, description):
        """Store literal text or canonical JSON; never read a supplied path."""
        for name, field in (("kind", kind), ("producer", producer), ("description", description)):
            if not isinstance(field, str) or not field.strip():
                raise ValueError(f"Artifact {name} must be nonempty text")
        if isinstance(value, str):
            content, format_name = value, "text"
        else:
            content, format_name = _canonical(value).decode("utf-8"), "json"
        encoded = content.encode("utf-8")
        metadata = {"sha256": _sha(encoded), "kind": kind, "producer": producer,
                    "description": description, "bytes": len(encoded), "format": format_name,
                    "authoritative": False}
        if kind in _MODEL_NOTES:
            metadata["model_authored"] = True
        artifact_id = "art_" + _sha(_canonical(metadata))
        metadata["id"] = artifact_id
        envelope = _canonical({"artifact": metadata, "content": content})
        destination = self._path(artifact_id)
        # A hard-link commit exposes only complete files and cannot overwrite an
        # earlier publication. A crash can leave a harmless unindexed temp file.
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.root, prefix=".publish-", delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(envelope)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(temporary, destination)
            except FileExistsError:
                existing, existing_content = self._load(artifact_id)
                if existing != metadata or existing_content != content:
                    raise ValueError("Existing artifact differs from publication")
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return copy.deepcopy(metadata)

    def read(self, artifact_id, offset=0, length=12000):
        """Return a bounded Unicode-character page, with complete content on disk."""
        _bounded_integer(offset, "offset", 0)
        _bounded_integer(length, "length", 1)
        length = min(length, MAX_PAGE_CHARACTERS)
        metadata, content = self._load(artifact_id)
        end = min(len(content), offset + length)
        return {"artifact": metadata, "content": content[offset:end], "offset": offset,
                "next_offset": end if end < len(content) else None,
                "complete": end >= len(content)}

    def index(self, query="", offset=0, limit=20):
        """Search literal metadata/content and page deterministic ID order."""
        if not isinstance(query, str):
            raise ValueError("query must be text")
        _bounded_integer(offset, "offset", 0)
        _bounded_integer(limit, "limit", 1, 100)
        matches = []
        needle = query.casefold()
        for path in sorted(self.root.glob("art_*.json")):
            metadata, content = self._load(path.stem)
            if not needle or needle in (_canonical(metadata).decode("utf-8") + "\n" + content).casefold():
                matches.append(metadata)
        end = min(len(matches), offset + limit)
        return {"artifacts": matches[offset:end], "offset": offset,
                "next_offset": end if end < len(matches) else None, "total": len(matches)}

    def validate_refs(self, refs):
        """Resolve IDs or published metadata, rejecting stale supplied metadata."""
        if not isinstance(refs, (list, tuple)):
            raise ValueError("Artifact references must be a list")
        result = []
        for reference in refs:
            artifact_id = reference.get("id") if isinstance(reference, dict) else reference
            metadata, _ = self._load(artifact_id)
            if isinstance(reference, dict) and any(metadata.get(key) != value for key, value in reference.items()):
                raise ValueError("Artifact reference metadata mismatch")
            result.append(metadata)
        return result


def _complete_messages(messages):
    if not isinstance(messages, list) or not messages:
        raise ValueError("Expected a nonempty list of messages")
    pending, seen = set(), set()
    previous = None
    for message in messages:
        if (not isinstance(message, dict) or message.get("role") not in {"system", "user", "assistant", "tool"}
                or not isinstance(message.get("content"), str)):
            raise ValueError("Expected textual messages with known roles")
        role = message["role"]
        if role == "tool":
            call_id = message.get("tool_call_id")
            if call_id in pending:
                pending.remove(call_id)
            elif call_id is None and previous is not None and previous["role"] == "assistant" and not previous.get("tool_calls"):
                pass  # Existing native parser reports malformed calls as an unbound tool response.
            else:
                raise ValueError("Orphan or duplicate tool result in exchange")
        else:
            if pending:
                raise ValueError("Incomplete tool exchange")
            calls = message.get("tool_calls", [])
            if not isinstance(calls, list) or (calls and role != "assistant"):
                raise ValueError("Invalid assistant tool calls")
            for call in calls:
                call_id = call.get("id") if isinstance(call, dict) else None
                if not isinstance(call_id, str) or not call_id or call_id in seen:
                    raise ValueError("Tool calls require distinct IDs")
                pending.add(call_id)
                seen.add(call_id)
        previous = message
    if pending:
        raise ValueError("Incomplete tool exchange")


def token_ids_sha256(token_ids):
    """Canonical integer-list hash, also usable to check worker prompt parity."""
    if not isinstance(token_ids, (list, tuple)) or any(type(token) is not int or token < 0 for token in token_ids):
        raise ValueError("Encoder must return a sequence of nonnegative integer token IDs")
    return _sha(_canonical(list(token_ids)))


def compact_briefing_refs(briefing):
    """Keep the recall key for each recent event; the archive carries its full receipt."""
    briefing["activity"] = [{**event, "artifact": event["artifact"]["id"]}
                            for event in briefing["activity"]]
    index = briefing["public_artifact_index_page"]
    index["recent_exchanges"] = [{"id": ref["id"], "description": ref["description"]} for ref in index["recent_exchanges"]]


def excerpt_tool_pages(exchange):
    """Shorten archived text pages while retaining their exact retrieval ID and result fields."""
    for message in exchange["messages"]:
        if message["role"] != "tool":
            continue
        try:
            observation = json.loads(message["content"])
        except ValueError:
            continue
        if not isinstance(observation, dict):
            continue
        reference = observation.get("evidence_artifact")
        if not isinstance(reference, dict) or not _ARTIFACT_ID.fullmatch(str(reference.get("id"))):
            continue
        changed = False
        research = observation.get("untrusted_source_material", {})
        pages = [observation, *(observation.get(k) for k in ("stdout", "stderr", "stdout_tail", "stderr_tail"))]
        if isinstance(research, dict):
            pages.extend(research.get("sources", []))
        for page in pages:
            if not isinstance(page, dict):
                continue
            key = "content" if page is observation and "content" in page else "text"
            value = page.get(key)
            if not isinstance(value, str):
                continue
            if len(value) <= 1200:
                continue
            del page[key]
            page.update(excerpt_start=value[:600], excerpt_end=value[-600:],
                        omitted_characters=len(value) - 1200)
            changed = True
        if changed:
            observation["retrieve_full_observation"] = reference["id"]
            message["content"] = json.dumps(observation, ensure_ascii=False)


def _archived_exchange(exchange):
    """Leave a host receipt when even the most recent action and reply cannot fit."""
    receipt = {"type": "archived_exchange", "recall_exchange": exchange["id"],
               "message": "The preceding turn exceeded the available context. Use recall with its ID to read the exact exchange."}
    tools = []
    for message in exchange["messages"]:
        if message["role"] != "tool":
            continue
        row = {"tool": message.get("name"), "tool_call_id": message.get("tool_call_id")}
        try:
            observation = json.loads(message["content"])
        except ValueError:
            observation = None
        if isinstance(observation, dict):
            for key in ("type", "status", "valid", "test", "command", "offset", "next_offset"):
                if key in observation:
                    row[key] = observation[key]
            if isinstance(observation.get("error"), str):
                row["error_excerpt"] = observation["error"][:400]
            if isinstance(observation.get("evidence_artifact"), dict):
                row["recall_observation"] = observation["evidence_artifact"].get("id")
            if isinstance(observation.get("artifact"), dict) and row["tool"] == "recall":
                row["requested_artifact"] = observation["artifact"].get("id")
            research = observation.get("untrusted_source_material")
            if isinstance(research, dict):
                row["status"] = research.get("status")
                row["sources"] = len(research.get("sources", []))
            if isinstance(observation.get("development"), dict):
                row["scores"] = {split: result["totals"] for split, result in
                                 observation["development"].get("scores", {}).items() if "totals" in result}
        tools.append(row)
    return receipt, tools


def _memory_boundary(exchange):
    messages = exchange["messages"]
    if len(messages) == 2 and messages[-1]["role"] == "user":
        try:
            notice = json.loads(messages[-1]["content"])
        except ValueError:
            return False
        return (isinstance(notice, dict) and notice.get("type") == "generation_not_executed"
                and notice.get("memory_boundary") is True)
    return False


def _display(exchange, form):
    """All representations are derived from the same immutable exchange."""
    from .continuity import compact_result

    _complete_messages(exchange["messages"])
    update = exchange.get("update")
    if form in ("receipt", "reference"):
        reference, results = _archived_exchange(exchange)
        if form == "receipt":
            reference["results"] = results
        if update:
            reference["budget"] = {k: update[k] for k in ("turn", "seconds_left")}
        return [{"role": "user", "content": json.dumps(reference, ensure_ascii=False)}]
    if form not in ("full", "focused", "excerpt"):
        raise ValueError("Unknown exchange presentation")
    messages = copy.deepcopy(exchange["messages"])
    if form != "full":
        excerpt_tool_pages({"messages": messages})
    tool_index = 0
    for message in messages:
        if message["role"] == "assistant":
            if not exchange.get("keep_reasoning") or form == "excerpt":
                message.pop("reasoning_content", None)
        if update and message["role"] == "tool":
            compact_result(message, repeated=tool_index in exchange["repeated_reads"],
                           workspace=exchange.get("workspace", False))
            tool_index += 1
    if update:
        messages.append({"role": "user", "content": "Host update " + json.dumps(
            update, separators=(",", ":"), ensure_ascii=False)})
    return messages


def segment_projection(pinned, exchanges, start, forms, *, encode, max_prompt_tokens):
    """Append new exchanges verbatim to the last rebuild until the hard limit."""
    if not 0 <= start <= start + len(forms) <= len(exchanges):
        raise ValueError("Invalid working-context segment")
    _complete_messages(pinned)
    visible = exchanges[start:]
    # A device boundary invalidates prior working context even when there is room.
    # On rebuild the boundary itself is retained as the first visible exchange.
    if any(_memory_boundary(unit) for unit in visible[(1 if forms else 0):]):
        return None
    messages = list(pinned)
    for index, unit in enumerate(visible):
        messages.extend(_display(unit, forms[index] if index < len(forms) else "full"))
    tokens = encode(messages)
    if len(tokens) > max_prompt_tokens:
        return None
    receipt = {"method": "append_until_rebuild", "max_prompt_tokens": max_prompt_tokens,
               "projected_prompt_tokens": len(tokens), "prompt_tokens_sha256": token_ids_sha256(tokens),
               "messages_sha256": _sha(_canonical(messages)),
               "omitted_exchange_ids": [u["id"] for u in exchanges[:start]],
               "retained_exchange_ids": [u["id"] for u in visible]}
    return messages, receipt


def rebuild_context(pinned, exchanges, *, encode, max_prompt_tokens, rebuild_prompt_tokens):
    """Choose the working history once, leaving space for upcoming turns.

    The latest result can use the full hard window. Fit earlier complete exchanges
    using recoverable excerpts. Legacy projections then restore older text.
    """
    _complete_messages(pinned)
    if len(encode(pinned)) > max_prompt_tokens:
        raise ValueError("Pinned context exceeds the working window")
    groups, forms = [], []
    if exchanges:
        latest = exchanges[-1]
        forms_to_try = (("full", "focused", "excerpt", "receipt", "reference")
                        if latest.get("keep_reasoning") else ("full", "excerpt", "receipt", "reference"))
        for form in forms_to_try:
            group = _display(latest, form)
            if len(encode(pinned + group)) <= max_prompt_tokens:
                groups.append(group)
                forms.append(form)
                break
        else:
            raise ValueError("Newest exchange reference cannot fit alongside the briefing")

        for index in range(len(exchanges) - 2, -1, -1):
            if _memory_boundary(exchanges[index + 1]):
                break
            group = _display(exchanges[index], "excerpt")
            if len(encode(pinned + group + [m for g in groups for m in g])) > rebuild_prompt_tokens:
                break
            groups.insert(0, group)
            forms.insert(0, "excerpt")

        if "update" not in latest:
            start = len(exchanges) - len(groups)
            for index in range(len(groups) - 2, -1, -1):
                full = _display(exchanges[start + index], "full")
                if groups[index] != full:
                    candidate = groups.copy()
                    candidate[index] = full
                    if len(encode(pinned + [m for g in candidate for m in g])) > rebuild_prompt_tokens:
                        continue
                    groups[index] = full
                forms[index] = "full"
    projection = segment_projection(pinned, exchanges, len(exchanges) - len(forms), forms,
                                    encode=encode, max_prompt_tokens=max_prompt_tokens)
    if projection is None:
        raise ValueError("Rebuilt context exceeds the working window")
    return forms, projection


def project_context(pinned_messages, exchanges, *, encode, max_prompt_tokens, compact_workspace=False):
    """Keep pinned input and the newest contiguous suffix of complete exchanges.

    exchanges is [{"id": str, "messages": [...]}, ...], oldest first. No summary
    is invented and no original is mutated. The host stores originals and uses
    the receipt to expose omitted evidence through artifact retrieval.
    """
    _bounded_integer(max_prompt_tokens, "max_prompt_tokens", 1)
    pinned = copy.deepcopy(pinned_messages)
    units = copy.deepcopy(exchanges)
    _complete_messages(pinned)
    if not isinstance(units, list):
        raise ValueError("exchanges must be a list")
    ids = []
    boundary = 0
    for index, exchange in enumerate(units):
        if not isinstance(exchange, dict) or not isinstance(exchange.get("id"), str) or not exchange["id"]:
            raise ValueError("Each exchange requires an ID")
        if exchange["id"] in ids:
            raise ValueError("Exchange IDs must be distinct")
        ids.append(exchange["id"])
        _complete_messages(exchange.get("messages"))
        if compact_workspace:
            messages = exchange["messages"]
            for message in messages:
                if message["role"] == "assistant":
                    message.pop("reasoning_content", None)
            if _memory_boundary(exchange):
                boundary = index

    def encoded(messages):
        tokens = encode(copy.deepcopy(messages))
        if not isinstance(tokens, (tuple, list)) or any(type(t) is not int or t < 0 for t in tokens):
            raise ValueError("Encoder must return a sequence of nonnegative integer token IDs")
        return tokens

    pinned_tokens = encoded(pinned)
    if len(pinned_tokens) > max_prompt_tokens:
        raise ValueError(f"Pinned context requires {len(pinned_tokens)} tokens, exceeding {max_prompt_tokens}")
    full = pinned + [message for exchange in units for message in exchange["messages"]]
    full_tokens = encoded(full) if units else pinned_tokens
    projected, projected_tokens, removed = full, full_tokens, 0
    archived_exchange_id = None
    if boundary:
        removed = boundary
        projected = pinned + [message for unit in units[removed:] for message in unit["messages"]]
        projected_tokens = encoded(projected)
    if compact_workspace and len(projected_tokens) > max_prompt_tokens and units:
        # Preserve recent evidence verbatim when it fits. Under pressure, give
        # even a very large new tool result a chance to reach the next turn.
        for unit in units[boundary:-1]:
            excerpt_tool_pages(unit)
        last = units[-1]
        if len(encoded(pinned + last["messages"])) > max_prompt_tokens:
            excerpt_tool_pages(last)
            if len(encoded(pinned + last["messages"])) > max_prompt_tokens:
                receipt, results = _archived_exchange(last)
                # A large write or group of calls can itself exceed the window.
                # Keep an exact archive reference even if individual result receipts cannot fit.
                for summary in ({**receipt, "results": results}, receipt):
                    notice = [{"role": "user", "content": json.dumps(summary, ensure_ascii=False)}]
                    if len(encoded(pinned + notice)) <= max_prompt_tokens:
                        last["messages"] = notice
                        archived_exchange_id = last["id"]
                        break
        projected = pinned + [message for unit in units[boundary:] for message in unit["messages"]]
        projected_tokens = encoded(projected)
    while len(projected_tokens) > max_prompt_tokens:
        removed += 1
        projected = pinned + [message for exchange in units[removed:] for message in exchange["messages"]]
        projected_tokens = encoded(projected)
    receipt = {"method": "pinned_plus_complete_recent_exchanges", "max_prompt_tokens": max_prompt_tokens,
               "pinned_prompt_tokens": len(pinned_tokens), "full_prompt_tokens": len(full_tokens),
               "projected_prompt_tokens": len(projected_tokens),
               "retained_exchange_ids": ids[removed:], "omitted_exchange_ids": ids[:removed],
               "full_prompt_tokens_sha256": token_ids_sha256(full_tokens),
               "prompt_tokens_sha256": token_ids_sha256(projected_tokens),
               "messages_sha256": _sha(_canonical(projected))}
    if compact_workspace:
        receipt["method"] = "completed_actions_and_results_since_memory_boundary"
    if archived_exchange_id is not None:
        receipt["archived_exchange_id"] = archived_exchange_id
    return projected, receipt


def load_encoder(model_directory, config, tools):
    """Load only local tokenizer files and mirror the Qwen generation protocol."""
    from transformers import AutoTokenizer
    from . import investigator as gen

    protocol = {"config": copy.deepcopy(config)}
    if tools is not None:
        protocol["tools"] = copy.deepcopy(tools)
        protocol["tools_sha256"] = _sha(_canonical(protocol["tools"]))
    options = gen.template_options(protocol, "qwen")
    options["return_dict"] = False  # MLX TokenizerWrapper returns IDs, not BatchEncoding.
    tokenizer_options = {"fix_mistral_regex": False} if config.get("models", {}).get("qwen", {}).get("loader") == "bonsai_text" else {}
    tokenizer = AutoTokenizer.from_pretrained(str(Path(model_directory).resolve()),
                                              local_files_only=True, trust_remote_code=False, **tokenizer_options)

    def encode(messages):
        return tokenizer.apply_chat_template(messages, **copy.deepcopy(options))

    return encode
