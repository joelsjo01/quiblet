"""Native tool calls, workspace actions and immutable candidate submissions."""

import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from contextlib import nullcontext
from decimal import Decimal, InvalidOperation
from pathlib import Path

from . import edit_program, investigator as gen
from .workspace_tools import EXCLUSIVE, MAX_PAGE_CHARACTERS, team_tools

ROOT = Path(__file__).resolve().parents[1]


def turn_sampling_seed(episode_seed, turn):
    """Independent reproducible PRNG streams; never restart each turn identically."""
    if any(type(v) is not int or v < 0 for v in (episode_seed, turn)):
        raise ValueError("Episode seed and turn must be nonnegative integers")
    value = hashlib.sha256(f"quiblet-turn-v1:{episode_seed}:{turn}".encode()).digest()
    return int.from_bytes(value[:4], "big")


def validate_native_action(name, arguments, *, tools=None):
    schemas = {
        t["function"]["name"]: t["function"]["parameters"] for t in (team_tools() if tools is None else tools)
    }
    if name not in schemas or not isinstance(arguments, dict):
        raise ValueError("Unknown native tool or invalid arguments")
    properties = schemas[name]["properties"]
    required = set(schemas[name]["required"])
    if missing := required - arguments.keys():
        raise ValueError(f"{name} needs these arguments: {', '.join(sorted(missing))}")
    if extra := arguments.keys() - properties.keys():
        raise ValueError(f"{name} has no arguments named {', '.join(sorted(extra))}")
    if (
        "oneOf" in schemas[name]
        and sum(set(branch["required"]) <= arguments.keys() for branch in schemas[name]["oneOf"]) != 1
    ):
        raise ValueError(f"{name} needs exactly one of command or test")
    arguments = {
        **{key: spec["default"] for key, spec in properties.items() if "default" in spec},
        **arguments,
    }
    for key, value in arguments.items():
        spec = properties[key]
        if spec["type"] == "integer":
            if type(value) is not int or value < spec["minimum"] or value > spec.get("maximum", value):
                maximum = f" and at most {spec['maximum']}" if "maximum" in spec else ""
                raise ValueError(
                    f"{name}.{key} must be an integer at least {spec['minimum']}{maximum}, received {value!r}"
                )
        elif spec["type"] == "array":
            if (
                not isinstance(value, list)
                or not value
                or not all(isinstance(item, str) and item.strip() for item in value)
                or len(set(value)) != len(value)
            ):
                raise ValueError(f"{name}.{key} needs a JSON array of unique question IDs")
        elif not isinstance(value, str) or (
            spec.get("minLength", 0) and not (value if key == "old" else value.strip())
        ):
            raise ValueError("Expected nonempty text argument: " + key)
        if "enum" in spec and value not in spec["enum"]:
            raise ValueError("Invalid enum argument: " + key)
    return {"action": name, **arguments}


def parse_native_calls(final, turn=0, *, tools=None):
    """Parse complete native calls with full coverage before executing any.

    Preserve multiline string payloads exactly (apart from the framing newline).
    Repeated parameters, unparsed suffixes and nested structural markers fail
    closed. A malformed turn remains raw conversation evidence; it executes none.
    """
    if not isinstance(final, str) or type(turn) is not int or turn < 0:
        raise ValueError("Invalid native response")
    start = final.find("<tool_call>")
    if start < 0:
        raise ValueError("Expected a complete native tool call")
    preamble = final[:start].strip()
    rest, calls, actions = final[start:], [], []
    tools = team_tools() if tools is None else tools
    schemas = {t["function"]["name"]: t["function"]["parameters"]["properties"] for t in tools}
    while rest.strip():
        match = re.match(
            r"\s*<tool_call>\s*<function=([A-Za-z_][A-Za-z0-9_]*)>(.*?)</function>\s*</tool_call>", rest, re.S
        )
        if match is None:
            raise ValueError("Incomplete or ambiguous native call/suffix")
        name, body = match.groups()
        if name not in schemas:
            raise ValueError("Unknown native tool: " + name)
        arguments = {}
        while body.strip():
            parameter = re.match(r"\s*<parameter=([A-Za-z_][A-Za-z0-9_]*)>(.*?)</parameter>", body, re.S)
            if parameter is None:
                raise ValueError("Incomplete or ambiguous native parameter")
            key, value = parameter.groups()
            if key in arguments or key not in schemas[name]:
                raise ValueError("Duplicate or unknown native parameter: " + key)
            if "</tool_call>" in value:
                raise ValueError("Tool-ending delimiter inside argument is ambiguous")
            if value.startswith("\n"):
                value = value[1:]
            if value.endswith("\n"):
                value = value[:-1]
            if schemas[name][key]["type"] == "integer":
                # Never round a fractional test number to a different submission.
                # Bound the value before expanding exponent notation into an int.
                try:
                    number = Decimal(value.strip())
                except InvalidOperation as error:
                    raise ValueError("Native integer must be numeric") from error
                if (
                    "_" in value
                    or not number.is_finite()
                    or not 0 <= number <= sys.maxsize
                    or number != number.to_integral_value()
                ):
                    raise ValueError("Native integer must be a nonnegative, representable index")
                value = int(number)
            elif schemas[name][key]["type"] == "array":
                try:
                    value = json.loads(value)
                except ValueError as error:
                    raise ValueError(f"{name}.{key} needs a JSON array of question IDs") from error
            arguments[key] = value
            body = body[parameter.end() :]
        actions.append(validate_native_action(name, arguments, tools=tools))
        calls.append(
            {
                "id": f"turn-{turn:03d}-call-{len(calls):03d}",
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
        )
        rest = rest[match.end() :]
    if len(calls) != 1 and any(a["action"] in EXCLUSIVE for a in actions):
        raise ValueError("/".join(EXCLUSIVE) + " must be the only call in a turn")
    if len(calls) != 1 and "code" in schemas.get("test", {}):
        raise ValueError("An edit workspace tool must be the only call in a turn")
    return {"role": "assistant", "content": preamble, "tool_calls": calls}, actions


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def relative_file(root, name, *, existing=True):
    root = Path(root).resolve()
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ValueError("Use a relative file path")
    path = root / name
    if any(part in ("..", "") for part in Path(name).parts):
        raise ValueError("Parent traversal is forbidden")
    if any(p.is_symlink() for p in [path, *path.parents] if p != root.parent):
        raise ValueError("Symlinks are forbidden")
    if not path.resolve().is_relative_to(root) or path == root:
        raise ValueError("Path leaves the permitted directory")
    if existing and not path.is_file():
        raise ValueError("No such regular file: " + name)
    if path.exists() and (not path.is_file() or path.stat().st_nlink != 1):
        raise ValueError("Expected an ordinary file without hard links")
    return path


def _replace_workspace_text(workspace, name, content):
    """Commit complete UTF-8 bytes, leaving the old file intact on a failed write."""
    encoded = content.encode("utf-8")
    path = relative_file(workspace, name, existing=False)
    mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else None
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=".quiblet-write-", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        if mode is not None:
            temporary.chmod(mode)
        # Recheck root/link restrictions at the commit boundary as well as entry.
        relative_file(workspace, name, existing=False)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_workspace_file(workspace, action, *, show_mismatch=False):
    """Host-side text edits only; no execution, guessing, or automatic code repair."""
    path = relative_file(workspace, action["path"], existing=action["action"] == "edit")
    before = gen.sha(path) if path.exists() else None
    if action["action"] == "write":
        content = action["content"]
    else:
        with path.open(encoding="utf-8", newline="") as stream:
            content = stream.read()
        count = content.count(action["old"])
        if count != 1:
            message = (
                f"Edit requires one exact match; found {count}. Read the file and supply unique old text."
            )
            if show_mismatch:
                message += (
                    f"\nCurrent text from character 0 ({min(6000, len(content))} of {len(content)} characters, "
                    f"SHA-256 {before}). Copy the relevant text exactly:\n" + content[:6000]
                )
            raise ValueError(message)
        content = content.replace(action["old"], action["new"], 1)
    _replace_workspace_text(workspace, action["path"], content)
    return {
        "status": "saved",
        "path": action["path"],
        "before_sha256": before,
        "sha256": gen.sha(path),
        "bytes": path.stat().st_size,
    }


def public_file(workspace, bundle, name):
    """Resolve a read without expanding the sandbox's two permitted data roots."""
    if not isinstance(name, str) or not name:
        raise ValueError("Expected a file path")
    path = Path(name)
    if not path.is_absolute():
        return relative_file(workspace, name)
    for root in (Path(workspace).resolve(), Path(bundle).resolve()):
        if path.is_relative_to(root):
            return relative_file(root, str(path.relative_to(root)))
    raise ValueError("Absolute read path is outside the workspace and public bundle")


def tree_identity(directory, *, skip_benchmark_cache=False, immutable=False):
    """An incomplete scan must never match an empty workspace or snapshot."""
    directory = Path(directory)
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Expected an ordinary workspace directory")

    def unreadable(error):
        raise ValueError("Cannot verify the complete workspace") from error

    result = {}
    for root, directories, files in os.walk(directory, onerror=unreadable):
        directories.sort()
        if skip_benchmark_cache and Path(root) == directory and ".quiblet-benchmark" in directories:
            if (directory / ".quiblet-benchmark").is_symlink():
                raise ValueError("Workspace benchmark cache cannot be a symlink")
            directories.remove(".quiblet-benchmark")
        for name in sorted(directories + files):
            path = Path(root, name)
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode):
                raise ValueError("Workspace contains a symlink: " + str(path.relative_to(directory)))
            if stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                result[str(path.relative_to(directory))] = (
                    gen.immutable_digest(path) if immutable else gen.sha(path)
                )
            elif not stat.S_ISDIR(info.st_mode):
                raise ValueError("Workspace contains a hard link or nonregular file")
    return result


def snapshot(directory, output):
    from .research_workspace import copy_asset

    def preserve(source, destination):
        copy_asset(source, destination)
        shutil.copystat(source, destination)
        return destination

    def ignore_cache(root, entries):
        if Path(root) == Path(directory) and ".quiblet-benchmark" in entries:
            if (Path(root) / ".quiblet-benchmark").is_dir():
                return [".quiblet-benchmark"]
        return []

    identity = tree_identity(directory, skip_benchmark_cache=True)
    shutil.copytree(directory, output, ignore=ignore_cache, copy_function=preserve)
    if tree_identity(output) != identity or tree_identity(directory, skip_benchmark_cache=True) != identity:
        raise ValueError("Workspace changed during snapshot")
    return identity


def read_page(path, offset=0, length=12000):
    # Complete logs may be much larger than the model's context or host RAM.
    if type(offset) is not int or offset < 0 or type(length) is not int or length < 1:
        raise ValueError("Page offset must be a nonnegative integer and length a positive integer")
    length = min(length, MAX_PAGE_CHARACTERS)
    count, pieces = 0, []
    with Path(path).open(errors="replace") as stream:
        while chunk := stream.read(65536):
            end = count + len(chunk)
            if count < offset + length and end > offset:
                pieces.append(chunk[max(0, offset - count) : max(0, offset + length - count)])
            count = end
    return {
        "text": "".join(pieces),
        "offset": offset,
        "characters": count,
        "more": offset + length < count,
        "next_offset": offset + length if offset + length < count else None,
        "sha256": gen.sha(path),
    }


def execution_feedback(result, command, *, probe=False):
    feedback = {key: result[key] for key in ("status", "returncode", "error") if key in result}
    if command is not None:
        feedback["command"] = command
    if result.get("supervision"):
        feedback["interruption"] = {key: result["supervision"][key] for key in ("reason", "scope", "message")}
    if command is not None and result.get("workspace") and not probe:
        feedback["execution_working_directory"] = result["workspace"]
    for stream in ("stdout", "stderr"):
        # Loader progress can vary on identical probes. Keep it out of the
        # conversation and cycle detector, but available via inspect(command=N).
        if probe and stream == "stderr" and result["status"] == "ok":
            continue
        path = result.get(stream, {}).get("path")
        if path and Path(path).is_file():
            # Experiments often print their measurement after a long model description.
            head, tail = (600, 600) if probe else (2000, 1500)
            feedback[stream] = read_page(path, length=head if stream == "stdout" else 12000)
            if stream == "stdout" and feedback[stream]["more"]:
                end = feedback[stream]["characters"]
                start = max(head, end - tail)
                feedback["stdout_tail"] = {
                    "label": "End of stdout. Use inspect with next_offset for intervening characters.",
                    **read_page(path, start, tail),
                }
            if stream == "stderr" and feedback[stream]["more"]:
                feedback["stderr_tail"] = {
                    "label": "End of stderr; the complete log remains available through inspect.",
                    **read_page(path, max(0, feedback[stream]["characters"] - 4000), 4000),
                }
    return feedback


def interrupted_execution(directory, error):
    """Retain the executor's durable receipt even when it re-raises interruption."""
    receipt = Path(directory) / "execution.json"
    if receipt.is_file():
        result = gen.read(receipt)
        result.update(receipt_path=str(receipt), receipt_sha256=gen.sha(receipt))
    else:
        result = {"status": "no_execution_receipt", "costs_available": False}
    result["controller_exception"] = type(error).__name__ + ": " + str(error)
    return result


def cycle_observation(feedback):
    """Compare observations, not changing command/test ordinals or log receipts."""
    if isinstance(feedback, dict):
        return {
            key: cycle_observation(value)
            for key, value in feedback.items()
            if key not in {"command", "test", "sha256", "wall_seconds", "elapsed_seconds"}
        }
    if isinstance(feedback, list):
        return [cycle_observation(value) for value in feedback]
    return feedback


def run_strategy(snapshot_dir, strategy, bundle, output, *, interpreter=".venv/bin/python", control=None):
    """Execute only inside the worker. The returned filename is untrusted data."""
    from .cases import QUALIFIED_CAUSAL_CHECKPOINTS
    from .research_workspace import copy_public_tree, execute
    from .score_tools import baseline_exports

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    work = output / "work"
    # Development tests and independent reuse expose the same layout. A path
    # to the code, case or working directory must not identify the control.
    with tempfile.TemporaryDirectory(prefix="quiblet-worker-") as temporary:
        root = Path(temporary).resolve()
        case, scripts, scratch = root / "case", root / "scripts", root / "work"
        copy_public_tree(bundle, case)
        copy_public_tree(snapshot_dir, scripts)
        reads = [case, scripts]
        scores_dir = None
        if (case / "case.json").is_file() and gen.read(case / "case.json").get(
            "interface"
        ) == QUALIFIED_CAUSAL_CHECKPOINTS:
            # Rebuild input rows from this case even when replaying on a different target.
            # Development-only candidate results belong to the investigation session.
            scores_dir = root / "public-scores"
            baseline_exports(case, scores_dir)
            reads.append(scores_dir)
        strategy_path = relative_file(scripts, strategy)
        scratch.mkdir()
        code = (
            "import importlib.util, json, os, sys\n"
            "from pathlib import Path\n"
            f"sys.path[:0] = {list(dict.fromkeys([str(strategy_path.parent), str(scripts)]))!r}\n"
            f"spec = importlib.util.spec_from_file_location('submitted_strategy', {str(strategy_path)!r})\n"
            "module = importlib.util.module_from_spec(spec)\n"
            "if 'SCORES_DIR' in os.environ: module.SCORES_DIR = Path(os.environ['SCORES_DIR'])\n"
            "spec.loader.exec_module(module)\n"
            f"output_dir = Path({str(scratch)!r})\n"
            f"result = module.investigate({str(case)!r}, str(output_dir))\n"
            "patch = Path('patch.safetensors' if result is None else result)\n"
            "if patch.is_absolute(): patch = patch.relative_to(output_dir)\n"
            "with (output_dir / '_submission.json').open('w') as f: json.dump({'patch':str(patch)}, f)\n"
        )
        try:
            execution = execute(
                code,
                scratch,
                readonly=reads,
                case_directory=case,
                scores_directory=scores_dir,
                output=output / "execution",
                interpreter=interpreter,
                **({"control": control} if control is not None else {}),
            )
        finally:
            shutil.move(str(scratch), work)
    result = {"execution": execution, "patch": None}
    if execution["status"] == "ok":
        try:
            receipt = gen.read(relative_file(work, "_submission.json"))
            patch = relative_file(work, receipt["patch"])
            result.update(patch=str(patch), patch_sha256=gen.sha(patch))
        except (ValueError, KeyError, TypeError, OSError) as error:
            result["error"] = str(error)
    return result


def controlled_process(command, output, *, control, rss_limit_bytes=None):
    """Run trusted host work with the same cancellation as investigator tools."""
    from .supervision import kill_process_group

    started = time.monotonic()
    output = Path(output)
    log_path = output.with_suffix(".log")
    result = {"status": "running", "log": str(log_path), "returncode": None}
    process = None
    if rss_limit_bytes is not None:
        from .research_workspace import _group_memory_reader

        if type(rss_limit_bytes) is not int or rss_limit_bytes <= 0:
            raise ValueError("Worker RSS ceiling must be a positive byte count")
        result.update(rss_scope="process_group", rss_limit_bytes=rss_limit_bytes, peak_rss_bytes_observed=0)
    missing = 0
    try:
        with log_path.open("w") as log:
            # A request already present at dispatch must not start a worker,
            # even if it would exit before the first monitor sample.
            if (event := control.poll()) is not None:
                result.update(status=event["reason"], supervision=event)
                return result
            if rss_limit_bytes is not None:
                resident = _group_memory_reader()
            process = subprocess.Popen(
                command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
            while process.poll() is None:
                event = control.poll()
                if event is not None:
                    result.update(status=event["reason"], supervision=event)
                    kill_process_group(process)
                    break
                if rss_limit_bytes is not None:
                    current = resident(process.pid)
                    missing = missing + 1 if current is None else 0
                    result["peak_rss_bytes_observed"] = max(result["peak_rss_bytes_observed"], current or 0)
                    if missing >= 2 and process.poll() is None:
                        result["status"] = "monitor_failed"
                    elif (current or 0) > rss_limit_bytes:
                        result["status"] = "memory_exceeded"
                    if result["status"] != "running":
                        kill_process_group(process)
                        break
                time.sleep(0.02 if rss_limit_bytes is not None else 0.05)
    except BaseException as error:
        result.update(status="host_process_error", error=type(error).__name__ + ": " + str(error))
        raise
    finally:
        if process is not None:
            if process.poll() is None:
                kill_process_group(process)
            result["returncode"] = process.wait()
        result["wall_seconds"] = time.monotonic() - started
        if log_path.exists():
            result["log_sha256"] = gen.sha(log_path)
        if result["status"] == "running":
            result["status"] = "ok" if result["returncode"] == 0 else "error"
        gen.write(output.with_suffix(".process.json"), result)
    return result


def development_process(
    private_manifest, patch, output, *, interpreter, control, limit=None, episode_bundle=None
):
    """Keep trusted FIT/VERIFY checking cancellable without running submitted code."""
    command = [
        str(Path(interpreter).absolute()),
        "-c",
        "import json, sys; from quiblet.public_patch import evaluate_public_test; "
        "evaluate_public_test(*sys.argv[1:4], limit=json.loads(sys.argv[4]), episode_bundle=sys.argv[5] or None)",
        str(private_manifest),
        str(patch),
        str(output),
        json.dumps(limit),
        str(episode_bundle or ""),
    ]
    result = controlled_process(command, output, control=control)
    if result["status"] == "ok" and not Path(output).is_file():
        result.update(status="error", error="No development report was produced")
        gen.write(Path(output).with_suffix(".process.json"), result)
    return result


def test_strategy(
    workspace,
    strategy,
    bundle,
    private_manifest,
    output,
    *,
    interpreter=".venv/bin/python",
    control=None,
    limit=None,
    episode_cache=False,
):
    from .public_patch import evaluate_public_test
    from .research_case import validate_patch

    path = relative_file(workspace, strategy)
    # A case-insensitive lookup can succeed with a spelling missing from the
    # snapshot. Reject it as an ordinary tool mistake before allocating a test.
    parts = Path(strategy).parts
    if (
        path.suffix != ".py"
        or parts[0] == ".quiblet-benchmark"
        or any(
            part not in os.listdir(parent)
            for part, parent in zip(reversed(parts), path.parents, strict=False)
        )
    ):
        raise ValueError(
            "Use the exact workspace .py filename, including capitalization, outside the benchmark cache"
        )
    started = time.monotonic()
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    result = {
        "strategy": strategy,
        "files": None,
        "snapshot": str(output / "snapshot"),
        "valid": False,
        "execution": {"status": "not_executed"},
    }
    if limit is not None:
        result["public_limit_per_split"] = limit
    try:
        result["files"] = snapshot(workspace, output / "snapshot")
        result.update(
            run_strategy(
                output / "snapshot",
                strategy,
                bundle,
                output / "run",
                interpreter=interpreter,
                **({"control": control} if control is not None else {}),
            )
        )
        if result["execution"].get("supervision"):
            result["supervision"] = result["execution"]["supervision"]
        if result.get("patch"):
            result["validation"] = validate_patch(bundle, result["patch"])
            episode_bundle = bundle if episode_cache else None
            if control is None:
                result["development"] = evaluate_public_test(
                    private_manifest,
                    result["patch"],
                    output / "development.json",
                    limit=limit,
                    episode_bundle=episode_bundle,
                )
            else:
                checked = development_process(
                    private_manifest,
                    result["patch"],
                    output / "development.json",
                    interpreter=interpreter,
                    control=control,
                    limit=limit,
                    episode_bundle=episode_bundle,
                )
                result["development_process"] = checked
                if checked.get("supervision"):
                    result["supervision"] = checked["supervision"]
                if checked["status"] != "ok":
                    raise ValueError(
                        "Development checking " + checked["status"] + "; no submission was accepted"
                    )
                result["development"] = gen.read(output / "development.json")
            if gen.sha(result["patch"]) != result["patch_sha256"]:
                raise ValueError("Patch changed while evaluating")
            result["valid"] = True
    except BaseException as error:
        result["error"] = type(error).__name__ + ": " + str(error)
        if (
            result["execution"]["status"] == "not_executed"
            and (output / "run/execution/execution.json").is_file()
        ):
            result["execution"] = interrupted_execution(output / "run/execution", error)
        if isinstance(error, (KeyboardInterrupt, SystemExit)):
            raise
    finally:
        result["wall_seconds"] = time.monotonic() - started
        gen.write(output / "test.json", result)
    return result


def select_test(tests, index):
    if type(index) is not int or not 0 <= index < len(tests) or not tests[index]["valid"]:
        raise ValueError("Finish must select a successfully executed and validated test")
    row = tests[index]
    if tree_identity(row["snapshot"]) != row["files"] or gen.sha(row["patch"]) != row["patch_sha256"]:
        raise ValueError("Tested workspace or patch changed")
    return {
        "test": index,
        "strategy": row["strategy"],
        "snapshot": row["snapshot"],
        "files": row["files"],
        "patch": row["patch"],
        "patch_sha256": row["patch_sha256"],
    }


def public_development(report):
    """Only measured development outcomes may enter a qualified investigator's feedback."""
    if report is None:
        return None

    def counts(items):
        return {
            "questions": items["n"],
            "reference_correct": items["reference_correct"],
            "updated_correct": items["original_correct"],
            "patched_correct": items["correct"],
            "regressed_in_update": items["affected"],
            "recovered": items["recovered"],
            "gained_in_update": items["gains"],
            "gains_lost_by_patch": items["gain_losses"],
            "previously_correct_lost_by_patch": items["losses"],
            "newly_correct": items["corrected_errors"],
        }

    public = {}
    for split, scores in report["scores"].items():
        if scores.get("format") == "screen":
            public[split] = {name: scores["summary"][name] for name in ("totals", "by_behavior")}
            continue
        grades = scores["grades"]
        public[split] = {
            "totals": counts(scores["totals"]),
            "by_behavior": {name: counts(item["items"]) for name, item in scores["behaviors"].items()},
            "changed_ids": {
                "newly_correct": [
                    key for key, ok in grades["updated"].items() if not ok and grades["proposed"][key]
                ],
                "newly_wrong": [
                    key for key, ok in grades["updated"].items() if ok and not grades["proposed"][key]
                ],
            },
        }
    feedback = {"scores": public}
    if "public_limit_per_split" in report:
        feedback["public_limit_per_split"] = report["public_limit_per_split"]
    return feedback


class WorkspaceActions:
    """Dispatch public workspace actions while the caller owns session state.

    The record and callbacks belong to the controller. This dispatcher preserves
    execution/test receipts and returns public feedback; it never reads CHECK
    results or dispatches an action again after interruption.
    """

    def __init__(
        self,
        *,
        output,
        workspace,
        bundle,
        private_manifest,
        record,
        execution_interpreter,
        control,
        handle_control,
        save,
        research_provider,
        research_policy,
        scores_directory=None,
        edit_probe=False,
    ):
        self.output = Path(output)
        self.workspace = Path(workspace)
        self.bundle = Path(bundle)
        self.scores_directory = scores_directory
        self.edit_probe = edit_probe
        self.private_manifest = Path(private_manifest)
        self.record = record
        self.execution_interpreter = execution_interpreter
        self.control = control
        self.handle_control = handle_control
        self.save = save
        if (research_provider, research_policy) != ("public_web", "open_workspace"):
            raise ValueError("Solo investigations require the public workspace research broker")

    def execute(self, action, turn):
        from .research_workspace import execute

        output, workspace, bundle = self.output, self.workspace, self.bundle
        private_manifest, record = self.private_manifest, self.record
        execution_interpreter, control = self.execution_interpreter, self.control
        handle_control, save = self.handle_control, self.save
        kind_action = action["action"]
        if kind_action == "write":
            return write_workspace_file(workspace, action)
        if kind_action in {"python", "run", "terminal"}:
            command = len(record["commands"])
            directory = output / f"command-{command:03d}"
            probe = kind_action == "python" and self.edit_probe
            script = None
            if kind_action == "run":
                path = relative_file(workspace, action["path"])
                source_bytes = path.read_bytes()
                script_path = output / f"command-{command:03d}-script.py"
                script_path.write_bytes(source_bytes)
                script = {"path": action["path"], "source": str(script_path), "sha256": gen.sha(script_path)}
                # Compile the captured bytes, not a second read of a mutable file.
                # Preserve its editable filename in tracebacks without importing
                # a workspace-shadowable launcher module such as runpy.
                code = (
                    f"import sys\n__file__ = {str(path)!r}\nsys.argv = [__file__]\n"
                    f"_quiblet_captured_script_bytes = {source_bytes!r}\n"
                    "exec(compile(_quiblet_captured_script_bytes, __file__, 'exec'), globals())\n"
                )
            elif probe:
                code = edit_program.probe_source(action["code"])
            else:
                code = action["command"] if kind_action == "terminal" else action["code"]
            try:
                extra_reads = [self.scores_directory] if self.scores_directory is not None else []
                # Only the disposable subdirectory is writable or importable by a probe.
                destination = (
                    tempfile.TemporaryDirectory(dir=workspace, prefix=f"probe-{command:03d}-")
                    if probe
                    else nullcontext(workspace)
                )
                with destination as working_directory:
                    result = execute(
                        code,
                        working_directory,
                        readonly=[bundle, *extra_reads],
                        output=directory,
                        interpreter=execution_interpreter,
                        case_directory=bundle,
                        **({"scores_directory": self.scores_directory} if extra_reads else {}),
                        **({"terminal": True} if kind_action == "terminal" else {}),
                        **({"control": control} if control is not None else {}),
                    )
            except BaseException as error:
                receipt = interrupted_execution(directory, error)
                if script is not None:
                    receipt["script"] = script
                record["commands"].append(receipt)
                raise
            record["commands"].append(result)
            if script is not None:
                result["script"] = script
            if result.get("supervision"):
                handle_control(
                    result["supervision"], turn, "terminal" if kind_action == "terminal" else "python"
                )
            feedback = execution_feedback(result, command, probe=probe)
            if script is not None:
                feedback["script"] = {key: script[key] for key in ("path", "sha256")}
            return feedback
        if kind_action == "test":
            index = len(record["tests"])
            directory = output / f"test-{index:03d}"
            inputs = edit_program.workspace(action["code"]) if "code" in action else nullcontext(workspace)
            try:
                with inputs as source:
                    result = test_strategy(
                        source,
                        action["strategy"],
                        bundle,
                        private_manifest,
                        directory,
                        interpreter=execution_interpreter,
                        limit=action.get("limit"),
                        episode_cache="learning" in record,
                        **({"control": control} if control is not None else {}),
                    )
            except BaseException as error:
                receipt = directory / "test.json"
                if receipt.is_file():
                    record["tests"].append(gen.read(receipt))
                elif directory.exists():
                    record["tests"].append(
                        {
                            "valid": False,
                            "strategy": action["strategy"],
                            "error": type(error).__name__ + ": " + str(error),
                            "execution": interrupted_execution(directory / "run/execution", error),
                        }
                    )
                raise
            record["tests"].append(result)
            if result.get("supervision"):
                handle_control(result["supervision"], turn, "test")
            return {
                "test": index,
                "valid": result["valid"],
                "development": public_development(result.get("development")),
                "error": result.get("error"),
                "execution": execution_feedback(result["execution"], None),
            }
        if kind_action == "finish":
            record["selection"] = select_test(record["tests"], action["test"])
            record.update(phase="finished", termination="model_finish")
            return {
                "status": "finished",
                "selected_test": action["test"],
                "patch_sha256": record["selection"]["patch_sha256"],
            }
        if kind_action == "stop":
            reason = {"reason": action["reason"]} if "reason" in action else {}
            record.update(phase="stopped", termination="model_stop", **reason)
            return {"status": "stopped", **reason}
        if kind_action == "inspect":
            if "test" in action:
                if action["test"] >= len(record["tests"]):
                    raise ValueError("No such test")
                execution = record["tests"][action["test"]]["execution"]
            else:
                if action["command"] >= len(record["commands"]):
                    raise ValueError("No such command")
                execution = record["commands"][action["command"]]
            stream = execution.get(action["stream"])
            if not stream:
                raise ValueError("This execution did not produce that stream")
            return read_page(stream["path"], action["offset"], action["length"])
        if kind_action == "research":
            index = len(record["research"])
            directory = output / f"research-{index:03d}"
            directory.mkdir()
            request = {
                "query": action["query"],
                "turn": turn,
                "request_sha256": fingerprint(action),
                "response_contract": "Return the public web results, downloads or packages requested, with provenance. Keep prior Quiblet solutions and evaluation answers outside this workspace.",
            }
            gen.write(directory / "request.json", request)
            row = {"request": str(directory / "request.json"), "query": action["query"]}
            record["research"].append(row)
            record.update(phase="awaiting_research", research_request=row["request"])
            save()
            if control is None:
                from .public_research import fulfill

                fulfill(directory / "request.json", policy="open_workspace", workspace=workspace)
            else:
                command = [
                    execution_interpreter,
                    "-m",
                    "quiblet.public_research",
                    str(directory / "request.json"),
                    "--policy",
                    "open_workspace",
                    "--workspace",
                    str(workspace),
                ]
                process = controlled_process(command, directory / "broker.json", control=control)
                row["process"] = process
                if process.get("supervision"):
                    handle_control(process["supervision"], turn, "research")
                    if record["phase"] != "stopped":
                        record["phase"] = "developing"
                    return {"type": "research_interrupted", "reason": process["supervision"]["message"]}
                if process["status"] != "ok" or not (directory / "response.json").is_file():
                    record["phase"] = "developing"
                    return {
                        "type": "research_error",
                        "reason": "Public source retrieval failed; no sources were returned.",
                    }
            record["phase"] = "developing"
            row["response_sha256"] = gen.sha(directory / "response.json")
            row["retrieval_sha256"] = gen.sha(directory / "retrieval.json")
            response = gen.read(directory / "response.json")
            if (
                not isinstance(response, dict)
                or response.get("query") != action["query"]
                or not isinstance(response.get("sources"), list)
            ):
                raise ValueError("Invalid research broker response")
            _replace_workspace_text(
                workspace,
                f"research/source-{index:03d}.json",
                json.dumps(response, ensure_ascii=False, indent=2),
            )
            record["phase"] = "developing"
            return {"type": "public_research", "untrusted_source_material": response}
        raise ValueError("Unknown action")
