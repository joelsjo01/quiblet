"""Execute untrusted investigation code behind the macOS Seatbelt boundary.

Only describe/evaluate RPCs reach the trusted handler. The handler must enforce
its own target-execution bounds: wall time can overshoot by one synchronous
handler call. A worker result is an unverified candidate, never checker truth.
Unsupported systems and unavailable OS isolation fail closed.
"""

import ctypes
import json
import math
import os
from pathlib import Path
import platform
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time


MAX_MESSAGE = 65536
MAX_OUTPUT = 1 << 20
MAX_STDERR = 16384
MAX_MEMORY = 512 << 20


def _reject_constant(value):
    raise ValueError(f"non-finite JSON constant: {value}")


def _memory_reader():
    # Darwin proc_taskinfo: six uint64_t followed by twelve int32_t; resident
    # bytes is the second uint64_t (SDK sys/proc_info.h, PROC_PIDTASKINFO=4).
    function = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pidinfo
    function.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
                         ctypes.c_void_p, ctypes.c_int]
    function.restype = ctypes.c_int

    def resident(pid):
        info = (ctypes.c_uint64 * 12)()
        size = function(pid, 4, 0, info, ctypes.sizeof(info))
        return info[1] if size == ctypes.sizeof(info) else None
    return resident


def _profile(directory, executable, prefix):
    """Permit interpreter/runtime reads, never repository, user home or cache."""
    reads = {directory, prefix, "/System/Library", "/usr/lib"}
    # dyld needs to read the root directory itself. This literal grants no
    # recursive access to its children.
    literals = {executable, "/", "/dev/null", "/dev/urandom", "/dev/random"}
    metadata = {"/"}
    for path in reads | literals:
        metadata.update(str(p) for p in Path(path).parents)
    quote = json.dumps
    return "\n".join([
        "(version 1)", "(deny default)",
        # Only the interpreter can exec, including the first sandbox-exec exec.
        # Re-exec cannot remove Seatbelt or inherited resource limits. No forks.
        f"(allow process-exec (literal {quote(executable)}))",
        "(allow sysctl-read)",
        "(allow file-read* " + " ".join(f"(subpath {quote(p)})" for p in reads)
        + " " + " ".join(f"(literal {quote(p)})" for p in literals) + ")",
        "(allow file-read-metadata "
        + " ".join(f"(literal {quote(p)})" for p in metadata) + ")",
    ])


def run_strategy(source, handler, *, seconds=10, max_calls=40,
                 interpreter=sys.executable):
    """Return JSON-serializable status, candidate, calls, stderr and elapsed time.

    handler(method, args) returns a dict. Methods are describe({}) and
    evaluate({"candidate": dict, optional "indices": list[int]}) and
    examples({"indices": list[int]}). All consume one call. Source, messages and
    total output are bounded. A watchdog checks RSS and the worker deadline every
    20ms, including during handler execution; RSS can overshoot between checks.
    """
    started = time.monotonic()
    result = {"status": "error", "candidate": None, "calls": [], "stderr": ""}

    def finish(status, error=None):
        result["status"] = status
        if error:
            result["error"] = str(error)[:2000]
        result["elapsed_seconds"] = time.monotonic() - started
        return result

    if not isinstance(source, str) or len(source.encode()) > MAX_MESSAGE:
        return finish("error", "strategy source exceeds limit or is not text")
    if (not isinstance(seconds, (int, float)) or isinstance(seconds, bool)
            or not math.isfinite(seconds) or not 0 < seconds <= 3600
            or type(max_calls) is not int or not 0 <= max_calls <= 8192):
        raise ValueError("invalid time or call budget")
    sandbox = shutil.which("sandbox-exec")
    if platform.system() != "Darwin" or sandbox is None:
        return finish("sandbox_unavailable", "macOS sandbox-exec is required")
    executable = str(Path(interpreter).resolve())
    environment = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"}
    try:
        probe = subprocess.run(
            [executable, "-I", "-S", "-c", "import sys; print(sys.base_prefix)"],
            capture_output=True, text=True, timeout=5, check=True,
            env=environment,
        )
        prefix = str(Path(probe.stdout.strip()).resolve())
        if prefix == "/" or not Path(prefix).is_dir():
            return finish("sandbox_unavailable", "invalid interpreter prefix")
        # Homebrew framework bin/python is a launcher using posix_spawn. Invoke
        # the actual runtime directly so no process-fork permission is needed.
        framework_runtime = Path(prefix, "Resources/Python.app/Contents/MacOS/Python")
        if framework_runtime.is_file():
            executable = str(framework_runtime.resolve())
        resident = _memory_reader()
    except (OSError, subprocess.SubprocessError) as exc:
        return finish("sandbox_unavailable", exc)

    with tempfile.TemporaryDirectory(prefix="quiblet-policy-") as temporary:
        directory = str(Path(temporary).resolve())
        worker = Path(directory, "worker.py")
        strategy = Path(directory, "strategy.py")
        worker.write_bytes(Path(__file__).with_name("policy_worker.py").read_bytes())
        strategy.write_text(source, encoding="utf-8")
        try:
            process = subprocess.Popen(
                [sandbox, "-p", _profile(directory, executable, prefix),
                 executable, "-I", "-S", "-B", str(worker), str(strategy), str(seconds)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                bufsize=0, cwd=directory, env=environment, start_new_session=True,
                close_fds=True,
            )
        except OSError as exc:
            return finish("sandbox_unavailable", exc)
        deadline = started + seconds
        violation = []
        stopped = threading.Event()

        def kill():
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except PermissionError:
                # Darwin may report EPERM for a group whose killed leader has
                # not yet been reaped. Never ignore a still-running child.
                if process.poll() is None:
                    process.kill()

        def watch():
            missing_reads = 0
            while not stopped.wait(0.02) and process.poll() is None:
                memory = resident(process.pid)
                # Darwin can stop exposing task info just before waitpid sees
                # an exiting child. Allow one missed sample, never continued
                # execution without a working memory monitor.
                missing_reads = missing_reads + 1 if memory is None else 0
                if time.monotonic() >= deadline:
                    violation.append(("timeout", "strategy wall-time limit exceeded"))
                elif missing_reads >= 2 and process.poll() is None:
                    violation.append(("error", "worker memory monitoring failed"))
                elif memory is not None and memory > MAX_MEMORY:
                    violation.append(("memory_exceeded", "worker resident-memory limit exceeded"))
                if violation:
                    kill()
                    return

        monitor = threading.Thread(target=watch, daemon=True)
        monitor.start()
        ready = False
        candidate = None
        pending = b""
        output = bytearray()
        stderr = bytearray()
        total_output = 0
        status, error = "error", "worker exited without a candidate"
        selector = selectors.DefaultSelector()
        for stream, tag in ((process.stdout, "stdout"), (process.stderr, "stderr")):
            os.set_blocking(stream.fileno(), False)
            selector.register(stream, selectors.EVENT_READ, tag)
        os.set_blocking(process.stdin.fileno(), False)
        try:
            while selector.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    status, error = "timeout", "strategy wall-time limit exceeded"
                    break
                events = selector.select(min(remaining, 0.1))
                for key, _ in events:
                    if key.data == "stdin":
                        written = os.write(key.fd, pending)
                        pending = pending[written:]
                        if not pending:
                            selector.unregister(key.fileobj)
                        continue
                    chunk = os.read(key.fd, 8192)
                    if not chunk:
                        selector.unregister(key.fileobj)
                        continue
                    total_output += len(chunk)
                    if total_output > MAX_OUTPUT:
                        raise ValueError("worker output exceeds byte limit")
                    if key.data == "stderr":
                        stderr.extend(chunk[:max(0, MAX_STDERR - len(stderr))])
                        continue
                    output.extend(chunk)
                    while b"\n" in output:
                        line, _, rest = output.partition(b"\n")
                        output[:] = rest
                        if len(line) > MAX_MESSAGE:
                            raise ValueError("worker message exceeds byte limit")
                        message = json.loads(line, parse_constant=_reject_constant)
                        if not isinstance(message, dict):
                            raise ValueError("worker message must be a dict")
                        kind = message.get("type")
                        if kind == "ready" and not ready:
                            ready = True
                        elif kind == "error":
                            raise ValueError(str(message.get("error", "worker failed")))
                        elif kind == "result" and ready and candidate is None:
                            candidate = message.get("candidate")
                            if not isinstance(candidate, dict):
                                raise ValueError("candidate must be a dict")
                        elif kind == "call" and ready and candidate is None:
                            method, args = message.get("method"), message.get("args")
                            indices = args.get("indices") if isinstance(args, dict) else None
                            valid_indices = isinstance(indices, list) and all(type(i) is int for i in indices)
                            valid = (method == "describe" and args == {}) or (
                                method == "evaluate" and isinstance(args, dict)
                                and set(args) in ({"candidate"}, {"candidate", "indices"})
                                and isinstance(args["candidate"], dict)
                                and ("indices" not in args or valid_indices)) or (
                                method == "examples" and isinstance(args, dict)
                                and set(args) == {"indices"} and valid_indices
                                and len(indices) <= 16)
                            if not valid or pending:
                                raise ValueError("forbidden or malformed tool call")
                            if len(result["calls"]) >= max_calls:
                                status = "budget_exceeded"
                                raise ValueError("strategy call budget exceeded")
                            if type(message.get("id")) is not int or message["id"] != len(result["calls"]) + 1:
                                raise ValueError("invalid tool call sequence")
                            record = {"method": method, "args": args}
                            result["calls"].append(record)
                            observation = handler(method, args)
                            if not isinstance(observation, dict):
                                raise ValueError("handler must return a dict")
                            pending = (json.dumps({"id": message["id"], "result": observation},
                                                  allow_nan=False) + "\n").encode()
                            if len(pending) > MAX_MESSAGE + 1:
                                raise ValueError("handler response exceeds byte limit")
                            record["result"] = observation
                            if time.monotonic() >= deadline:
                                status = "timeout"
                                raise ValueError("deadline exceeded during handler call")
                            selector.register(process.stdin, selectors.EVENT_WRITE, "stdin")
                        else:
                            raise ValueError("invalid worker protocol message")
                    if len(output) > MAX_MESSAGE:
                        raise ValueError("unterminated worker message exceeds byte limit")
            else:
                if output:
                    raise ValueError("unterminated worker message")
                process.wait(timeout=max(0.01, deadline - time.monotonic()))
                if candidate is not None and process.returncode == 0:
                    status, error = "ok", None
                    result["candidate"] = candidate
                elif not ready:
                    status = "sandbox_unavailable"
        except subprocess.TimeoutExpired:
            status, error = "timeout", "worker did not exit before deadline"
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        finally:
            # Kill the process group even after leader exit, defensively including
            # descendants if an OS regression ever permits process creation.
            stopped.set()
            monitor.join(timeout=1)
            kill()
            process.wait()
            result["returncode"] = process.returncode
            selector.close()
            for stream in (process.stdin, process.stdout, process.stderr):
                stream.close()
            result["stderr"] = stderr.decode("utf-8", errors="replace")
            if violation:
                status, error = violation[0]
                result["candidate"] = None
        return finish(status, error)
