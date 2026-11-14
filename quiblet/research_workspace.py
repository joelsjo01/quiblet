"""Persistent scientific workspace with fresh, OS-isolated Python executions.

The trusted caller alone chooses readable assets and the interpreter. Workers
can import installed numerical libraries and write their own workspace, but have
no repository, CHECK, credential, network or child-process access. Complete output
is spooled by the host; only genuine resource/interruption failures stop output.
"""

import json
import math
import os
from pathlib import Path
import platform
import resource
import selectors
import shutil
import signal
import subprocess
import tempfile
import threading
import time

from .cases import digest, write_json
from .sandbox import _memory_reader


DEFAULT_RSS_LIMIT = 8 << 30
_EXECUTION_LOCK = threading.Lock()


def _tree_safe(directory):
    """Do not stage links that could alias hidden data or immutable model files."""
    path = Path(directory)
    if path.is_symlink():
        raise ValueError("Workspace and asset roots cannot be symlinks")
    if not path.exists():
        raise FileNotFoundError(path)
    entries = [path] if path.is_file() else [path, *path.rglob("*")]
    for entry in entries:
        if entry.is_symlink() or (entry.is_file() and entry.stat().st_nlink != 1):
            raise ValueError("Staged files cannot contain symlinks or hard links: " + str(entry))
        if not entry.is_file() and not entry.is_dir():
            raise ValueError("Staged files must be ordinary files/directories")


def _roots(workspace, readonly, output):
    workspace, output = Path(workspace).absolute(), Path(output).absolute()
    repository = Path(__file__).resolve().parents[1]
    home = Path.home().resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    _tree_safe(workspace)
    workspace = workspace.resolve()
    if (workspace == home or repository.is_relative_to(workspace)
            or output.resolve().is_relative_to(workspace) or workspace.is_relative_to(output.resolve())):
        raise ValueError("Workspace/output must be isolated from each other and repository roots")
    if isinstance(readonly, (str, bytes, Path)):
        raise ValueError("Readonly assets must be an explicit caller-supplied sequence")
    reads = []
    for value in readonly:
        path = Path(value).absolute()
        _tree_safe(path)
        path = path.resolve()
        if (path == home or repository.is_relative_to(path) or workspace.is_relative_to(path)
                or path.is_relative_to(workspace) or output.resolve().is_relative_to(path)
                or path.is_relative_to(output.resolve())):
            raise ValueError("Readonly assets must not expose workspace, logs, home or repository roots")
        reads.append(path)
    if len(set(reads)) != len(reads):
        raise ValueError("Duplicate readonly asset roots")
    return workspace, reads, output.resolve()


def _runtime(interpreter):
    """Resolve the venv's packages before replacing its macOS launcher executable."""
    requested = str(Path(interpreter).absolute())
    probe_source = """import ctypes,json,os,sys,sysconfig,ssl,sqlite3,lzma,bz2
d=ctypes.CDLL(None)
d._dyld_image_count.restype=ctypes.c_uint32
d._dyld_get_image_name.argtypes=[ctypes.c_uint32]
d._dyld_get_image_name.restype=ctypes.c_char_p
libraries=[d._dyld_get_image_name(i).decode() for i in range(d._dyld_image_count())]
certificate=ssl.get_default_verify_paths().cafile
if certificate: libraries.append(certificate)
print(json.dumps({'prefix':sys.base_prefix,'packages':list(set([sysconfig.get_path('purelib'),sysconfig.get_path('platlib')])),
                  'libraries':[p for p in libraries if os.path.isfile(p)]}))
"""
    probe = subprocess.run([requested, "-I", "-c", probe_source],
        capture_output=True, text=True, check=True,
        env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"})
    info = json.loads(probe.stdout)
    prefix = Path(info["prefix"]).resolve()
    packages = [Path(p).resolve() for p in info["packages"]]
    if prefix == Path("/") or not prefix.is_dir() or any(not p.is_dir() for p in packages):
        raise ValueError("Invalid interpreter runtime/package roots")
    executable = Path(requested).resolve()
    framework = prefix / "Resources/Python.app/Contents/MacOS/Python"
    if framework.is_file():
        executable = framework
    # dyld reports resolved Cellar files, while extension install-names may use
    # Homebrew /opt aliases (including differently named version symlinks).
    # Permit only aliases resolving to an already loaded file, not whole dirs.
    libraries = {value for p in info["libraries"] for value in (Path(p).absolute(), Path(p).resolve())}
    for library in list(libraries):
        parts = library.parts
        if "Cellar" not in parts:
            continue
        index = parts.index("Cellar")
        if len(parts) <= index + 3:
            continue
        alias_dir = Path(*parts[:index]) / "opt" / parts[index + 1] / Path(*parts[index + 3:-1])
        if alias_dir.is_dir():
            libraries.update(p for p in alias_dir.iterdir() if p.is_file() and p.resolve() == library.resolve())
    libraries = sorted(libraries)
    return executable, prefix, packages, libraries


def _profile(workspace, readonly, runtime_reads, executable, bootstrap, source):
    read_directories = {str(workspace), "/System/Library", "/usr/lib"}
    read_files = {str(executable), str(bootstrap), str(source), "/", "/dev/null", "/dev/urandom", "/dev/random"}
    for path in [*readonly, *runtime_reads]:
        (read_directories if Path(path).is_dir() else read_files).add(str(path))
    metadata = {"/"}
    for path in read_directories | read_files:
        metadata.update(str(p) for p in Path(path).parents)
    quote = json.dumps
    return "\n".join([
        "(version 1)", "(deny default)",
        f"(allow process-exec (literal {quote(str(executable))}))",
        "(allow sysctl-read)",
        "(allow file-read* " + " ".join(f"(subpath {quote(p)})" for p in sorted(read_directories))
        + " " + " ".join(f"(literal {quote(p)})" for p in sorted(read_files)) + ")",
        "(allow file-read-metadata " + " ".join(f"(literal {quote(p)})" for p in sorted(metadata)) + ")",
        f"(allow file-write* (subpath {quote(str(workspace))}) (literal \"/dev/null\"))",
    ])


def _bootstrap(source, workspace, import_paths):
    # Do not call site.addsitedir: that would execute arbitrary .pth startup code.
    # -I -S excludes cwd, PYTHONPATH, user site, sitecustomize and venv .pth files.
    return "\n".join([
        "import os, resource, sys, types",
        "resource.setrlimit(resource.RLIMIT_CORE, (0, 0))",
        "resource.setrlimit(resource.RLIMIT_NOFILE, (1024, 1024))",
        f"sys.path[:0] = {repr([str(workspace), *[str(p) for p in import_paths]])}",
        f"os.chdir({str(workspace)!r})",
        f"sys.argv = [{str(source)!r}]",
        f"_source = open({str(source)!r}, encoding='utf-8').read()",
        "_main = types.ModuleType('__main__')",
        f"_main.__file__ = {str(source)!r}",
        "sys.modules['__main__'] = _main",
        f"exec(compile(_source, {str(source)!r}, 'exec'), _main.__dict__)",
        "",
    ])


def _kill(process):
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError:
        if process.poll() is None:
            process.kill()


def execute(source, workspace, *, readonly, output, interpreter=".venv/bin/python",
            seconds=None, rss_limit_bytes=DEFAULT_RSS_LIMIT):
    """Execute a complete Python cell; persistent files, fresh process/model state.

    ``readonly`` is trusted orchestration input, never copied from a model action.
    There is no default wall deadline or output quota. The default 8 GiB sampled
    RSS safeguard reserves half of the local 16 GiB machine for macOS/controller;
    it is not a claim that a larger process cannot run. External termination,
    memory limits and optional caller-requested deadlines are reported failures.

    CPU seconds cover this call's child processes, including its interpreter
    probe. Executions are serialized here so these counters do not overlap other
    calls to this executor. A caller must also avoid unrelated child processes
    during the call. Peak RSS is a sampled lower bound, not exact maximum usage.
    """
    if not isinstance(source, str):
        raise ValueError("Python source must be text")
    if seconds is not None and (type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0):
        raise ValueError("Optional execution deadline must be positive and finite")
    if type(rss_limit_bytes) is not int or rss_limit_bytes <= 0:
        raise ValueError("RSS safeguard must be a positive integer byte count")
    with _EXECUTION_LOCK:
        return _execute(source, workspace, readonly, output, interpreter, seconds, rss_limit_bytes)


def _execute(source, workspace, readonly, output, interpreter, seconds, rss_limit_bytes):
    started = time.monotonic()
    cpu_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    workspace, readonly, output = _roots(workspace, readonly, output)
    output.mkdir(parents=True, exist_ok=False)
    source_path, stdout_path, stderr_path = (output / name for name in ("source.py", "stdout.txt", "stderr.txt"))
    source_path.write_text(source, encoding="utf-8")
    result = {"status": "starting", "returncode": None, "workspace": str(workspace),
              "readonly": [str(p) for p in readonly], "source_sha256": digest(source_path),
              "seconds_limit": seconds, "rss_limit_bytes": rss_limit_bytes,
              "peak_rss_bytes_observed": 0, "network_allowed": False, "fork_allowed": False,
              "output_truncated": False}
    process, monitor, selector = None, None, None
    stopped = threading.Event()
    violations = []
    interrupted = None
    output_drained = False
    stdout_path.touch(); stderr_path.touch()
    try:
        sandbox = shutil.which("sandbox-exec")
        if platform.system() != "Darwin" or not sandbox:
            result.update(status="sandbox_unavailable", error="macOS sandbox-exec is required")
            return result
        executable, prefix, packages, libraries = _runtime(interpreter)
        resident = _memory_reader()
        for name in (".tmp", ".cache/torch", ".cache/huggingface", ".cache/matplotlib"):
            (workspace / name).mkdir(parents=True, exist_ok=True)
        environment = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "TMPDIR": str(workspace / ".tmp"),
                       "XDG_CACHE_HOME": str(workspace / ".cache"), "TORCH_HOME": str(workspace / ".cache/torch"),
                       "HF_HOME": str(workspace / ".cache/huggingface"), "HF_HUB_OFFLINE": "1",
                       "TRANSFORMERS_OFFLINE": "1", "MPLCONFIGDIR": str(workspace / ".cache/matplotlib"),
                       "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
                       "VECLIB_MAXIMUM_THREADS": "4", "TOKENIZERS_PARALLELISM": "false", "JOBLIB_MULTIPROCESSING": "0"}
        with tempfile.TemporaryDirectory(prefix="quiblet-research-bootstrap-") as temporary:
            bootstrap = Path(temporary).resolve() / "bootstrap.py"
            bootstrap.write_text(_bootstrap(source_path, workspace, [*packages, *[p for p in readonly if p.is_dir()]]))
            (output / "bootstrap.py").write_bytes(bootstrap.read_bytes())
            result["bootstrap_sha256"] = digest(output / "bootstrap.py")
            profile = _profile(workspace, readonly, [prefix, *packages, *libraries], executable, bootstrap, source_path)
            (output / "sandbox.sb").write_text(profile)
            result["sandbox_profile_sha256"] = digest(output / "sandbox.sb")
            result["interpreter"] = str(executable)
            result["package_roots"] = [str(p) for p in packages]
            result["runtime_library_files"] = [str(p) for p in libraries]
            process = subprocess.Popen([sandbox, "-p", profile, str(executable), "-u", "-I", "-S", "-B", str(bootstrap)],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                cwd=workspace, env=environment, close_fds=True, start_new_session=True, bufsize=0)
            result.update(status="running", pid=process.pid, setup_seconds=time.monotonic() - started)
            write_json(output / "execution.json", result)
            deadline = time.monotonic() + seconds if seconds is not None else None

            def watch():
                missing = 0
                while not stopped.wait(.02) and process.poll() is None:
                    value = resident(process.pid)
                    missing = missing + 1 if value is None else 0
                    if value is not None:
                        result["peak_rss_bytes_observed"] = max(result["peak_rss_bytes_observed"], value)
                    if value is not None and value > rss_limit_bytes:
                        violations.append(("memory_exceeded", "Worker exceeded declared RSS safeguard"))
                    elif missing >= 2 and process.poll() is None:
                        violations.append(("monitor_failed", "Worker RSS could not be monitored"))
                    elif deadline is not None and time.monotonic() >= deadline:
                        violations.append(("timeout", "Caller-requested execution deadline exceeded"))
                    if violations:
                        _kill(process)
                        return

            monitor = threading.Thread(target=watch, daemon=True)
            monitor.start()
            selector = selectors.DefaultSelector()
            with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
                for stream, destination in ((process.stdout, stdout), (process.stderr, stderr)):
                    os.set_blocking(stream.fileno(), False)
                    selector.register(stream, selectors.EVENT_READ, destination)
                while selector.get_map():
                    for key, _ in selector.select(.1):
                        chunk = os.read(key.fd, 65536)
                        if chunk:
                            key.data.write(chunk)
                            key.data.flush()
                        else:
                            selector.unregister(key.fileobj)
                output_drained = True
                process.wait()
            result.update(status="ok" if process.returncode == 0 else "execution_error", returncode=process.returncode)
            if process.returncode:
                result["error"] = "Worker exited without success; complete traceback/output retained"
    except BaseException as error:
        result.update(status="interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "executor_error",
                      error=type(error).__name__ + ": " + str(error))
        interrupted = error if isinstance(error, (KeyboardInterrupt, SystemExit)) else None
    finally:
        stopped.set()
        if monitor is not None:
            monitor.join(timeout=1)
        if process is not None:
            _kill(process)
            process.wait()
            result["returncode"] = process.returncode
            for stream in (process.stdout, process.stderr):
                stream.close()
        if selector is not None:
            selector.close()
        if violations:
            result["status"], result["error"] = violations[0]
        cpu_after = resource.getrusage(resource.RUSAGE_CHILDREN)
        result.update(wall_seconds=time.monotonic() - started,
                      cpu_user_seconds=cpu_after.ru_utime - cpu_before.ru_utime,
                      cpu_system_seconds=cpu_after.ru_stime - cpu_before.ru_stime,
                      cpu_accounting="Child CPU includes interpreter probe; no concurrent child work may be charged separately.",
                      memory_accounting="20 ms process RSS samples are a lower bound on peak; threshold may overshoot between samples.")
        result["output_complete"] = process is None or output_drained
        for name, path in (("stdout", stdout_path), ("stderr", stderr_path)):
            result[name] = {"path": str(path), "bytes": path.stat().st_size, "sha256": digest(path)}
        write_json(output / "execution.json", result)
    if interrupted is not None:
        raise interrupted
    return result
