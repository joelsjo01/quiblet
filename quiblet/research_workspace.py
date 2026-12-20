"""Persistent scientific workspace with fresh, OS-isolated Python executions.

The trusted caller alone chooses readable assets and the interpreter. Workers
can import installed numerical libraries and write their own workspace, but have
no repository, CHECK, credential, network or child-process access. Complete output
is spooled by the host; only genuine resource/interruption failures stop output.
"""

import ctypes
import inspect
import json
import math
import os
import platform
import resource
import selectors
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from .cases import digest, write_json
from .supervision import ControlledInterrupt, kill_process_group

DEFAULT_RSS_LIMIT = 8 << 30
_EXECUTION_LOCK = threading.Lock()


def _memory_reader():
    if platform.system() == "Linux":
        page_bytes = os.sysconf("SC_PAGE_SIZE")

        def linux_resident(pid):
            try:
                return int(Path(f"/proc/{pid}/statm").read_text().split()[1]) * page_bytes
            except (FileNotFoundError, ProcessLookupError):
                return None

        return linux_resident
    # Darwin proc_taskinfo: six uint64_t followed by twelve int32_t; resident
    # bytes is the second uint64_t (SDK sys/proc_info.h, PROC_PIDTASKINFO=4).
    function = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pidinfo
    function.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
    function.restype = ctypes.c_int
    last_rss = {}

    def resident(pid):
        info = (ctypes.c_uint64 * 12)()
        size = function(pid, 4, 0, info, ctypes.sizeof(info))
        if size == ctypes.sizeof(info):
            last_rss[pid] = info[1]
            return info[1]
        # Darwin can release the Mach task before waitpid can reap the process.
        # PROC_PIDT_SHORTBSDINFO with arg=1 also looks up zombies. The 64-byte
        # proc_bsdshortinfo has status at byte 12 and flags at byte 32.
        bsd = (ctypes.c_uint32 * 16)()
        size = function(pid, 13, 1, bsd, ctypes.sizeof(bsd))
        if size == ctypes.sizeof(bsd) and bsd[0] == pid and (bsd[3] == 5 or bsd[8] & 4):
            # SZOMB or PROC_FLAG_INEXIT: no user code can allocate more. Count
            # its last sample conservatively while other pipeline stages run.
            return last_rss.get(pid, 0)
        return None

    return resident


def _group_memory_reader():
    """Sample summed RSS for a trusted host job launched in its own process group.

    The benchmark wrapper delegates inference and grading to children. Shared
    resident pages can be counted more than once. Metal has separate counters.
    """
    resident = _memory_reader()
    if platform.system() == "Darwin":
        # macOS SDK libproc.h. proc_listpgrppids takes bytes and returns a PID count.
        list_group = ctypes.CDLL("/usr/lib/libproc.dylib").proc_listpgrppids
        list_group.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
        list_group.restype = ctypes.c_int

        def members(group):
            size = 16
            while True:
                pids = (ctypes.c_int * size)()
                count = list_group(group, pids, ctypes.sizeof(pids))
                if count < size:
                    return set(pids[: max(count, 0)])
                size *= 2
    else:

        def members(group):
            result = set()
            for name in os.listdir("/proc"):
                if name.isdecimal():
                    try:
                        if os.getpgid(int(name)) == group:
                            result.add(int(name))
                    except (ProcessLookupError, PermissionError):
                        continue
            return result

    def group_resident(group):
        pids = members(group)
        if group not in pids:
            return None
        total = 0
        for pid in pids:
            rss = resident(pid)
            if rss is None:
                if pid == group or pid in members(group):
                    return None
                continue  # Short-lived helper exited during the sample.
            total += rss
        return total

    return group_resident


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


def copy_asset(source_file, target_file):
    """Prefer independent copy-on-write clones for large files on the local Mac."""
    if os.stat(source_file).st_size >= 1024**2 and platform.system() == "Darwin":
        cloned = subprocess.run(
            ["/bin/cp", "-c", os.path.abspath(source_file), os.path.abspath(target_file)], capture_output=True
        )
        if cloned.returncode == 0:
            return target_file
    return shutil.copyfile(source_file, target_file)


def copy_public_tree(source, destination):
    """Create an independent view without carrying a host directory's name or links."""
    _tree_safe(source)
    shutil.copytree(source, destination, copy_function=copy_asset)


def _roots(workspace, readonly, output):
    workspace, output = Path(workspace).absolute(), Path(output).absolute()
    repository = Path(__file__).resolve().parents[1]
    home = Path.home().resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    _tree_safe(workspace)
    workspace = workspace.resolve()
    if (
        workspace == home
        or repository.is_relative_to(workspace)
        or output.resolve().is_relative_to(workspace)
        or workspace.is_relative_to(output.resolve())
    ):
        raise ValueError("Workspace/output must be isolated from each other and repository roots")
    if isinstance(readonly, (str, bytes, Path)):
        raise ValueError("Readonly assets must be an explicit caller-supplied sequence")
    reads = []
    for value in readonly:
        path = Path(value).absolute()
        _tree_safe(path)
        path = path.resolve()
        if (
            path == home
            or repository.is_relative_to(path)
            or workspace.is_relative_to(path)
            or path.is_relative_to(workspace)
            or output.resolve().is_relative_to(path)
            or path.is_relative_to(output.resolve())
        ):
            raise ValueError("Readonly assets must not expose workspace, logs, home or repository roots")
        reads.append(path)
    if len(set(reads)) != len(reads):
        raise ValueError("Duplicate readonly asset roots")
    return workspace, reads, output.resolve()


def _runtime(interpreter, control=None):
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
    command = [requested, "-I", "-c", probe_source]
    environment = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"}
    if control is None:
        probe = subprocess.run(command, capture_output=True, text=True, check=True, env=environment)
    else:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=environment,
            start_new_session=True,
        )
        try:
            while True:
                requested_stop = control.poll()
                if requested_stop is not None:
                    raise ControlledInterrupt(requested_stop)
                try:
                    stdout, stderr = process.communicate(timeout=0.05)
                    break
                except subprocess.TimeoutExpired:
                    continue
            probe = subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
            probe.check_returncode()
        finally:
            if process.poll() is None:
                kill_process_group(process)
            process.communicate()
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
        alias_dir = Path(*parts[:index]) / "opt" / parts[index + 1] / Path(*parts[index + 3 : -1])
        # A lookup through opt can first follow the opt directory symlink and
        # then the versionless library symlink in Cellar. Permit both names.
        for directory in {library.parent, alias_dir}:
            if directory.is_dir():
                libraries.update(
                    p for p in directory.iterdir() if p.is_file() and p.resolve() == library.resolve()
                )
    libraries = sorted(libraries)
    return executable, prefix, packages, libraries


def _profile(workspace, readonly, runtime_reads, executable, bootstrap, source, programs=()):
    read_directories = {str(workspace), "/System/Library", "/usr/lib"}
    read_files = {
        str(executable),
        str(bootstrap),
        str(source),
        "/",
        "/dev/null",
        "/dev/urandom",
        "/dev/random",
    }
    read_files.update(str(program) for program in programs)
    for path in [*readonly, *runtime_reads]:
        (read_directories if Path(path).is_dir() else read_files).add(str(path))
    metadata = {"/"}
    for path in read_directories | read_files:
        metadata.update(str(p) for p in Path(path).parents)
    quote = json.dumps
    return "\n".join(
        [
            "(version 1)",
            "(deny default)",
            "(allow process-exec "
            + " ".join(f"(literal {quote(str(p))})" for p in (executable, *programs))
            + ")",
            "(allow sysctl-read)",
            "(allow file-read* "
            + " ".join(f"(subpath {quote(p)})" for p in sorted(read_directories))
            + " "
            + " ".join(f"(literal {quote(p)})" for p in sorted(read_files))
            + ")",
            "(allow file-read-metadata " + " ".join(f"(literal {quote(p)})" for p in sorted(metadata)) + ")",
            f'(allow file-write* (subpath {quote(str(workspace))}) (literal "/dev/null"))',
        ]
    )


def _show_operand_types(error, source, workspace):
    """Runs inside the isolated child. Describe operands without printing their values."""
    import linecache
    import re
    import sys
    from pathlib import Path

    selected = None
    trace = error.__traceback__
    while trace:
        filename = Path(trace.tb_frame.f_code.co_filename)
        if filename == source or filename.is_relative_to(workspace):
            selected = trace
        trace = trace.tb_next
    if selected is None:
        return
    frame = selected.tb_frame
    filename = frame.f_code.co_filename
    statement = linecache.getline(filename, selected.tb_lineno)
    names = dict.fromkeys(re.findall(r"\b[A-Za-z][A-Za-z_0-9]*\b", statement))
    variables = []
    for name in names:
        if name not in frame.f_locals:
            continue
        value = frame.f_locals[name]
        kind = type(value)
        description = kind.__name__[:100]
        if kind in (list, tuple, dict, set, str, bytes):
            description += f"(len={len(value)})"
        elif (kind.__module__, kind.__name__) in {
            ("torch", "Tensor"),
            ("numpy", "ndarray"),
        } and kind is getattr(sys.modules.get(kind.__module__), kind.__name__, None):
            description += f"(shape={tuple(value.shape)})"
        variables.append(f"{name[:100]}={description}")
        if len(variables) == 8:
            break
    if variables:
        print(f"At {Path(filename).name}:{selected.tb_lineno}, " + ", ".join(variables), file=sys.stderr)


def _bootstrap(source, workspace, import_paths):
    # Do not call site.addsitedir: that would execute arbitrary .pth startup code.
    # -I -S excludes cwd, PYTHONPATH, user site, sitecustomize and venv .pth files.
    return "\n".join(
        [
            "import os, resource, sys, types",
            "from pathlib import Path",
            inspect.getsource(_show_operand_types),
            "resource.setrlimit(resource.RLIMIT_CORE, (0, 0))",
            "resource.setrlimit(resource.RLIMIT_NOFILE, (1024, 1024))",
            f"sys.path[:0] = {repr([str(workspace), *[str(p) for p in import_paths]])}",
            f"os.chdir({str(workspace)!r})",
            f"sys.argv = [{str(source)!r}]",
            f"_source = open({str(source)!r}, encoding='utf-8').read()",
            "_main = types.ModuleType('__main__')",
            f"_main.__file__ = {str(source)!r}",
            "sys.modules['__main__'] = _main",
            "if 'CASE_DIR' in os.environ: _main.CASE_DIR = Path(os.environ['CASE_DIR'])",
            "if 'WORKSPACE_DIR' in os.environ: _main.WORKSPACE_DIR = Path(os.environ['WORKSPACE_DIR'])",
            "if 'SCORES_DIR' in os.environ: _main.SCORES_DIR = Path(os.environ['SCORES_DIR'])",
            "try:",
            f"    exec(compile(_source, {str(source)!r}, 'exec'), _main.__dict__)",
            "except Exception as error:",
            "    try:",
            f"        _show_operand_types(error, Path({str(source)!r}), Path({str(workspace)!r}))",
            "    except Exception:",
            "        pass",
            "    raise",
            "",
        ]
    )


def _import_paths(workspace, readonly, packages):
    # A submitted strategy lives in a readonly snapshot during checking and reuse.
    # Only add ordinary directories. Never evaluate .pth files from the workspace.
    roots = [workspace, *[p for p in readonly if p.is_dir()]]
    vendors = []
    for root in roots:
        vendor = root / "vendor"
        if vendor.is_dir():
            vendors.extend([vendor, *sorted(p for p in vendor.glob("batch-*") if p.is_dir())])
    return [*packages, *roots[1:], *vendors]


def _kill(process):
    kill_process_group(process)


def execute(
    source,
    workspace,
    *,
    readonly,
    output,
    interpreter=".venv/bin/python",
    seconds=None,
    rss_limit_bytes=DEFAULT_RSS_LIMIT,
    control=None,
    case_directory=None,
    terminal=False,
    scores_directory=None,
):
    """Execute a complete Python cell or an offline foreground terminal pipeline; persistent files, fresh process/model state.

    ``readonly`` is trusted orchestration input, never copied from a model action.
    There is no default wall deadline or output quota. The default 8 GiB sampled
    RSS safeguard reserves half of the local 16 GiB machine for macOS/controller;
    it is not a claim that a larger process cannot run. External termination,
    memory limits and optional caller-requested deadlines are reported failures.
    ``control`` supplies host cancellation and an optional whole-session deadline.
    A consumed operation interrupt returns normally, allowing a revised command.
    An optional caller-supplied case_directory must be one of the readonly roots;
    it exposes CASE_DIR and WORKSPACE_DIR as Path constants and environment variables.

    CPU seconds cover this call's child processes, including its interpreter
    probe. Executions are serialized here so these counters do not overlap other
    calls to this executor. A caller must also avoid unrelated child processes
    during the call. Peak RSS is a sampled lower bound, not exact maximum usage.
    """
    if not isinstance(source, str):
        raise ValueError("Python source must be text")
    if seconds is not None and (
        type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0
    ):
        raise ValueError("Optional execution deadline must be positive and finite")
    if type(rss_limit_bytes) is not int or rss_limit_bytes <= 0:
        raise ValueError("RSS safeguard must be a positive integer byte count")
    if control is not None:
        control.outside(workspace)
    with _EXECUTION_LOCK:
        return _execute(
            source,
            workspace,
            readonly,
            output,
            interpreter,
            seconds,
            rss_limit_bytes,
            control,
            case_directory,
            terminal=terminal,
            scores_directory=scores_directory,
        )


def _execute(
    source,
    workspace,
    readonly,
    output,
    interpreter,
    seconds,
    rss_limit_bytes,
    control=None,
    case_directory=None,
    *,
    terminal=False,
    scores_directory=None,
):
    started = time.monotonic()
    cpu_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    workspace, readonly, output = _roots(workspace, readonly, output)
    if scores_directory is not None:
        scores_directory = Path(scores_directory).resolve()
        if scores_directory not in readonly or not scores_directory.is_dir():
            raise ValueError("Scores require a permitted read-only directory")
    if case_directory is not None:
        case_directory = Path(case_directory).resolve()
        if case_directory not in readonly or not case_directory.is_dir():
            raise ValueError("Case directory must be an explicitly permitted readonly directory")
    output.mkdir(parents=True, exist_ok=False)
    source_path, stdout_path, stderr_path = (
        output / name for name in ("source.py", "stdout.txt", "stderr.txt")
    )
    source_path.write_text(source, encoding="utf-8")
    result = {
        "status": "starting",
        "returncode": None,
        "workspace": str(workspace),
        "readonly": [str(p) for p in readonly],
        "source_sha256": digest(source_path),
        "seconds_limit": seconds,
        "rss_limit_bytes": rss_limit_bytes,
        "peak_rss_bytes_observed": 0,
        "network_allowed": False,
        "fork_allowed": False,
        "output_truncated": False,
        "feedback_format": "paged_stdout_v2",
    }
    if terminal:
        result["language"] = "terminal"
    if case_directory is not None:
        result["case_directory"] = str(case_directory)
    if control is not None:
        result["control"] = control.describe()
    processes, monitor, selector = [], None, None
    stopped = threading.Event()
    violations = []
    interrupted = None
    output_drained = False
    stdout_path.touch()
    stderr_path.touch()
    try:
        if control is not None:
            requested_stop = control.poll()
            if requested_stop is not None:
                raise ControlledInterrupt(requested_stop)
        sandbox = shutil.which("sandbox-exec")
        if platform.system() != "Darwin" or not sandbox:
            result.update(status="sandbox_unavailable", error="macOS sandbox-exec is required")
            return result
        programs, stages = {}, [None]
        if terminal:
            from . import workspace_terminal

            all_programs = workspace_terminal.executable_paths()
            try:
                stages = workspace_terminal.pipeline(source, all_programs)
            except ValueError as error:
                stderr_path.write_text(str(error) + "\n")
                result.update(status="execution_error", error=str(error), returncode=2)
                return result
            programs = {
                name: all_programs[name] for stage in stages if (name := stage["argv"][0]) in all_programs
            }
        executable, prefix, packages, libraries = (
            _runtime(interpreter, control=control) if control is not None else _runtime(interpreter)
        )
        resident = _memory_reader()
        for name in (".tmp", ".cache/torch", ".cache/huggingface", ".cache/matplotlib"):
            (workspace / name).mkdir(parents=True, exist_ok=True)
        environment = {
            "PATH": "/usr/bin:/bin",
            "LANG": "C.UTF-8",
            "TMPDIR": str(workspace / ".tmp"),
            "XDG_CACHE_HOME": str(workspace / ".cache"),
            "TORCH_HOME": str(workspace / ".cache/torch"),
            "HF_HOME": str(workspace / ".cache/huggingface"),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "MPLCONFIGDIR": str(workspace / ".cache/matplotlib"),
            "OMP_NUM_THREADS": "4",
            "OPENBLAS_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
            "VECLIB_MAXIMUM_THREADS": "4",
            "TOKENIZERS_PARALLELISM": "false",
            "JOBLIB_MULTIPROCESSING": "0",
        }
        # All entry points see the same validated paths, including imported helpers.
        if case_directory is not None:
            environment["CASE_DIR"] = str(case_directory)
        if terminal or case_directory is not None:
            environment["WORKSPACE_DIR"] = str(workspace)
        if scores_directory is not None:
            environment["SCORES_DIR"] = str(scores_directory)
        with tempfile.TemporaryDirectory(prefix="quiblet-research-bootstrap-") as temporary:
            bootstrap = Path(temporary).resolve() / "bootstrap.py"
            # The worker can inspect its own source path. Keep the host log
            # directory (which may name the case or scoring stage) out of it.
            worker_source = bootstrap.with_name("source.py")
            worker_source.write_bytes(source_path.read_bytes())
            paths = _import_paths(workspace, readonly, packages)
            if terminal:
                code = (
                    "import resource\nresource.setrlimit(resource.RLIMIT_CORE, (0, 0))\n"
                    "resource.setrlimit(resource.RLIMIT_NOFILE, (1024, 1024))\n"
                    + inspect.getsource(workspace_terminal.run_stage)
                    + f"\nrun_stage({stages!r}, {all_programs!r}, "
                    f"{[str(p) for p in [workspace, *paths]]!r})\n"
                )
            else:
                code = _bootstrap(worker_source, workspace, paths)
            bootstrap.write_text(code)
            (output / "bootstrap.py").write_bytes(bootstrap.read_bytes())
            result["bootstrap_sha256"] = digest(output / "bootstrap.py")
            profile = _profile(
                workspace,
                readonly,
                [prefix, *packages, *libraries],
                executable,
                bootstrap,
                worker_source,
                programs.values(),
            )
            (output / "sandbox.sb").write_text(profile)
            result["sandbox_profile_sha256"] = digest(output / "sandbox.sb")
            result["interpreter"] = str(executable)
            result["package_roots"] = [str(p) for p in packages]
            result["runtime_library_files"] = [str(p) for p in libraries]
            previous = None
            for index in range(len(stages)):
                # The runtime probe and setup can outlast the remaining session.
                if control is not None and (event := control.poll()) is not None:
                    raise ControlledInterrupt(event)
                args = [sandbox, "-p", profile, str(executable), "-u", "-I", "-S", "-B", str(bootstrap)]
                if terminal:
                    args.append(str(index))
                process = subprocess.Popen(
                    args,
                    stdin=previous or subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    cwd=workspace,
                    env=environment,
                    close_fds=True,
                    start_new_session=True,
                    bufsize=0,
                )
                processes.append(process)
                if previous is not None:
                    previous.close()
                previous = process.stdout

            result.update(status="running", pid=processes[0].pid, setup_seconds=time.monotonic() - started)
            if terminal:
                result["stage_pids"] = [p.pid for p in processes]
                result["programs"] = programs
            write_json(output / "execution.json", result)
            deadline = time.monotonic() + seconds if seconds is not None else None

            def watch():
                missing = {}
                while not stopped.wait(0.02):
                    live = [p for p in processes if p.poll() is None]
                    if not live:
                        return
                    try:
                        requested_stop = control.poll() if control is not None else None
                        if requested_stop is not None:
                            result["supervision"] = requested_stop
                            violations.append((requested_stop["reason"], requested_stop["message"]))
                        else:
                            total = 0
                            for child in live:
                                value = resident(child.pid)
                                missing[child.pid] = missing.get(child.pid, 0) + 1 if value is None else 0
                                if missing[child.pid] >= 2 and child.poll() is None:
                                    raise RuntimeError("Worker RSS could not be monitored")
                                total += value or 0
                            result["peak_rss_bytes_observed"] = max(result["peak_rss_bytes_observed"], total)
                            if total > rss_limit_bytes:
                                violations.append(
                                    ("memory_exceeded", "Worker exceeded declared RSS safeguard")
                                )
                            elif deadline is not None and time.monotonic() >= deadline:
                                violations.append(("timeout", "Caller-requested execution deadline exceeded"))
                    except Exception as error:
                        violations.append(("monitor_failed", type(error).__name__ + ": " + str(error)))
                    if violations:
                        for child in live:
                            _kill(child)
                        return

            monitor = threading.Thread(target=watch, daemon=True)
            monitor.start()
            selector = selectors.DefaultSelector()
            with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
                for stream, destination in [
                    (processes[-1].stdout, stdout),
                    *((p.stderr, stderr) for p in processes),
                ]:
                    os.set_blocking(stream.fileno(), False)
                    selector.register(stream, selectors.EVENT_READ, destination)
                while selector.get_map():
                    for key, _ in selector.select(0.1):
                        chunk = os.read(key.fd, 65536)
                        if chunk:
                            key.data.write(chunk)
                            key.data.flush()
                        else:
                            selector.unregister(key.fileobj)
                output_drained = True
                codes = [p.wait() for p in processes]
            # As with pipefail, surface upstream errors. A consumer like head can
            # legitimately close a pipe early, producing SIGPIPE upstream.
            returncode = next((code for code in reversed(codes[:-1]) if code not in (0, -signal.SIGPIPE)), 0)
            returncode = codes[-1] or returncode
            if terminal:
                result["stage_returncodes"] = codes
            result.update(status="ok" if returncode == 0 else "execution_error", returncode=returncode)
            if returncode:
                result["error"] = "Worker exited without success; complete traceback/output retained"
    except ControlledInterrupt as error:
        result.update(
            status=error.evidence["reason"], error=error.evidence["message"], supervision=error.evidence
        )
    except BaseException as error:
        result.update(
            status="interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "executor_error",
            error=type(error).__name__ + ": " + str(error),
        )
        interrupted = error if isinstance(error, (KeyboardInterrupt, SystemExit)) else None
    finally:
        stopped.set()
        if monitor is not None and monitor.ident is not None:
            monitor.join(timeout=1)
        for child in processes:
            if child.poll() is None:
                _kill(child)
        for child in processes:
            child.wait()
            for stream in (child.stdout, child.stderr):
                stream.close()
        if processes and result.get("returncode") is None:
            result["returncode"] = processes[-1].returncode
        if selector is not None:
            selector.close()
        if violations:
            result["status"], result["error"] = violations[0]
        cpu_after = resource.getrusage(resource.RUSAGE_CHILDREN)
        result.update(
            wall_seconds=time.monotonic() - started,
            cpu_user_seconds=cpu_after.ru_utime - cpu_before.ru_utime,
            cpu_system_seconds=cpu_after.ru_stime - cpu_before.ru_stime,
            cpu_accounting="Child CPU includes interpreter probe; no concurrent child work may be charged separately.",
            memory_accounting="20 ms process RSS samples are a lower bound on peak; threshold may overshoot between samples.",
        )
        result["output_complete"] = not processes or output_drained
        for name, path in (("stdout", stdout_path), ("stderr", stderr_path)):
            result[name] = {"path": str(path), "bytes": path.stat().st_size, "sha256": digest(path)}
        write_json(output / "execution.json", result)
    if interrupted is not None:
        raise interrupted
    return result
