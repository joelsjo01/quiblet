"""Actual macOS isolation checks use fixture files, never target/CHECK artifacts."""

import hashlib
import json
import platform
import shutil
from pathlib import Path

import pytest

from quiblet import research_workspace as rw
from quiblet.cases import read_json

requires_seatbelt = pytest.mark.skipif(
    platform.system() != "Darwin" or not shutil.which("sandbox-exec"), reason="macOS Seatbelt integration"
)


def execute(tmp_path, source, *, name="run", readonly=(), **kwargs):
    return rw.execute(source, tmp_path / "workspace", readonly=readonly, output=tmp_path / name, **kwargs)


def output(result, stream="stdout"):
    return Path(result[stream]["path"]).read_text()


def test_symlink_hardlink_and_unsafe_root_inputs_are_rejected(tmp_path):
    source = tmp_path / "source"
    source.write_text("fixture")
    link = tmp_path / "link"
    link.symlink_to(source)
    with pytest.raises(ValueError, match="symlink"):
        execute(tmp_path, "pass", readonly=[link])
    link.unlink()
    link.hardlink_to(source)
    with pytest.raises(ValueError, match="hard links"):
        execute(tmp_path, "pass", readonly=[link])
    link.unlink()
    with pytest.raises(ValueError, match="isolated"):
        rw.execute("pass", tmp_path, readonly=[], output=tmp_path / "inside")
    with pytest.raises(ValueError, match="explicit"):
        execute(tmp_path, "pass", readonly=str(source))


def test_sandbox_unavailable_fails_closed_and_retains_receipts(tmp_path, monkeypatch):
    monkeypatch.setattr(rw.platform, "system", lambda: "OtherOS")
    result = execute(tmp_path, "raise AssertionError('must not execute')")
    assert result["status"] == "sandbox_unavailable"
    assert result["stdout"]["bytes"] == result["stderr"]["bytes"] == 0
    assert result == read_json(tmp_path / "run/execution.json")


@requires_seatbelt
@pytest.mark.parametrize("terminal", [False, True])
def test_worker_environment_matches_public_path_constants(tmp_path, monkeypatch, terminal):
    case = tmp_path / "public inputs"
    scores = tmp_path / "public scores"
    case.mkdir()
    scores.mkdir()
    for key in ("CASE_DIR", "WORKSPACE_DIR", "SCORES_DIR"):
        monkeypatch.setenv(key, "untrusted-host-value")
    (case / "fit.json").write_text("[]")
    source = """
import os
from pathlib import Path
assert Path(os.environ["CASE_DIR"]) == CASE_DIR
assert Path(os.environ["WORKSPACE_DIR"]) == WORKSPACE_DIR == Path.cwd()
assert Path(os.environ["SCORES_DIR"]) == SCORES_DIR
print((Path(os.environ["CASE_DIR"]) / "fit.json").read_text())
"""
    command = f"python -c '{source}'" if terminal else source
    result = execute(
        tmp_path,
        command,
        readonly=[case, scores],
        case_directory=case,
        scores_directory=scores,
        terminal=terminal,
    )
    assert result["status"] == "ok", output(result, "stderr")
    assert output(result).strip() == "[]"


@requires_seatbelt
def test_operand_shapes_and_counts_arrive_with_original_exception(tmp_path):
    result = execute(
        tmp_path,
        """
import torch
predictions = torch.zeros(20)
labels = [0] * 1027
hidden_value = 'SENSITIVE_CONTENT_MUST_NOT_BE_DUMPED'
equal = (predictions == torch.tensor(labels))
""",
    )
    stderr = output(result, "stderr")
    assert result["status"] == "execution_error" and "RuntimeError:" in stderr
    assert "predictions=Tensor(shape=(20,))" in stderr and "labels=list(len=1027)" in stderr
    assert "SENSITIVE_CONTENT_MUST_NOT_BE_DUMPED" not in stderr


@requires_seatbelt
def test_numerical_packages_cpu_torch_and_persistent_user_modules(tmp_path):
    kit = tmp_path / "kit"
    kit.mkdir()
    (kit / "fixture_kit.py").write_text("OFFSET=7\n")
    result = execute(
        tmp_path,
        """
import json
import numpy as np
import scipy.linalg
import sklearn.preprocessing
import torch
import transformers
import fixture_kit
import pickle
from pathlib import Path
class Example:
    value=17
assert pickle.loads(pickle.dumps(Example())).value==17
torch.set_num_threads(2)
x=np.arange(6,dtype=np.float32).reshape(2,3)
assert np.allclose(scipy.linalg.norm(x),np.linalg.norm(x))
assert torch.nn.functional.linear(torch.from_numpy(x),torch.ones(1,3)).tolist()==[[3.0],[12.0]]
assert sklearn.preprocessing.StandardScaler().fit_transform(x).shape==(2,3)
Path('my_helper.py').write_text('VALUE=23\\n')
np.save('cache.npy',x)
print(json.dumps({'offset':fixture_kit.OFFSET,'sum':float(x.sum()),'torch':torch.__version__}))
""",
        readonly=[kit],
    )
    assert result["status"] == "ok", output(result, "stderr")
    assert json.loads(output(result))["offset"] == 7
    assert result["seconds_limit"] is None
    assert result["cpu_user_seconds"] > 0 and result["wall_seconds"] > 0
    assert (
        result["bootstrap_sha256"] == hashlib.sha256((tmp_path / "run/bootstrap.py").read_bytes()).hexdigest()
    )
    second = execute(
        tmp_path,
        "import my_helper,numpy as np; print(my_helper.VALUE,int(np.load('cache.npy').sum()))",
        name="second",
    )
    assert second["status"] == "ok", output(second, "stderr")
    assert output(second).strip() == "23 15"
    assert result["pid"] != second["pid"]


@requires_seatbelt
def test_hidden_files_readonly_assets_network_forks_and_credentials_are_blocked(tmp_path, monkeypatch):
    hidden = tmp_path / "hidden-check.txt"
    hidden.write_text("reserved fixture")
    asset = tmp_path / "asset"
    asset.mkdir()
    weights = asset / "weights.bin"
    weights.write_bytes(b"immutable fixture")
    monkeypatch.setenv("QUIBLET_TEST_SECRET", "must-not-pass-to-worker")
    monkeypatch.setenv("CASE_DIR", str(hidden))
    monkeypatch.setenv("WORKSPACE_DIR", str(hidden))
    monkeypatch.setenv("SCORES_DIR", str(hidden))
    source = f"""
import errno,json,os,socket
from pathlib import Path
result={{}}
def attempt(name,fn):
    try:
        fn();result[name]='allowed'
    except OSError as e:
        result[name]=e.errno
assert Path({str(weights)!r}).read_bytes()==b'immutable fixture'
attempt('hidden_read',lambda:Path({str(hidden)!r}).read_text())
attempt('readonly_write',lambda:Path({str(weights)!r}).write_bytes(b'changed'))
def hardlink_modify():
    os.link({str(weights)!r},'alias.bin')
    Path('alias.bin').write_bytes(b'changed through alias')
attempt('hardlink_write',hardlink_modify)
def connect():
    with socket.socket() as s:
        s.connect(('127.0.0.1',9))
attempt('network',connect)
def fork():
    child=os.fork()
    if child==0:os._exit(0)
    os.waitpid(child,0)
attempt('fork',fork)
result['secret']=os.environ.get('QUIBLET_TEST_SECRET')
assert not set(('CASE_DIR','WORKSPACE_DIR','SCORES_DIR')).intersection(os.environ)
Path('permitted.txt').write_text('works')
print(json.dumps(result))
"""
    result = execute(tmp_path, source, readonly=[asset])
    assert result["status"] == "ok", output(result, "stderr")
    observed = json.loads(output(result))
    assert all(
        observed[name] in (1, 13)
        for name in ("hidden_read", "readonly_write", "hardlink_write", "network", "fork")
    ), observed
    assert observed["secret"] is None
    assert weights.read_bytes() == b"immutable fixture"
    assert hidden.read_text() == "reserved fixture"
    assert (tmp_path / "workspace/permitted.txt").read_text() == "works"


@requires_seatbelt
def test_output_is_complete_beyond_old_limits_and_tracebacks_preserved(tmp_path):
    result = execute(
        tmp_path,
        "import sys; sys.stdout.write('x'*(2**21)); sys.stderr.write('y'*(2**16)); raise ValueError('full traceback fixture')",
    )
    assert result["status"] == "execution_error"
    assert result["returncode"] != 0
    assert result["stdout"]["bytes"] == 2**21
    assert result["stdout"]["sha256"] == hashlib.sha256(b"x" * 2**21).hexdigest()
    assert output(result, "stderr").startswith("y" * 2**16)
    assert "Traceback" in output(result, "stderr") and "ValueError: full traceback fixture" in output(
        result, "stderr"
    )
    assert result["output_truncated"] is False
    assert result["output_complete"] is True


@requires_seatbelt
def test_memory_safeguard_is_explicit_failure(tmp_path):
    result = execute(tmp_path, "import time; time.sleep(3)", rss_limit_bytes=1)
    assert result["status"] == "memory_exceeded"
    assert result["peak_rss_bytes_observed"] > 1 and result["returncode"] != 0
    assert result["seconds_limit"] is None


def test_missing_rss_uses_previous_sample_only_for_kernel_confirmed_exit(monkeypatch):
    from types import SimpleNamespace

    pid = 1234
    samples = iter([("rss", 600), ("running", 0), ("exiting", 4), ("zombie", 0), ("unknown", 0)])
    mode, value = None, None

    def proc_pidinfo(requested_pid, flavor, arg, buffer, size):
        nonlocal mode, value
        assert requested_pid == pid
        if flavor == 4:
            mode, value = next(samples)
            if mode == "rss":
                buffer[1] = value
                return size
            return 0
        assert (flavor, arg, size) == (13, 1, 64)
        buffer[0], buffer[3], buffer[8] = pid, (5 if mode == "zombie" else 2), value
        return 0 if mode == "unknown" else size

    monkeypatch.setattr(rw.ctypes, "CDLL", lambda _: SimpleNamespace(proc_pidinfo=proc_pidinfo))
    read = rw._memory_reader()
    assert [read(pid) for _ in range(5)] == [600, None, 600, 600, None]


@requires_seatbelt
def test_worker_with_unreadable_live_rss_is_stopped(tmp_path, monkeypatch):
    monkeypatch.setattr(rw, "_memory_reader", lambda: lambda pid: None)
    result = execute(tmp_path, "import time; time.sleep(5)")
    assert result["status"] == "monitor_failed" and result["returncode"] != 0


@requires_seatbelt
def test_caller_requested_deadline_is_optional_and_reported(tmp_path):
    result = execute(tmp_path, "import time; time.sleep(3)", seconds=0.15)
    assert result["status"] == "timeout" and result["returncode"] != 0
    assert result["seconds_limit"] == 0.15
