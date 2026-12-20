"""Only synthetic files and a harmless submitted fixture are used in this suite."""

import platform
import shutil
from pathlib import Path

import pytest

from quiblet import (
    research_investigator as flow,
    research_workspace as worker,
    workspace_terminal as terminal,
)


def test_command_grammar_and_unknown_programs():
    commands = {"echo": "/bin/echo", "cat": "/bin/cat"}
    stages = terminal.pipeline("echo 'a | b' | cat >> 'my log'", commands)
    assert stages[0]["argv"] == ["echo", "'a | b'"]
    assert stages[1] == {"argv": ["cat"], "redirect": {">>": "'my log'"}}
    for invalid in (
        "echo one && echo two",
        "echo hi |",
        "sh -c payload",
        "cat >",
        "echo a\necho b",
        "cat > a >> b",
        "echo hi &",
        "cat << EOF",
        "cat 2> errors",
    ):
        with pytest.raises(ValueError):
            terminal.pipeline(invalid, commands)


@pytest.mark.parametrize(
    "command",
    [
        "cd $CASE_DIR",
        'cd $CASE_DIR && python -c "print(1)"',
        "ls $CASE_DIR && cat foo",
        "ls || echo error",
        "ls | head -50; ls -la",
    ],
)
def test_shell_chains_explain_working_alternatives(command):
    with pytest.raises(ValueError) as error:
        terminal.pipeline(command, {"ls": "/bin/ls", "cat": "/bin/cat", "head": "/usr/bin/head"})
    assert 'ls "$CASE_DIR"' in str(error.value)
    assert 'python(code="print(CASE_DIR)")' in str(error.value)


requires_seatbelt = pytest.mark.skipif(
    platform.system() != "Darwin" or not shutil.which("sandbox-exec"), reason="macOS Seatbelt required"
)


@requires_seatbelt
def test_offline_foreground_pipeline_and_workspace_packages(tmp_path):
    bundle = tmp_path / "public"
    bundle.mkdir()
    (bundle / "fixture.txt").write_text("first\nsecond\n")
    workspace = tmp_path / "workspace"
    package = workspace / "vendor/batch-1/example_module"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("lines = 2\n")

    def run(command, name, **options):
        return worker.execute(
            command,
            workspace,
            readonly=[bundle],
            output=tmp_path / name,
            case_directory=bundle,
            terminal=True,
            **options,
        )

    result = run('cat "$CASE_DIR/fixture.txt" | head -n 1 | tr a-z A-Z > "my result"', "first")
    assert result["status"] == "ok", Path(result["stderr"]["path"]).read_text()
    assert result["network_allowed"] is False and result["fork_allowed"] is False
    assert result["stage_returncodes"] == [0, 0, 0]
    assert (workspace / "my result").read_text() == "FIRST\n"
    assert (bundle / "fixture.txt").read_text() == "first\nsecond\n"
    (workspace / "probe.py").write_text(
        "import example_module,sys\nprint(example_module.lines,sys.stdin.read().strip())\n"
    )
    command = 'python probe.py < "my result"'
    result = run(command, "second")
    assert result["status"] == "ok", Path(result["stderr"]["path"]).read_text()
    assert Path(result["stdout"]["path"]).read_text() == "2 FIRST\n"
    assert (tmp_path / "second/source.py").read_text() == command
    helper = worker.execute(
        "import example_module;print(example_module.lines)",
        workspace,
        readonly=[bundle],
        output=tmp_path / "python-helper",
        case_directory=bundle,
    )
    assert helper["status"] == "ok" and Path(helper["stdout"]["path"]).read_text() == "2\n"
    tools = terminal.executable_paths()
    if "rg" in tools:
        search = run("rg -n 'example_module' probe.py", "rg")
        assert search["status"] == "ok", Path(search["stderr"]["path"]).read_text()
    if "jq" in tools:
        filtered = run("""printf '%s' '{"value":3}' | jq .value""", "jq")
        assert filtered["status"] == "ok" and Path(filtered["stdout"]["path"]).read_text().strip() == "3"
    result = run("cat missing-file | wc -l", "upstream-failure")
    assert result["status"] == "execution_error" and result["stage_returncodes"][0] != 0
    assert "missing-file" in Path(result["stderr"]["path"]).read_text()
    # Shell expansion and input/output open inside the sandbox, never as the host.
    hidden = tmp_path / "secret.txt"
    hidden.write_text("PRIVATE-FIXTURE")
    result = run(f'cat < "{hidden}"', "private-read")
    assert result["status"] == "execution_error"
    assert "PRIVATE-FIXTURE" not in Path(result["stdout"]["path"]).read_text()
    assert run('echo mutation > "$CASE_DIR/fixture.txt"', "public-write")["status"] == "execution_error"
    assert (bundle / "fixture.txt").read_text() == "first\nsecond\n"
    assert run("python -c 'import os; os.fork()'", "blocked-fork")["status"] == "execution_error"
    result = run(
        """python -c 'import socket; socket.create_connection(("127.0.0.1",9))'""", "blocked-network"
    )
    assert (
        result["status"] == "execution_error"
        and "Operation not permitted" in Path(result["stderr"]["path"]).read_text()
    )
    result = run("python -c 'import time;time.sleep(6)' | cat", "timeout", seconds=0.2)
    assert result["status"] == "timeout"


@requires_seatbelt
def test_snapshot_strategy_imports_vendored_code_offline(tmp_path):
    workspace, bundle = tmp_path / "workspace", tmp_path / "bundle"
    bundle.mkdir()
    site = workspace / "vendor/batch-abc"
    site.mkdir(parents=True)
    (site / "test_vendor.py").write_text('VALUE = b"offline dependency"')
    (site / "fixture.pth").write_text("import sys; sys.exit(83)\n")
    (workspace / "strategy.py").write_text("""
def investigate(case_dir, output_dir):
    import os
    from pathlib import Path
    from test_vendor import VALUE
    assert os.environ["CASE_DIR"] == case_dir
    assert os.environ["WORKSPACE_DIR"] == output_dir
    (Path(output_dir)/'file').write_bytes(VALUE)
    return 'file'
""")
    snapshot = tmp_path / "frozen"
    flow.snapshot(workspace, snapshot)
    result = flow.run_strategy(snapshot, "strategy.py", bundle, tmp_path / "replay")
    assert result["execution"]["status"] == "ok", Path(result["execution"]["stderr"]["path"]).read_text()
    assert Path(result["patch"]).read_bytes() == b"offline dependency"
