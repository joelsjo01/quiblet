"""Boundaries between investigator output, public files and frozen submissions."""

from pathlib import Path

import pytest

from quiblet import investigator as gen, research_investigator as flow
from quiblet_fixtures.student import call


def test_native_multiline_code_is_preserved_and_calls_are_ordered():
    code = 'from pathlib import Path\n\nif True:\n    Path("method.py").write_text("new tool")\n'
    message, actions = flow.parse_native_calls(
        "I will run these experiments.\n"
        + call("python", code=code)
        + "\n"
        + call("read", path="method.py", offset=0, length=400),
        7,
    )
    assert actions == [
        {"action": "python", "code": code},
        {"action": "read", "path": "method.py", "offset": 0, "length": 400},
    ]
    assert [c["id"] for c in message["tool_calls"]] == ["turn-007-call-000", "turn-007-call-001"]
    assert message["tool_calls"][0]["function"]["arguments"]["code"] == code
    assert message["content"] == "I will run these experiments."


@pytest.mark.parametrize(
    "response",
    [
        call("python", code="print(1)") + "trailing draft",
        call("python", code="print(1)") + "<tool_call><function=python>",
        call("finish", test=0) + call("stop", reason="done"),
        call("finish", test="1.5"),
        call("finish", test="1.0000000000000000001"),
        call("finish", test="-1e-500"),
        call("finish", test="1e999999999"),
        call("inspect", command=0, stream="private", offset=0, length=10),
    ],
)
def test_no_part_of_a_malformed_turn_can_run(response):
    with pytest.raises(ValueError):
        flow.parse_native_calls(response)


def test_integral_tool_arguments_are_exact():
    _, actions = flow.parse_native_calls(call("read", path="a", offset=2**53 + 1, length="1.0"))
    assert actions == [dict(action="read", path="a", offset=2**53 + 1, length=1)]


def test_inspect_requires_one_log_source_and_notes_can_stand_alone():
    for kwargs in ({}, {"command": 0, "test": 0}):
        with pytest.raises(ValueError, match="exactly one"):
            flow.parse_native_calls(call("inspect", stream="stderr", **kwargs))
    _, actions = flow.parse_native_calls(call("remember", note="Next step"))
    assert actions == [{"action": "remember", "note": "Next step", "evidence": ""}]


def test_public_measurements_require_a_patch_but_reading_scores_does_not():
    def parse(response):
        return flow.parse_native_calls(response)[1]

    assert parse(call("scores")) == [{"action": "scores"}]
    for response in (
        call("benchmark", limit=16),
        call("benchmark", patch="fix.safetensors", ids='["one","one"]'),
        call("benchmark", patch="fix.safetensors", ids="one"),
        call("benchmark", patch="fix.safetensors") + call("finish", test=0, reason="ready"),
        call("scores", split="check"),
    ):
        with pytest.raises(ValueError):
            parse(response)
    assert parse(call("benchmark", patch="p.safetensors", ids='["second","first"]'))[0]["ids"] == [
        "second",
        "first",
    ]


def test_exact_edits_preserve_code_and_reject_ambiguous_replacements(tmp_path):
    action = {"action": "write", "path": "tools/helper.py", "content": "x = 1\r\ny = 1\r\n"}
    saved = flow.write_workspace_file(tmp_path, action)
    path = tmp_path / action["path"]
    assert path.read_bytes() == action["content"].encode()
    saved_again = flow.write_workspace_file(tmp_path, action)
    assert saved_again["before_sha256"] == saved["sha256"] == saved_again["sha256"]
    for old in ("1", "missing"):
        with pytest.raises(ValueError, match="exact match"):
            flow.write_workspace_file(tmp_path, dict(action="edit", path=action["path"], old=old, new="2"))
        assert gen.sha(path) == saved["sha256"]
    edited = flow.write_workspace_file(
        tmp_path, dict(action="edit", path=action["path"], old="x = 1", new="x = 2")
    )
    assert edited["before_sha256"] == saved["sha256"]
    assert path.read_bytes() == b"x = 2\r\ny = 1\r\n"
    flow.write_workspace_file(tmp_path, dict(action="edit", path=action["path"], old="y = 1\r\n", new=""))
    assert path.read_bytes() == b"x = 2\r\n"


@pytest.mark.parametrize("kind", ["write", "edit"])
def test_failed_atomic_commit_preserves_existing_bytes_and_cleans_temporary_file(tmp_path, monkeypatch, kind):
    path = tmp_path / "method.py"
    path.write_bytes(b"old = 1\r\n")
    before = path.read_bytes()

    def fail_replace(source, destination):
        assert Path(destination) == path
        assert Path(source).parent == path.parent
        assert Path(source).read_bytes() == b"new = 1\r\n"
        assert path.read_bytes() == before
        raise OSError("simulated failed atomic replacement")

    monkeypatch.setattr(flow.os, "replace", fail_replace)
    action = (
        {"action": "write", "path": path.name, "content": "new = 1\r\n"}
        if kind == "write"
        else {"action": "edit", "path": path.name, "old": "old", "new": "new"}
    )
    with pytest.raises(OSError, match="failed atomic replacement"):
        flow.write_workspace_file(tmp_path, action)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_file_tools_refuse_outside_paths_and_aliases(tmp_path):
    workspace = tmp_path / "work"
    workspace.mkdir()
    private = tmp_path / "private"
    private.write_text("hidden")
    (workspace / "link").symlink_to(private)
    (workspace / "hard").hardlink_to(private)
    (workspace / "parent").symlink_to(tmp_path, target_is_directory=True)
    for name in ("../private", str(private), "link", "hard", "parent/private", "."):
        for action in (
            dict(action="write", path=name, content="modified"),
            dict(action="edit", path=name, old="hidden", new="modified"),
        ):
            with pytest.raises(ValueError):
                flow.write_workspace_file(workspace, action)
    assert private.read_text() == "hidden"


def test_snapshot_identity_rejects_missing_or_aliased_inputs(tmp_path):
    root = tmp_path / "workspace"
    with pytest.raises(ValueError):
        flow.tree_identity(root)
    root.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(root, target_is_directory=True)
    with pytest.raises(ValueError):
        flow.tree_identity(alias)
    source = tmp_path / "original.py"
    source.touch()
    (root / "helper.py").hardlink_to(source)
    with pytest.raises(ValueError, match="hard link"):
        flow.tree_identity(root)


def test_finish_selects_exact_tested_code_and_patch(tmp_path):
    workspace = tmp_path / "snapshot"
    workspace.mkdir()
    (workspace / "strategy.py").write_text("original")
    patch = tmp_path / "patch.safetensors"
    patch.write_bytes(b"patch")
    row = dict(
        valid=True,
        strategy="strategy.py",
        snapshot=str(workspace),
        files=flow.tree_identity(workspace),
        patch=str(patch),
        patch_sha256=gen.sha(patch),
    )
    assert flow.select_test([row], 0)["patch_sha256"] == gen.sha(patch)
    (workspace / "strategy.py").write_text("changed after test")
    with pytest.raises(ValueError, match="changed"):
        flow.select_test([row], 0)
    with pytest.raises(ValueError):
        flow.select_test([dict(row, valid=False)], 0)


def test_snapshot_leaves_exploratory_answer_cache_in_workspace(tmp_path):
    workspace = tmp_path / "work"
    cache = workspace / ".quiblet-benchmark"
    cache.mkdir(parents=True)
    (cache / "answers.json").write_text("unverified workspace data")
    (workspace / "strategy.py").write_text("pass")
    output = tmp_path / "snapshot"
    files = flow.snapshot(workspace, output)
    assert set(files) == {"strategy.py"}
    assert flow.tree_identity(output) == files
    assert not (output / cache.name).exists()
    assert (cache / "answers.json").is_file()


def test_snapshot_is_independent_and_preserves_modes_for_large_files(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    large = workspace / "model file"
    large.write_bytes(b"s" * (1 << 20))
    large.chmod(0o600)
    output = tmp_path / "snapshot"
    files = flow.snapshot(workspace, output)
    preserved = output / large.name
    assert not large.samefile(preserved)
    assert preserved.stat().st_mode == large.stat().st_mode
    large.write_bytes(b"new")
    assert gen.sha(preserved) == files[large.name]
    preserved.write_bytes(b"old")
    assert large.read_bytes() == b"new"


@pytest.mark.parametrize("name", ["Method.py", ".quiblet-benchmark/method.py", "method.txt"])
def test_reject_unreplayable_strategy_names_before_starting_a_worker(tmp_path, name):
    workspace = tmp_path / "workspace"
    cache = workspace / ".quiblet-benchmark"
    cache.mkdir(parents=True)
    for path in (workspace / "method.py", workspace / "method.txt", cache / "method.py"):
        path.write_text("pass")
    output = tmp_path / "test-000"
    with pytest.raises(ValueError):
        flow.test_strategy(workspace, name, tmp_path / "bundle", tmp_path / "private", output)
    assert not output.exists()


def test_test_interruption_retains_durable_executor_costs(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "strategy.py").write_text("pass")

    def interrupt(snapshot, strategy, bundle, output, **kwargs):
        receipt = output / "execution"
        receipt.mkdir(parents=True)
        gen.write(
            receipt / "execution.json",
            {"status": "interrupted", "wall_seconds": 2.5, "cpu_user_seconds": 0.3},
        )
        raise KeyboardInterrupt("fixture stop")

    monkeypatch.setattr(flow, "run_strategy", interrupt)
    output = tmp_path / "test-000"
    with pytest.raises(KeyboardInterrupt):
        flow.test_strategy(workspace, "strategy.py", tmp_path / "bundle", tmp_path / "private", output)
    result = gen.read(output / "test.json")
    assert result["valid"] is False
    assert result["execution"]["status"] == "interrupted" and result["execution"]["wall_seconds"] == 2.5
    assert result["execution"]["receipt_sha256"]


def test_execution_feedback_preserves_both_ends_of_verbose_stdout_and_exact_retrieval(tmp_path):
    path = tmp_path / "stdout.txt"
    contents = "setup\n" + "padding Ω\n" * 2500 + "measurement 2.73\n"
    path.write_text(contents)
    receipt = {"status": "ok", "returncode": 0, "stdout": {"path": str(path)}}
    feedback = flow.execution_feedback(receipt, 1)
    head, tail = feedback["stdout"], feedback["stdout_tail"]
    assert head["text"] == contents[:2000] and tail["text"] == contents[-1500:]
    assert head["sha256"] == tail["sha256"] == gen.sha(path)
    pos, recovered = head["next_offset"], head["text"]
    while pos is not None:
        page = flow.read_page(path, pos, 20000)
        recovered += page["text"]
        pos = page["next_offset"]
    assert recovered == contents
