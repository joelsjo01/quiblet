"""Bonsai acquisition, turn boundaries and supervised generation."""

import hashlib
import json
import signal
from types import SimpleNamespace

import pytest

from quiblet import investigator as inv
from quiblet import research_investigator as flow


LOOP = {"min_copies": 8, "min_repeated_tokens": 256, "max_period_tokens": 512}


def detect(tokens, thresholds=LOOP):
    detector = inv.ExactRepetitionDetector(thresholds, started_unix_seconds=1000.)
    for index, token in enumerate(tokens):
        evidence = detector.append(token, index / 10)
        if evidence:
            return evidence
    return None


def test_exact_loop_reports_generated_suffix_pattern_count_offsets_and_times():
    prefix = list(range(1000, 1017))
    pattern = list(range(32))
    evidence = detect(prefix + pattern * 8)
    assert evidence["period_tokens"] == 32
    assert evidence["copies"] == 8
    assert evidence["repeated_tokens"] == 256
    assert evidence["start_token"] == 17
    assert evidence["end_token_exclusive"] == 273
    assert evidence["pattern_token_ids"] == pattern
    assert evidence["start_seconds"] == 1.7
    assert evidence["detected_seconds"] == 27.2
    assert evidence["start_unix_seconds"] == 1001.7
    assert evidence["detected_unix_seconds"] == 1027.2
    assert evidence["thresholds"] == LOOP
    assert detect([1] * 255) is None
    assert detect([1] * 256)["copies"] == 256


def test_long_nonrepeating_and_near_repeating_outputs_are_not_quota_terminated():
    assert detect(list(range(4096))) is None
    assert detect(list(range(32)) * 7 + list(range(31)) + [999]) is None
    assert detect(list(range(33)) * 12,
                  {"min_copies": 8, "min_repeated_tokens": 256, "max_period_tokens": 32}) is None
    # Repeating prose-like structure with a different counter each iteration is
    # not an exact loop. This detector makes no semantic repetition claim.
    varied = [token for iteration in range(64) for token in [1, 2, 3, 100 + iteration]]
    assert detect(varied) is None


def test_native_turn_keeps_reasoning_out_of_python():
    call = "<tool_call><function=python><parameter=code>print(42)</parameter></function></tool_call>"
    assert inv.extract_native_response("thinking" + call, "stop") == (call, "thinking")
    assert inv.extract_native_response("thinking</think>" + call, "stop") == (call, "thinking")
    with pytest.raises(ValueError):
        inv.extract_native_response("thinking</think>" + call, "length")
    config = {"generation_policy": "native_context", "device_context_tokens": 12000}
    assert inv.generation_allowance(config, {"max_position_embeddings": 65536}, 743) == (11257, 12000)


def test_pinned_download_reuses_only_verified_bytes(tmp_path, monkeypatch):
    import huggingface_hub

    files = {"config.json": b"model", "model.safetensors": b"weights"}
    monkeypatch.setattr(inv, "BONSAI_FILES", {k: hashlib.sha256(v).hexdigest() for k, v in files.items()})
    calls = []
    def acquire(repo, *, revision, allow_patterns, local_dir):
        assert (repo, revision) == (inv.BONSAI["repository"], inv.BONSAI["revision"])
        assert set(allow_patterns) == set(files)
        calls.append(repo)
        for name, content in files.items():
            (local_dir / name).write_bytes(content)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", acquire)
    assert inv.download_model(tmp_path) == inv.download_model(tmp_path)
    assert len(calls) == 1
    (tmp_path / "model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        inv.download_model(tmp_path)
    assert len(calls) == 1


def test_default_investigator_is_shared_across_runners():
    from quiblet import harness_plan, overnight

    assert harness_plan.MODEL == overnight.COLD_MODEL == inv.BONSAI_DIRECTORY
    for path in (harness_plan.CONFIG, overnight.COLD_CONFIG):
        config = inv.read(path)["models"]["qwen"]
        assert {k: config[k] for k in inv.BONSAI} == inv.BONSAI


def test_offline_install_cannot_relabel_wrong_weights(tmp_path, monkeypatch):
    weights = tmp_path / "model.safetensors"
    monkeypatch.setattr(inv, "BONSAI_FILES", {weights.name: hashlib.sha256(b"current").hexdigest()})
    (tmp_path / ".DS_Store").touch()
    weights.write_bytes(b"earlier")
    receipt = tmp_path / "quiblet-manifest.json"
    with pytest.raises(ValueError, match="artifact changed"):
        inv.download_model(tmp_path)
    assert not receipt.exists()
    weights.write_bytes(b"current")
    manifest = inv.download_model(tmp_path)
    assert inv.verify_model(tmp_path, inv.BONSAI) == manifest
    stale = {**inv.BONSAI, "revision": "stale"}
    with pytest.raises(ValueError, match="Expected"):
        inv.verify_model(tmp_path, stale)
    inv.write(receipt, {**manifest, **stale})
    with pytest.raises(ValueError, match="Expected"):
        inv.download_model(tmp_path)
    inv.write(receipt, {**manifest, "files": manifest["files"] * 2})
    with pytest.raises(ValueError, match="manifest"):
        inv.verify_model(tmp_path, inv.BONSAI)
    inv.write(receipt, manifest)
    (tmp_path / "added_tokens.json").write_text("{}")
    with pytest.raises(ValueError, match="Unexpected files"):
        inv.verify_model(tmp_path, inv.BONSAI)


def test_offline_and_downloaded_packs_get_same_identity(tmp_path, monkeypatch):
    import huggingface_hub

    contents = {"model.safetensors": b"model", "config.json": b"config"}
    monkeypatch.setattr(inv, "BONSAI_FILES", {k: hashlib.sha256(v).hexdigest() for k, v in contents.items()})

    def populate(local_dir, **kwargs):
        for name, data in contents.items():
            (local_dir / name).write_bytes(data)

    fetched, staged = tmp_path / "fetched", tmp_path / "staged"
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, **kw: populate(**kw))
    inv.download_model(fetched)
    staged.mkdir()
    populate(staged)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: pytest.fail("unnecessary download"))
    inv.download_model(staged)
    assert inv.sha(fetched / "quiblet-manifest.json") == inv.sha(staged / "quiblet-manifest.json")


def test_stale_worker_request_cannot_overwrite_archived_generation(tmp_path):
    archived = tmp_path / "generation.json"
    inv.write(archived, {"status": "generated"})
    path = tmp_path / "request.json"
    inv.write(path, {"kind": "qwen", "protocol": {"config": {"models": {"qwen": inv.BONSAI}}},
                     "model_manifest": {**inv.BONSAI, "revision": "stale"}})
    with pytest.raises(ValueError, match="Expected"):
        inv.worker(path)
    assert inv.read(archived) == {"status": "generated"}


@pytest.fixture
def generation(tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    manifest = {"repository": "fixture/model", "revision": "pinned", "files": []}
    inv.write(model / "quiblet-manifest.json", manifest)
    monkeypatch.setattr(inv, "verify_model", lambda directory, expected: manifest)
    config = tmp_path / "config.json"
    inv.write(config, {
        "seeds": [0], "models": {"qwen": manifest},
        "process_rss_limit_bytes": 4096, "seconds_per_generation": 30,
    })
    protocol = tmp_path / "protocol.json"
    inv.prepare_messages(config, [{"role": "user", "content": "Run an experiment"}], protocol, tools=flow.native_tools())
    output = tmp_path / "generation"
    base_python = tmp_path / "base-python"
    base_python.touch()
    venv_python = tmp_path / "venv" / "bin" / "python"
    venv_python.parent.mkdir(parents=True)
    venv_python.symlink_to(base_python)
    child = SimpleNamespace(pid=123456789, returncode=None, waits=0, kills=[], commands=[])

    def wait():
        child.waits += 1
        assert child.returncode is not None, "controller tried to reap a live child without killing it"
        return child.returncode

    def killpg(pid, sig):
        assert pid == child.pid
        child.kills.append(sig)
        child.returncode = -sig

    def popen(command, **kwargs):
        child.commands.append((command, kwargs))
        inv.write(output / "generation.json", {"status": "response_ready", "paid_usd": 0})
        return child

    child.poll = lambda: child.returncode
    child.wait = wait
    monkeypatch.setattr(inv.subprocess, "Popen", popen)
    monkeypatch.setattr(inv.os, "killpg", killpg)
    monkeypatch.setattr(inv.time, "sleep", lambda seconds: None)

    def run(**kwargs):
        return inv.generate(protocol, model, "qwen", 0, output, venv_python, **kwargs)

    return SimpleNamespace(run=run, output=output, protocol=protocol, model=model,
                           child=child, interpreter=venv_python, base_python=base_python)


def test_memory_failure_retains_partial_token_costs(generation, monkeypatch):
    def ps(*args, **kwargs):
        inv.write(generation.output / "prompt-tokens.json", [11, 12, 13, 14])
        records = [{"token": value, "generation_tokens": i, "seconds": i / 2}
                   for i, value in enumerate((21, 22, 23), 1)]
        text = "".join(json.dumps(row) + "\n" for row in records) + '{"token":'
        (generation.output / "tokens.jsonl").write_text(text)
        return SimpleNamespace(returncode=0, stdout="5")  # KiB, above the 4 KiB fixture cap.

    monkeypatch.setattr(inv.subprocess, "run", ps)
    result = generation.run()
    assert result["error"] == "process_memory_limit"
    assert result["generation_tokens"] == result["recorded_generation_tokens"] == 3
    assert result["prompt_tokens"] == 4
    assert result["peak_process_rss_bytes"] == 5120
    assert result["total_seconds"] >= 0
    assert "unrecorded" in result["token_accounting"]
    assert generation.child.kills == [signal.SIGKILL]
    assert generation.child.waits == 1
    assert (generation.output / "tokens.jsonl").read_text().endswith('{"token":')


def test_success_preserves_venv_interpreter_and_offline_environment(generation):
    generation.child.returncode = 0
    result = generation.run()
    command, options = generation.child.commands[0]
    assert command[0] == str(generation.interpreter.absolute())
    assert command[0] != str(generation.interpreter.resolve())
    assert command[1:4] == ["-m", "quiblet.investigator", "worker"]
    assert options["start_new_session"] is True
    assert options["env"]["HF_HUB_OFFLINE"] == "1"
    assert options["env"]["TRANSFORMERS_OFFLINE"] == "1"
    assert result["status"] == "response_ready"
    assert generation.child.waits == 1
    assert generation.child.kills == []


@pytest.mark.parametrize("previous_cache,expected", [
    ({"save_status": "saved", "saved_receipt_sha256": "rolling", "opening_receipt_sha256": "opening"},
     ("rolling", "opening")),
    ({"save_status": "opening_only", "opening_receipt_sha256": "opening"}, (None, "opening")),
    ({}, (None, "inherited-before-interruption")),
    ({"save_status": "error", "opening_receipt_sha256": None}, (None, None)),
])
def test_generation_pins_independent_opening_and_latest_receipts(generation, tmp_path, previous_cache, expected):
    cache = tmp_path / "cache"
    parent = tmp_path / "parent"
    parent.mkdir()
    inv.write(parent / "request.json", {"prefix_cache": {
        "directory": str(cache), "expected_opening_receipt_sha256": "inherited-before-interruption"}})
    inv.write(parent / "generation.json", {"request_sha256": inv.sha(parent / "request.json"),
                                           "prefix_cache": previous_cache})
    # The fixture's supervised child is a stub. Exercise the real host's request ancestry.
    protocol = inv.read(generation.protocol)
    protocol["config"].update(response_mode="workspace", action_protocol="qwen3_coder",
                              generation_policy="native_context", prefix_cache=True,
                              team={"rebuild_prompt_tokens": 13000})
    inv.write(generation.protocol, protocol)
    generation.child.returncode = 0
    generation.run(prefix_cache_directory=cache, prefix_cache_parent=parent / "generation.json")
    request = inv.read(generation.output / "request.json")["prefix_cache"]
    assert (request["expected_receipt_sha256"], request["expected_opening_receipt_sha256"]) == expected
    assert request["parent_generation"]["sha256"] == inv.sha(parent / "generation.json")
