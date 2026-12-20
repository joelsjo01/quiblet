"""Exact-prefix correctness without importing MLX or executing a target model."""

import json
from pathlib import Path

import pytest

from quiblet import prefix_cache as disk


class ArraysCache:
    def __init__(self):
        self.state = [0, None, None]


class KVCache:
    def __init__(self):
        self.state = [0]

    def size(self):
        return self.state[0]


def factory():
    return [ArraysCache(), KVCache()]


def consume(cache, tokens):
    for token in tokens:
        cache[0].state[0] = (cache[0].state[0] * 3 + int(token)) % 101
        cache[1].state[0] += 1


def save(path, cache, metadata):
    Path(path).write_text(json.dumps({"states": [c.state for c in cache], "metadata": metadata}))


def load(path, return_metadata):
    row = json.loads(Path(path).read_text())
    cache = factory()
    for c, state in zip(cache, row["states"], strict=True):
        c.state = state
    return cache, row["metadata"]


def checkpoint(directory, tokens, expected=None, identity=None, step=3, **kwargs):
    return disk.PrefixCheckpoint(
        directory,
        identity or {"model": "pinned", "source": "pinned"},
        tokens,
        expected_receipt_sha256=expected,
        factory=factory,
        load=load,
        save=save,
        prefill_step_size=step,
        **kwargs,
    )


def prepare_saved(directory, tokens=(1, 2, 3, 4)):
    c = checkpoint(directory, list(tokens))
    consume(c.cache, tokens[: c.target])
    c.progress(c.target, len(tokens))
    assert c.stats["save_status"] == "saved"
    return c


def test_exact_roundtrip_preserves_recurrent_and_attention_state_before_generation(tmp_path):
    first = prepare_saved(tmp_path / "cache")
    saved = json.loads((tmp_path / "cache/cache.json").read_text())
    consume(first.cache, [4, 8, 9])  # Subsequent generation must not alter disk state.
    second = checkpoint(tmp_path / "cache", [1, 2, 3, 7, 9], first.stats["saved_receipt_sha256"])
    assert second.stats["status"] == "hit" and second.stats["cached_tokens"] == 3
    assert second.remaining_tokens == [7, 9]
    assert second.cache[1].size() == 3
    assert disk._layout(second.cache) == saved["layout"]
    assert second.cache[0].state != first.cache[0].state
    assert second.stats["read_bytes"] > 0 and first.stats["written_bytes"] > 0
    assert first.stats["bytes_after"] == disk.directory_bytes(tmp_path / "cache")


@pytest.mark.parametrize("problem", ["model", "token", "binary", "offset"])
def test_corrupt_mismatched_or_nonprefix_checkpoints_fall_back_cold(tmp_path, problem):
    first = prepare_saved(tmp_path / "cache")
    tokens, identity = [1, 2, 3, 8], {"model": "pinned", "source": "pinned"}
    expected = first.stats["saved_receipt_sha256"]
    if problem in ("model", "source"):
        identity[problem] = "changed"
    elif problem == "token":
        tokens = [1, 2, 9, 8]
    elif problem == "short_prompt":
        tokens = [1, 2]
    elif problem == "equal_prompt":
        tokens = [1, 2, 3]
    elif problem == "binary":
        (tmp_path / "cache/cache.safetensors").write_bytes(b"corrupt")
    elif problem == "receipt":
        (tmp_path / "cache/cache.json").write_text("{}")
    else:
        data = tmp_path / "cache/cache.safetensors"
        row = json.loads(data.read_text())
        receipt = tmp_path / "cache/cache.json"
        meta = json.loads(receipt.read_text())
        if problem == "offset":
            row["states"][1][0] = 999
        elif problem == "metadata":
            row["metadata"]["tokens_sha256"] = "changed"
        else:
            meta["layout"][0]["state"] = ["wrong"]
        data.write_text(json.dumps(row))
        meta.update(sha256=disk.sha(data), bytes=data.stat().st_size)
        receipt.write_text(json.dumps(meta))
        expected = disk.sha(receipt)
    second = checkpoint(tmp_path / "cache", tokens, expected, identity=identity)
    assert second.stats["status"] == "miss" and second.stats["cached_tokens"] == 0
    assert second.cache[1].size() == 0 and second.remaining_tokens == tokens
    assert second.stats["reason"]


def test_unproven_stale_cache_is_not_used(tmp_path):
    prepare_saved(tmp_path / "cache")
    second = checkpoint(tmp_path / "cache", [1, 2, 3, 4])
    assert second.stats["status"] == "miss" and second.stats["reason"] == "no_previous_checkpoint"


def test_cache_change_during_deserialization_is_rejected(tmp_path):
    first = prepare_saved(tmp_path / "cache")
    second = checkpoint(tmp_path / "other", [1, 2, 3, 4])
    second.directory = tmp_path / "cache"

    def racing_load(path, return_metadata):
        value = load(path, return_metadata)
        Path(path).write_bytes(b"replaced while loading")
        return value

    second.load = racing_load
    second._restore(first.stats["saved_receipt_sha256"])
    assert second.stats["status"] == "miss" and second.cache[1].size() == 0
    assert "changed while loading" in second.stats["reason"]


def test_last_prefill_callback_never_overwrites_checkpoint_after_sampling(tmp_path):
    first = prepare_saved(tmp_path / "cache")
    sha = disk.sha(tmp_path / "cache/cache.safetensors")
    consume(first.cache, [4, 8])
    first.progress(4, 4)
    assert disk.sha(tmp_path / "cache/cache.safetensors") == sha


def test_initial_callback_retains_warm_one_token_suffix_without_sampling(tmp_path):
    first = prepare_saved(tmp_path / "cache")
    second = checkpoint(tmp_path / "cache", [1, 2, 3, 9], first.stats["saved_receipt_sha256"])
    assert second.remaining_tokens == [9]
    second.progress(0, 1)
    assert second.stats["save_status"] == "retained" and second.cache[1].size() == 3
    assert second.stats["written_bytes"] == 0
    assert second.stats["saved_receipt_sha256"] == first.stats["saved_receipt_sha256"]


def test_save_failure_is_accounted_and_does_not_corrupt_generation_state(tmp_path):
    first = checkpoint(tmp_path / "cache", [1, 2, 3, 4])
    consume(first.cache, [1, 2, 3])

    def fail(path, cache, metadata):
        Path(path).write_bytes(b"partial")
        raise OSError("disk full")

    first.save = fail
    first.progress(3, 4)
    assert first.stats["save_status"] == "error" and "disk full" in first.stats["save_error"]
    assert first.stats["save_seconds"] >= 0 and first.stats["bytes_after"] == len(b"partial")
    assert first.cache[1].size() == 3


def test_interruption_between_atomic_replacements_is_a_cold_miss(tmp_path, monkeypatch):
    first = prepare_saved(tmp_path / "cache")
    second = checkpoint(tmp_path / "cache", [1, 2, 3, 4, 5, 6, 7], first.stats["saved_receipt_sha256"])
    consume(second.cache, [4, 5, 6])
    replace = disk.os.replace

    def interrupt(source, destination):
        if Path(destination).name == "cache.json":
            raise OSError("interrupted manifest commit")
        return replace(source, destination)

    monkeypatch.setattr(disk.os, "replace", interrupt)
    second.progress(3, 4)
    third = checkpoint(tmp_path / "cache", [1, 2, 3, 4, 5, 6, 7], first.stats["saved_receipt_sha256"])
    assert third.stats["status"] == "miss" and "tensor file changed" in third.stats["reason"]


def prefill(cp):
    """Compare against processing the full sequence, including the unmatched tail."""
    suffix = cp.remaining_tokens
    cp.progress(0, len(suffix))
    for pos in range(0, len(suffix), cp.step):
        chunk = suffix[pos : pos + cp.step]
        consume(cp.cache, chunk)
        cp.progress(pos + len(chunk), len(suffix))
    direct = factory()
    consume(direct, cp.tokens)
    assert [c.state for c in cp.cache] == [c.state for c in direct]


def test_exact_opening_and_latest_reuse_across_appends_and_changed_briefing(tmp_path):
    folder = tmp_path / "cache"
    first = checkpoint(folder, [1, 2, 3, 4, 5, 6, 7], None, opening_tokens=3)
    prefill(first)
    opening = first.stats["opening_receipt_sha256"]
    assert opening == disk.sha(folder / "opening.json")
    assert first.stats["written_bytes"] == sum(f.stat().st_size for f in folder.glob("*.safetensors"))
    assert first.stats["peak_directory_bytes_observed"] >= first.stats["bytes_after"]

    append = checkpoint(
        folder,
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        first.stats["saved_receipt_sha256"],
        opening_tokens=3,
        expected_opening_receipt_sha256=opening,
    )
    assert append.stats["loaded_slot"] == "latest" and len(append.remaining_tokens) == 4
    prefill(append)
    changed = checkpoint(
        folder,
        [1, 2, 3, 82, 99, 101, 22],
        append.stats["saved_receipt_sha256"],
        opening_tokens=3,
        expected_opening_receipt_sha256=opening,
    )
    assert changed.stats["loaded_slot"] == "opening" and changed.stats["cached_tokens"] == 3
    prefill(changed)
    assert changed.stats["opening_receipt_sha256"] == opening == disk.sha(folder / "opening.json")
    assert changed.stats["written_bytes"] == (folder / "cache.safetensors").stat().st_size


@pytest.mark.parametrize(
    "fault", ["stale_receipt", "different_tokens", "different_identity", "corrupt_state"]
)
def test_opening_requires_an_exact_pinned_state_and_rebuilds_after_miss(tmp_path, fault):
    folder = tmp_path / "cache"
    first = checkpoint(folder, [1, 2, 3, 4], None, opening_tokens=3)
    prefill(first)
    assert first.stats["save_status"] == "opening_only" and not (folder / "cache.safetensors").exists()
    opening = first.stats["opening_receipt_sha256"]
    tokens, identity = [1, 2, 3, 5, 6, 7, 8], None
    if fault == "different_tokens":
        tokens[1] = 42
    elif fault == "different_identity":
        identity = {"model": "different"}
    elif fault == "stale_receipt":
        opening = "0" * 64
    else:
        (folder / "opening.safetensors").write_bytes(b"corrupt")
    second = checkpoint(
        folder, tokens, None, identity=identity, opening_tokens=3, expected_opening_receipt_sha256=opening
    )
    assert second.stats["status"] == "miss" and second.stats["cached_tokens"] == 0
    prefill(second)
    assert second.stats["opening_receipt_sha256"] == disk.sha(folder / "opening.json")
    assert second.stats["opening_save_status"] == "saved"


def test_broken_latest_falls_back_to_opening(tmp_path):
    folder = tmp_path / "cache"
    first = checkpoint(folder, [1, 2, 3, 4, 5, 6, 7], None, opening_tokens=3)
    prefill(first)
    (folder / "cache.safetensors").write_bytes(b"bad")
    second = checkpoint(
        folder,
        first.tokens + [8],
        first.stats["saved_receipt_sha256"],
        opening_tokens=3,
        expected_opening_receipt_sha256=first.stats["opening_receipt_sha256"],
    )
    assert second.stats["loaded_slot"] == "opening"
    prefill(second)


def test_opening_length_uses_the_rendered_token_boundary_before_sampling():
    assert disk.opening_length([1, 2, 3, 4, 11, 12], [1, 2, 3, 4, 0, 12, 13], 3) == 3
    assert disk.opening_length([1, 2, 3], [1, 2, 3], 3) == 0
    assert disk.opening_length([4, 5, 6], [1, 2, 3, 4], 3) == 0
