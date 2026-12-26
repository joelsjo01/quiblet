"""Disk reuse must preserve the evidence even when serialization orders differ."""

import hashlib

import pytest

from tools.teaching import storage as store


def test_untrusted_or_changed_patch_cannot_replace_another(tmp_path):
    a, b = tmp_path / "source", tmp_path / "destination"
    a.write_bytes(b"identical")
    b.write_bytes(b"changed")
    good = store.gen.sha(a)
    with pytest.raises(ValueError, match="Changed patch"):
        store._clone(a, b, good)
    assert b.read_bytes() == b"changed"
    b.write_bytes(a.read_bytes())
    a.write_bytes(b"different")
    with pytest.raises(ValueError, match="Changed source"):
        store._clone(a, b, good)
    assert b.read_bytes() == b"identical"
    c = tmp_path / "link"
    c.symlink_to(a)
    with pytest.raises(ValueError, match="regular patch"):
        store._clone(c, b, good)


def test_separate_replay_serializations_remain_independent(tmp_path, monkeypatch):
    monkeypatch.setattr(store.sys, "platform", "darwin")

    def put(name, content):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(content)
        return path

    payload, other = b"a" * 1024**2, b"b" * 1024**2
    sha = hashlib.sha256(payload).hexdigest()
    a = put("session/test-000/run/work/fix.safetensors", payload)
    b = put("grade/patch.safetensors", payload)
    c = put("grade/replay/work/fix.safetensors", other)
    store.gen.write(
        tmp_path / "session/session.json", dict(tests=[dict(valid=True, patch_sha256=sha), dict(valid=False)])
    )
    store.gen.write(tmp_path / "grade/replay.json", dict(patch_sha256=store.gen.sha(c)))
    seen = {}
    store.coalesce(tmp_path, dict(grade=dict(replayed=True, patch_sha256=sha)), seen)
    assert set(seen.values()) == {a, c}
    assert a.stat().st_ino != b.stat().st_ino
    assert b.read_bytes() == payload
    b.write_bytes(b"after")
    assert a.read_bytes() == payload and c.read_bytes() == other
