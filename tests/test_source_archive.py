"""Historical evidence, current execution code and live collection have distinct identities."""

import pytest

from quiblet.cases import digest, write_json
from quiblet.supervision import fingerprint
from tools import collect_diverse, collection_history
from tools.paired_sft import pilot, prepare


@pytest.fixture
def archive(tmp_path, monkeypatch):
    prior = tmp_path / "prior"
    monkeypatch.setattr(collect_diverse, "PRIOR", prior)
    write_json(prior / "registry.json", {"version": 1})
    root = tmp_path / "collection"
    for name in ("history", "discovery"):
        write_json(root / (name + ".json"), {})
    snapshot = tmp_path / "snapshot"
    source = snapshot / "tools/paired_sft/prepare.py"
    source.parent.mkdir(parents=True)
    source.write_text("raise AssertionError('must never be imported')\n")
    dependency = snapshot / "dependency.py"
    dependency.write_text("not valid Python\n")
    record = dict(
        base={"version": 1},
        sources={dependency.name: digest(dependency)},
        history_sha256=digest(root / "history.json"),
        discovery_sha256=digest(root / "discovery.json"),
    )
    write_json(root / "collection.json", record)
    manifest = dict(
        collection=digest(root / "collection.json"),
        prepared_by=digest(source),
        selection="selection",
        arms={"clean": {"job_sha256": "reviewed"}},
    )
    return root, snapshot, manifest


def test_read_only_archive_does_not_authorize_new_collection(archive, monkeypatch):
    root, snapshot, manifest = archive
    monkeypatch.setattr(collect_diverse, "sources", lambda: {"dependency.py": "new-version"})
    pin = manifest["collection"]
    assert collect_diverse.verify_archive(root, pin, snapshot)["base"] == {"version": 1}
    with pytest.raises(ValueError, match="dependencies"):
        collect_diverse._verify(root, pin)
    with pytest.raises(ValueError, match="collection plan"):
        collect_diverse.verify_archive(root, "bad-pin", snapshot)
    write_json(root / "history.json", {"changed": True})
    with pytest.raises(ValueError, match="dependencies"):
        collect_diverse.verify_archive(root, pin, snapshot)


@pytest.mark.parametrize("change", ["contents", "link", "parent", "relative", "absolute", "empty"])
def test_verify_sources_rejects_substitutions(archive, change):
    root, snapshot, _ = archive
    source = snapshot / "dependency.py"
    pins = {source.name: digest(source)}
    outside = root / "copy.py"
    outside.write_bytes(source.read_bytes())
    if change == "contents":
        source.write_text("changed")
    elif change == "link":
        source.unlink()
        source.symlink_to(outside)
    elif change == "parent":
        (snapshot / "linked").symlink_to(root, target_is_directory=True)
        pins = {"linked/copy.py": digest(outside)}
    elif change == "relative":
        pins = {"../collection/copy.py": digest(outside)}
    elif change == "absolute":
        pins = {str(outside): digest(outside)}
    else:
        pins = {}
    with pytest.raises(ValueError):
        collection_history.verify_sources(snapshot, pins)


def test_reproduction_only_allows_the_current_preparer_identity_to_change(archive, monkeypatch):
    root, snapshot, manifest = archive
    rebuilt = dict(manifest, prepared_by=digest(prepare.__file__))
    monkeypatch.setattr(prepare, "_build", lambda *args: rebuilt)
    output = root.parent / "rebuilt"
    assert prepare.reproduce(root, output, manifest, snapshot) == rebuilt
    rebuilt["arms"] = {"clean": {"job_sha256": "different"}}
    with pytest.raises(ValueError, match="reproduce"):
        prepare.reproduce(root, output, manifest, snapshot)
    (snapshot / "tools/paired_sft/prepare.py").write_text("different")
    with pytest.raises(ValueError, match="archived dependency"):
        prepare.reproduce(root, output, manifest, snapshot)


@pytest.mark.parametrize("module", ["prepare.py", "evaluation.py", "pilot.py", "measure.py", "other.py"])
def test_pilot_rejects_code_drift_before_loading_inputs(tmp_path, monkeypatch, module):
    reviewed = dict(collection="original", paired={"prepare.py": "original"})
    release = tmp_path / "release.sha256"
    release.write_text(fingerprint(reviewed) + "\n")
    monkeypatch.setattr(pilot, "RELEASE", release)
    reviewed["paired"][module] = "changed"
    monkeypatch.setattr(pilot, "_sources", lambda: reviewed)
    monkeypatch.setattr(pilot, "_runtime", lambda: pytest.fail("tried to start preflight"))
    with pytest.raises(ValueError, match="pilot release"):
        pilot.preflight()
