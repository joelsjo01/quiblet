import copy
import csv
import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch
from torchvision import transforms

from quiblet import shortcut_case as sc
from quiblet.cases import digest, read_json, write_json
from quiblet.targets import tensor_digest


def row(index, split=1):
    return {"id": f"waterbirds:{index}", "image": f"species/bird_{index}.jpg", "label": index % 2,
            "background": (index // 2) % 2, "category": 2 * (index % 2) + (index // 2) % 2,
            "official_split": split, "foreground_source": f"bird:{index}",
            "background_source": f"/places/image_{index}.jpg"}


def test_metadata_agreement_and_labels():
    original = [{"img_id": "1", "img_filename": "species/bird.jpg", "y": "1", "place": "0",
                 "split": "2", "place_filename": "/forest/background.jpg"}]
    published = [{"id": "1", "filename": "species/bird.jpg", "y": "1", "a": "0", "split": "2"}]
    rows = sc.metadata_rows(original, published)
    assert rows[0]["category"] == 2
    assert rows[0]["label"] == 1
    assert rows[0]["background_source"] == "/forest/background.jpg"
    assert rows[0]["official_split"] == 2
    bad = copy.deepcopy(published); bad[0]["y"] = "0"
    with pytest.raises(ValueError, match="disagree"):
        sc.metadata_rows(original, bad)
    with pytest.raises(ValueError, match="duplicate"):
        sc.metadata_rows(original * 2, published)


@pytest.mark.parametrize("value", ["../bad.jpg", "/absolute.jpg", "species/../../bad", "a\\b", "", ".", None])
def test_path_traversal_rejected(value):
    with pytest.raises(ValueError, match="relative"):
        sc.safe_relative(value)


def test_actual_assets_group_before_official_split_filtering():
    rows = [row(i, 0 if i == 0 else 1 if i < 30 else 2) for i in range(60)]
    rows[1]["background_source"] = rows[0]["background_source"]
    rows[2]["foreground_source"] = rows[1]["foreground_source"]
    rows[3]["background_source"] = rows[30]["background_source"]
    pixels = {r["image"]: f"pixels{i}" for i, r in enumerate(rows)}
    pixels[rows[5]["image"]] = pixels[rows[4]["image"]]
    partitions, audit = sc.grouped_partitions(rows, pixels, "fixed-seed")
    retained = {r["id"]: (part, r) for part, rs in partitions.items() for r in rs}
    assert not ({"waterbirds:0", "waterbirds:1", "waterbirds:2", "waterbirds:3", "waterbirds:30"} & retained.keys())
    assert retained["waterbirds:4"][0] == retained["waterbirds:5"][0]
    assert retained["waterbirds:4"][1]["group"] == retained["waterbirds:5"][1]["group"]
    # The four class/background categories are not four provenance groups.
    assert len({r["group"] for rs in partitions.values() for r in rs}) > 4
    assert audit["excluded"] == {"train_connected_development_rows": 2, "validation_test_connected_rows": 2}
    assert all(r["official_split"] == 2 for r in partitions["check"])
    assert all(r["official_split"] == 1 for p in ("fit", "verify") for r in partitions[p])
    assert sc.grouped_partitions(list(reversed(rows)), pixels, "fixed-seed")[0] == partitions
    groups = [{r["group"] for r in partitions[p]} for p in ("fit", "verify", "check")]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])


class TinyClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("counter", torch.tensor(0, dtype=torch.int64))
        self.fc = torch.nn.Linear(3, 2)

    def forward(self, images):
        return self.fc(images.mean(dim=(2, 3)))


def checkpoint_for(model):
    state = {}
    for key, value in model.state_dict().items():
        aliases = (("classifier." + key[3:], "network.1." + key[3:]) if key.startswith("fc.")
                   else ("featurizer.network." + key, "network.0.network." + key))
        state.update({name: value.clone() for name in aliases})
    return {"model_dict": state, "num_labels": 2, "model_input_shape": (3, 224, 224),
            "model_hparams": {"image_arch": "resnet_sup_in1k", "resnet18": False,
                              "nonlinear_classifier": False, "last_layer_dropout": 0.0}}


def test_checkpoint_mapping_requires_equal_aliases_and_complete_names():
    model = TinyClassifier()
    checkpoint = checkpoint_for(model)
    sc.load_published_state(model, checkpoint)
    changed = copy.deepcopy(checkpoint)
    changed["model_dict"]["network.1.weight"][0, 0] += 1
    with pytest.raises(ValueError, match="alias mismatch"):
        sc.load_published_state(model, changed)
    changed = copy.deepcopy(checkpoint)
    changed["model_dict"]["unknown"] = torch.zeros(1)
    with pytest.raises(ValueError, match="Unexpected published parameter"):
        sc.load_published_state(model, changed)
    changed = copy.deepcopy(checkpoint)
    del changed["model_dict"]["network.1.bias"]
    with pytest.raises(ValueError, match="Missing published parameter"):
        sc.load_published_state(model, changed)


def tiny_target(tmp_path):
    target = sc.ShortcutTarget.__new__(sc.ShortcutTarget)
    target.directory = tmp_path
    target.device = torch.device("cpu")
    target.model = TinyClassifier().eval()
    target.config = {"execution": {"batch_size": 2}}
    target.transform = transforms.ToTensor()
    target.forward_examples = target.forward_calls = 0
    target.forward_seconds = target.intervention_seconds = target.load_seconds = 0.0
    target.parameter_count = sum(p.numel() for p in target.model.parameters())
    paths = []
    for index in range(3):
        path = tmp_path / f"{index}.png"
        Image.fromarray(np.full((4, 7, 3), 20 + index * 40, dtype=np.uint8)).save(path)
        paths.append(path)
    return target, paths


def test_captured_features_match_ordinary_head_and_hooks_are_removed(tmp_path):
    target, paths = tiny_target(tmp_path)
    features, logits = target.extract_features(paths)
    expected = target.head()(torch.from_numpy(features)).detach().numpy()
    np.testing.assert_array_equal(logits, expected)
    assert features.shape == (3, 3)
    assert target.forward_examples == 3 and target.forward_calls == 2
    assert not target.head()._forward_pre_hooks


def test_hook_cleanup_and_attempted_forward_cost_on_model_error(tmp_path, monkeypatch):
    target, paths = tiny_target(tmp_path)
    def fail(_images):
        raise RuntimeError("fixture failure")
    monkeypatch.setattr(target.model, "forward", fail)
    with pytest.raises(RuntimeError, match="fixture failure"):
        target.extract_features(paths)
    assert not target.head()._forward_pre_hooks
    assert target.forward_calls == 1 and target.forward_examples == 2
    assert target.forward_seconds > 0


def test_actual_head_patch_exception_noop_rng_and_fresh_replay(tmp_path):
    target, paths = tiny_target(tmp_path)
    source = copy.deepcopy(target.model.state_dict())
    before = target.ordinary(paths)
    weight = target.head().weight.detach().numpy().copy()
    bias = target.head().bias.detach().numpy().copy() + np.array([0.2, -0.3], dtype=np.float32)
    rng = torch.get_rng_state().clone()
    with pytest.raises(RuntimeError, match="intentional"):
        with target.patch(weight, bias):
            changed = target.ordinary(paths)
            torch.rand(4)
            raise RuntimeError("intentional")
    assert torch.equal(rng, torch.get_rng_state())
    assert tensor_digest(source) == tensor_digest(target.model.state_dict())
    assert torch.equal(before, target.ordinary(paths))
    assert not torch.equal(before, changed)
    other = TinyClassifier().eval(); other.load_state_dict(source)
    target.model = other
    with target.patch(weight, bias):
        assert torch.equal(changed, target.ordinary(paths))
    result = target.verify_reset(paths)
    assert result["noop_exact"] and result["after_exception_exact"]


def test_patch_rejects_invalid_and_overflow_values_without_leaking(tmp_path):
    target, _ = tiny_target(tmp_path)
    before = tensor_digest(target.model.state_dict())
    for weight, bias in ((np.ones((3, 2)), np.zeros(2)),
                         (np.ones((2, 3)), np.array([float("nan"), 0.])),
                         (np.ones((2, 3)) * 1e100, np.zeros(2))):
        with pytest.raises(ValueError):
            with target.patch(weight, bias):
                pytest.fail("Invalid patch was entered")
        assert tensor_digest(target.model.state_dict()) == before


def make_source_archive(tmp_path):
    original, published, content = [], [], {}
    for i in range(41):
        name, split = f"species/bird_{i}.jpg", 0 if i == 0 else 1 if i < 21 else 2
        original.append({"img_id": str(i), "img_filename": name, "y": str(i % 2), "split": str(split),
                         "place": str((i // 2) % 2), "place_filename": f"/background/{i}.jpg"})
        published.append({"id": str(i), "filename": name, "y": str(i % 2), "split": str(split), "a": str((i // 2) % 2)})
        stream = io.BytesIO()
        Image.fromarray(np.full((2, 3, 3), i * 5, dtype=np.uint8)).save(stream, format="PNG")
        content[name] = stream.getvalue()
    def csv_bytes(rows):
        stream = io.StringIO(); writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
        return stream.getvalue().encode()
    content["metadata.csv"] = csv_bytes(original)
    archive_path = tmp_path / "source.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        for name, body in reversed(list(content.items())):
            item = tarfile.TarInfo("./" + name); item.size = len(body)
            archive.addfile(item, io.BytesIO(body))
    return archive_path.read_bytes(), csv_bytes(published)


def test_prepare_preserves_official_test_and_rejects_modified_extraction(tmp_path, monkeypatch):
    archive, metadata = make_source_archive(tmp_path)
    config = read_json(Path(__file__).resolve().parents[1] / "configs/waterbirds.json")
    config["model"].update(bytes=5, sha256=hashlib.sha256(b"model").hexdigest(), args_sha256=hashlib.sha256(b"{}").hexdigest())
    config["dataset"].update(bytes=len(archive), sha256=hashlib.sha256(archive).hexdigest(),
                             metadata_sha256=hashlib.sha256(metadata).hexdigest(),
                             published_counts={"train": 1, "validation": 20, "test": 20})
    config["sources"] = []
    config_path = tmp_path / "config.json"; write_json(config_path, config)
    def fake_download(url, path, expected):
        contents = (archive if url.endswith("waterbirds_v1.0.tar.gz") else metadata if url.endswith("metadata_waterbirds.csv")
                    else b"{}" if url.endswith("args.json") else b"model")
        assert hashlib.sha256(contents).hexdigest() == expected
        path.parent.mkdir(parents=True, exist_ok=True)
        cached = path.exists()
        if not cached:
            path.write_bytes(contents)
        assert digest(path) == expected
        return {"url": url, "file": str(path), "sha256": expected, "bytes": len(contents), "cached": cached, "seconds": 0.0}
    monkeypatch.setattr(sc, "download", fake_download)
    destination = tmp_path / "prepared"
    result = sc.prepare(config_path, destination)
    assert result["split_audit"]["partitions"]["check"]["rows"] == 20
    assert sum(result["split_audit"]["partitions"][p]["rows"] for p in ("fit", "verify")) == 20
    assert all(r["official_split"] == 2 for r in sc.load_rows(destination, "check"))
    original = digest(destination / "check.json")
    sc.prepare(config_path, destination)
    assert digest(destination / "check.json") == original
    (destination / "images/species/bird_1.jpg").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="extracted artifact changed"):
        sc.prepare(config_path, destination)


def test_relocated_receipts_are_resolved_against_current_directory(tmp_path):
    target = sc.ShortcutTarget.__new__(sc.ShortcutTarget)
    target.directory = tmp_path
    (tmp_path / "model").mkdir(); (tmp_path / "model/model.pkl").write_bytes(b"weights")
    (tmp_path / "images").mkdir(); (tmp_path / "images/image.jpg").write_bytes(b"image")
    write_json(tmp_path / "image-sha256.json", {"image.jpg": digest(tmp_path / "images/image.jpg")})
    for part in ("fit", "verify", "check"):
        write_json(tmp_path / (part + ".json"), [{"id": part, "image": "image.jpg", "label": 0, "group": part}])
    target.manifest = {"acquisition": [{"file": "/obsolete/path/model.pkl", "relative_path": "model/model.pkl",
                                        "sha256": digest(tmp_path / "model/model.pkl")}],
                       "derived_sha256": {"image-sha256.json": digest(tmp_path / "image-sha256.json")},
                       "partition_sha256": {p: digest(tmp_path / (p + ".json")) for p in ("fit", "verify", "check")}}
    write_json(tmp_path / "manifest.json", target.manifest)
    target._verify_artifacts()
    assert target.inputs([target.records["fit"]]) == [tmp_path / "images/image.jpg"]
    (tmp_path / "model/model.pkl").write_bytes(b"changed")
    with pytest.raises(ValueError, match="source artifact"):
        target._verify_artifacts()


def test_square_resize_is_explicit_and_not_aspect_preserving():
    config = read_json(Path(__file__).resolve().parents[1] / "configs/waterbirds.json")
    pixels = np.arange(100 * 200 * 3, dtype=np.uint8).reshape(100, 200, 3)
    image = Image.fromarray(pixels)
    square = transforms.Compose([transforms.Resize(tuple(config["preprocessing"]["resize"])), transforms.CenterCrop(224)])(image)
    expected = image.resize((256, 256), Image.Resampling.BILINEAR).crop((16, 16, 240, 240))
    np.testing.assert_array_equal(square, expected)
    other = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])(image)
    assert not np.array_equal(square, other)


def test_export_never_requests_check_and_records_original_weights(tmp_path, monkeypatch):
    target, paths = tiny_target(tmp_path)
    target.config.update(case_id="fixture", case_group="fixture-lineage")
    target.config["execution"]["logit_tolerance"] = {"atol": 1e-4, "rtol": 1e-5}
    target.initial_state_sha256 = tensor_digest(target.model.state_dict())
    target.inputs = lambda records: paths[:len(records)]
    requested = []
    def load_rows(_directory, part):
        assert part in {"fit", "verify"}
        requested.append(part)
        return [{**row(i, 1), "group": f"{part}:{i}"} for i in range(3 if part == "fit" else 2)]
    monkeypatch.setattr(sc, "ShortcutTarget", lambda *args, **kwargs: target)
    monkeypatch.setattr(sc, "load_rows", load_rows)
    write_json(tmp_path / "manifest.json", {})
    write_json(tmp_path / "acquisition-initial.json", {})
    output = tmp_path / "export"
    report = sc.export_features(tmp_path, output)
    assert requested == ["fit", "verify"]
    assert report["check_inference_performed"] is False
    assert report["original_state_sha256"] == tensor_digest(target.model.state_dict())
    assert report["total_costs"]["forward_examples"] == 5 + 4 * 3
    with np.load(output / "assets.npz", allow_pickle=False) as arrays:
        assert set(arrays.files) == {"fit_features", "fit_labels", "fit_updated", "verify_features", "verify_labels", "verify_updated", "weight", "bias"}
        np.testing.assert_array_equal(arrays["weight"], target.head().weight.detach().numpy())
    assert "verify_rows" in read_json(output / "data.json")
    assert report == read_json(output / "task.json")


def test_failed_export_retains_attempted_work(tmp_path, monkeypatch):
    target, _ = tiny_target(tmp_path)
    target.inputs = lambda records: ["fixture"]
    def fail(_inputs):
        target.forward_calls = 1; target.forward_examples = 1; target.forward_seconds = 0.25
        raise RuntimeError("attempted forward failed")
    target.extract_features = fail
    monkeypatch.setattr(sc, "ShortcutTarget", lambda *args, **kwargs: target)
    monkeypatch.setattr(sc, "load_rows", lambda *args: [row(0)])
    with pytest.raises(RuntimeError, match="attempted forward"):
        sc.export_features(tmp_path, tmp_path / "failed")
    report = read_json(tmp_path / "failed/failure.json")
    assert report["attempted_target_costs"]["forward_examples"] == 1
    assert report["attempted_target_costs"]["forward_seconds"] == 0.25
    assert report["check_inference_performed"] is False
