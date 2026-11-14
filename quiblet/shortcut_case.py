"""Pinned Waterbirds acquisition and a single, resettable learned classifier.

The publisher's ImageNet-pretrained ResNet-50 is evaluated as released. Only its
existing affine ``fc`` parameters may be patched. No target training, reference
checkpoint, generated fault, or final-test observation is created here.
"""

import contextlib
import csv
import hashlib
import io
import time
import tarfile
from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image
import torch
import torchvision
from torchvision import transforms

from .cases import digest, download, read_json, write_json
from .targets import tensor_digest


def safe_relative(value):
    if not isinstance(value, str):
        raise ValueError("Invalid relative artifact/image path")
    path = PurePosixPath(value)
    if (not value or str(path) == "." or path.is_absolute()
            or ".." in path.parts or "\\" in value or "\x00" in value):
        raise ValueError("Invalid relative artifact/image path")
    return str(path)


def within(directory, relative):
    path = Path(directory) / safe_relative(relative)
    if not path.resolve().is_relative_to(Path(directory).resolve()):
        raise ValueError("Artifact path escapes data directory")
    return path


def metadata_rows(original, published):
    """Cross-check the original labels/splits against the checkpoint author's CSV."""
    if not original or not published:
        raise ValueError("Empty Waterbirds metadata")
    author = {safe_relative(row["filename"]): row for row in published}
    if len(author) != len(published):
        raise ValueError("Duplicate publisher image filename")
    rows, seen, ids = [], set(), set()
    for source in original:
        name = safe_relative(source["img_filename"])
        identifier = str(source["img_id"])
        label, background, split = (int(source[k]) for k in ("y", "place", "split"))
        if name in seen or identifier in ids or name not in author:
            raise ValueError("Missing or duplicate image identity")
        if label not in (0, 1) or background not in (0, 1) or split not in (0, 1, 2):
            raise ValueError("Invalid Waterbirds label/background/split")
        other = author[name]
        if (str(other["id"]), int(other["y"]), int(other["a"]), int(other["split"])) != (
                identifier, label, background, split):
            raise ValueError("Original and publisher metadata disagree")
        seen.add(name); ids.add(identifier)
        rows.append({"id": "waterbirds:" + identifier, "image": name,
                     "label": label, "background": background,
                     "category": 2 * label + background, "official_split": split,
                     "foreground_source": name,
                     "background_source": source.get("place_filename", "").strip()})
    if seen != set(author):
        raise ValueError("Original and publisher image populations disagree")
    return rows


def grouped_partitions(rows, pixel_hashes, seed):
    """Union actual shared source assets/pixels, never coarse label categories."""
    if len({r["id"] for r in rows}) != len(rows) or set(pixel_hashes) != {r["image"] for r in rows}:
        raise ValueError("Incomplete or duplicate provenance identities")
    parent = list(range(len(rows)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    assets, relations = {}, Counter()
    for index, row in enumerate(rows):
        for kind, value in (("foreground", row["foreground_source"]),
                            ("background", row["background_source"]),
                            ("rgb", pixel_hashes[row["image"]])):
            if not value:
                continue
            key = (kind, value)
            if key in assets:
                a, b = find(index), find(assets[key])
                parent[max(a, b)] = min(a, b)
                relations[kind] += 1
            else:
                assets[key] = index
    components = {}
    for index, row in enumerate(rows):
        components.setdefault(find(index), []).append(row)
    partitions = {"fit": [], "verify": [], "check": []}
    excluded = Counter()
    for members in components.values():
        splits = {r["official_split"] for r in members}
        development = [r for r in members if r["official_split"] != 0]
        if 0 in splits:
            excluded["train_connected_development_rows"] += len(development)
            continue
        if splits == {1, 2}:
            excluded["validation_test_connected_rows"] += len(development)
            continue
        group = "waterbirds-component:" + min(r["id"].split(":", 1)[1] for r in members)
        if splits == {2}:
            part = "check"
        elif splits == {1}:
            part = ("fit", "verify")[int(hashlib.sha256(f"{seed}:{group}".encode()).hexdigest(), 16) % 2]
        else:
            raise ValueError("Unknown official split")
        partitions[part].extend({**r, "group": group} for r in members)
    for records in partitions.values():
        records.sort(key=lambda r: hashlib.sha256(f"{seed}:{r['id']}".encode()).digest())
    if not all(partitions.values()):
        raise ValueError("No independent examples remain in one partition")
    audit = {"source_rows": len(rows), "official_split_counts": dict(Counter(str(r["official_split"]) for r in rows)),
             "shared_source_relations": dict(relations), "components": len(components),
             "missing_background_identifiers": sum(not r["background_source"] for r in rows),
             "excluded": dict(excluded),
             "partitions": {name: {"rows": len(records), "groups": len({r["group"] for r in records}),
                                   "categories": dict(Counter(str(r["category"]) for r in records))}
                            for name, records in partitions.items()},
             "limitations": "Only released source identities and exact RGB duplicates are grouped; unknown near-duplicates and pretraining overlap remain possible."}
    return partitions, audit


def _write_verified(path, contents):
    """Never bless changed derived files on a second preparation."""
    expected = hashlib.sha256(contents).hexdigest()
    if path.exists():
        if digest(path) != expected:
            raise ValueError("Existing extracted artifact changed: " + str(path))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".partial")
        temporary.write_bytes(contents)
        temporary.replace(path)
    return expected


def prepare(config_path, directory):
    """Acquire exact released files; partition only source provenance, not outcomes."""
    start = time.monotonic()
    config, directory = read_json(config_path), Path(directory)
    if config["version"] != 1 or config["backend"] != "waterbirds_resnet50":
        raise ValueError("Unsupported shortcut target configuration")
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "manifest.json").exists():
        previous = read_json(directory / "manifest.json")
        if previous["config_sha256"] != digest(config_path):
            raise ValueError("Previously frozen shortcut configuration changed")
        for relative, expected in previous["derived_sha256"].items():
            if digest(within(directory, relative)) != expected:
                raise ValueError("Previously frozen derived artifact changed")
        for part, expected in previous["partition_sha256"].items():
            if digest(directory / (part + ".json")) != expected:
                raise ValueError("Previously frozen partition changed")
    model, data = config["model"], config["dataset"]
    receipts = []

    def acquire(url, relative, sha, size=None):
        path = within(directory, relative)
        receipt = download(url, path, sha)
        if size is not None and receipt["bytes"] != size:
            raise ValueError("Pinned artifact size mismatch: " + relative)
        receipt["relative_path"] = relative
        receipts.append(receipt)
        return path

    base = f"https://huggingface.co/{model['repo']}/resolve/{model['revision']}/"
    acquire(base + model["file"], "model/model.pkl", model["sha256"], model["bytes"])
    acquire(base + model["args_file"], "model/args.json", model["args_sha256"])
    archive_path = acquire(f"https://huggingface.co/datasets/{data['repo']}/resolve/{data['revision']}/{data['file']}",
                           "waterbirds_v1.0.tar.gz", data["sha256"], data["bytes"])
    publisher = acquire(data["metadata_url"], "publisher-metadata.csv", data["metadata_sha256"])
    for source in config["sources"]:
        acquire(source["url"], "sources/" + safe_relative(source["file"]), source["sha256"])
    with publisher.open(newline="") as stream:
        published = list(csv.DictReader(stream))
    images, pixels = {}, {}
    with tarfile.open(archive_path, "r:gz") as archive:
        members = {}
        for item in archive.getmembers():
            if item.isdir():
                continue
            name = safe_relative(item.name)
            if not item.isfile() or name in members:
                raise ValueError("Unexpected archive link/type or duplicate name")
            members[name] = item
        if "metadata.csv" not in members or members["metadata.csv"].size > 5_000_000:
            raise ValueError("Missing or invalid official metadata")
        metadata = archive.extractfile(members["metadata.csv"]).read()
        metadata_sha = _write_verified(directory / "metadata.csv", metadata)
        rows = metadata_rows(list(csv.DictReader(io.StringIO(metadata.decode()))), published)
        counts = Counter(r["official_split"] for r in rows)
        expected = data["published_counts"]
        if dict(counts) != {0: expected["train"], 1: expected["validation"], 2: expected["test"]}:
            raise ValueError("Official source population changed")
        expected_images = {row["image"] for row in rows}
        if not expected_images <= set(members):
            raise ValueError("Missing official image")
    # Extract in archive order: random seeks through gzip would repeatedly
    # decompress the full archive when metadata and member orders differ.
    with tarfile.open(archive_path, "r|gz") as archive:
        for item in archive:
            if not item.isfile():
                continue
            name = safe_relative(item.name)
            if name not in expected_images:
                continue
            if not 0 < item.size <= 20_000_000:
                raise ValueError("Invalid official image size")
            contents = archive.extractfile(item).read()
            images[name] = _write_verified(within(directory / "images", name), contents)
            with Image.open(io.BytesIO(contents)) as image:
                rgb = image.convert("RGB")
                pixels[name] = hashlib.sha256(str(rgb.size).encode() + b":" + rgb.tobytes()).hexdigest()
    if set(images) != expected_images:
        raise ValueError("Incomplete official image extraction")
    partitions, split_audit = grouped_partitions(rows, pixels, data["split_seed"])
    for name, records in partitions.items():
        path = directory / (name + ".json")
        if path.exists() and read_json(path) != records:
            raise ValueError("Previously frozen partition changed")
        write_json(path, records)
    write_json(directory / "image-sha256.json", images)
    initial_path = directory / "acquisition-initial.json"
    if not initial_path.exists():
        write_json(initial_path, {"acquisition": receipts, "external_compute_usd": 0})
    result = {"version": 1, "config": config, "config_sha256": digest(config_path),
              "acquisition": receipts, "initial_acquisition_sha256": digest(initial_path),
              "partition_sha256": {p: digest(directory / (p + ".json")) for p in partitions},
              "derived_sha256": {"metadata.csv": metadata_sha, "image-sha256.json": digest(directory / "image-sha256.json")},
              "split_audit": split_audit, "preparation_seconds": time.monotonic() - start,
              "external_compute_usd": 0,
              "interpretation": "Published learned shortcut; no fabricated checkpoint pair. Official test has not been inferred. Local work is timed, not treated as free."}
    write_json(directory / "manifest.json", result)
    return result


def load_rows(directory, partition):
    if partition not in {"fit", "verify", "check"}:
        raise ValueError("Unknown shortcut partition")
    directory = Path(directory)
    manifest = read_json(directory / "manifest.json")
    path = directory / (partition + ".json")
    if digest(path) != manifest["partition_sha256"][partition]:
        raise ValueError("Frozen shortcut partition changed")
    return read_json(path)


def load_published_state(model, checkpoint):
    """Strictly map the author's two equal aliases to ordinary torchvision names."""
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model_dict"), dict):
        raise ValueError("Unexpected published checkpoint container")
    hparams = checkpoint.get("model_hparams", {})
    if (checkpoint.get("num_labels") != 2 or tuple(checkpoint.get("model_input_shape", ())) != (3, 224, 224)
            or hparams.get("image_arch") != "resnet_sup_in1k" or hparams.get("resnet18") is not False
            or hparams.get("nonlinear_classifier") is not False or hparams.get("last_layer_dropout") != 0):
        raise ValueError("Published architecture differs from declared ResNet-50")
    source, mapped, consumed = checkpoint["model_dict"], {}, set()
    for key, expected in model.state_dict().items():
        if key.startswith("fc."):
            suffix = key.removeprefix("fc.")
            aliases = ("classifier." + suffix, "network.1." + suffix)
        else:
            aliases = ("featurizer.network." + key, "network.0.network." + key)
        if not all(name in source for name in aliases):
            raise ValueError("Missing published parameter alias: " + key)
        a, b = (source[name] for name in aliases)
        if (not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor)
                or a.shape != expected.shape or a.dtype != expected.dtype or not torch.equal(a, b)
                or (a.is_floating_point() and not torch.isfinite(a).all())):
            raise ValueError("Published parameter shape/dtype/alias mismatch: " + key)
        mapped[key] = a
        consumed.update(aliases)
    if consumed != set(source):
        raise ValueError("Unexpected published parameter names")
    model.load_state_dict(mapped, strict=True)


class ShortcutTarget:
    """One actual target; fresh-process construction reloads its released weights."""

    head_module_name = "fc"

    def __init__(self, directory, *, device="cpu"):
        started = time.monotonic()
        self.directory = Path(directory)
        self.manifest = read_json(self.directory / "manifest.json")
        self.config = self.manifest["config"]
        self.device = torch.device(device)
        if self.device.type not in {"cpu", "mps"} or (self.device.type == "mps" and not torch.backends.mps.is_available()):
            raise ValueError("Unavailable local target device")
        self._verify_artifacts()
        torch.set_num_threads(self.config["execution"]["threads"])
        with torch.random.fork_rng(devices=[]):
            self.model = torchvision.models.resnet50(weights=None, num_classes=2)
        checkpoint = torch.load(self.directory / "model/model.pkl", map_location="cpu", weights_only=True)
        load_published_state(self.model, checkpoint)
        self.publisher_hparams = checkpoint["model_hparams"]
        del checkpoint
        self.model.eval().to(self.device)
        self.label_names = self.config["model"]["labels"]
        self.parameter_count = sum(p.numel() for p in self.model.parameters())
        self.initial_state_sha256 = tensor_digest(self.model.state_dict())
        p = self.config["preprocessing"]
        if (p["resize"] != [256, 256] or p["center_crop"] != 224 or p["interpolation"] != "bilinear"
                or p["mean"] != [0.485, 0.456, 0.406] or p["std"] != [0.229, 0.224, 0.225]):
            raise ValueError("Preprocessing differs from the published classifier")
        self.transform = transforms.Compose([
            transforms.Resize(tuple(p["resize"]), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(p["center_crop"]), transforms.ToTensor(), transforms.Normalize(p["mean"], p["std"])])
        self.forward_examples = self.forward_calls = 0
        self.forward_seconds = self.intervention_seconds = 0.0
        self.load_seconds = time.monotonic() - started

    def _verify_artifacts(self):
        for receipt in self.manifest["acquisition"]:
            if digest(within(self.directory, receipt["relative_path"])) != receipt["sha256"]:
                raise ValueError("Changed shortcut source artifact")
        for relative, expected in self.manifest["derived_sha256"].items():
            if digest(within(self.directory, relative)) != expected:
                raise ValueError("Changed shortcut derived artifact")
        self.image_hashes = read_json(self.directory / "image-sha256.json")
        for relative, expected in self.image_hashes.items():
            if digest(within(self.directory / "images", relative)) != expected:
                raise ValueError("Changed shortcut image: " + relative)
        self.records = {r["id"]: r for part in ("fit", "verify", "check") for r in load_rows(self.directory, part)}

    def head(self):
        return self.model.fc

    def inputs(self, records):
        inputs = []
        fingerprint = hashlib.sha256()
        for record in records:
            original = self.records.get(record["id"])
            if original is None or any(record.get(k) != original[k] for k in ("image", "label", "group")):
                raise ValueError("Image record differs from frozen shortcut data")
            inputs.append(within(self.directory / "images", original["image"]))
            fingerprint.update(original["id"].encode() + b":" + self.image_hashes[original["image"]].encode())
        if not inputs:
            raise ValueError("Empty shortcut input population")
        self.input_sha256 = fingerprint.hexdigest()
        return inputs

    def synchronize(self):
        if self.device.type == "mps":
            torch.mps.synchronize()

    def ordinary(self, inputs):
        started = time.monotonic()
        outputs = []
        try:
            with torch.inference_mode():
                batch_size = self.config["execution"]["batch_size"]
                for offset in range(0, len(inputs), batch_size):
                    batch = []
                    for path in inputs[offset:offset + batch_size]:
                        with Image.open(path) as image:
                            batch.append(self.transform(image.convert("RGB")))
                    values = torch.stack(batch).to(self.device)
                    self.forward_examples += len(batch)
                    self.forward_calls += 1
                    logits = self.model(values)
                    if logits.shape != (len(batch), 2) or not torch.isfinite(logits).all():
                        raise ValueError("Invalid shortcut model output")
                    outputs.append(logits.detach().cpu())
        finally:
            self.synchronize()
            self.forward_seconds += time.monotonic() - started
        return torch.cat(outputs)

    def extract_features(self, inputs):
        values = []
        if self.model.training:
            raise ValueError("Feature extraction requires evaluation mode")

        def capture(_module, args):
            if len(args) != 1 or args[0].ndim != 2 or args[0].shape[1] != self.head().in_features:
                raise ValueError("Unexpected final classifier input")
            values.append(args[0].detach().cpu().clone())

        handle = self.head().register_forward_pre_hook(capture)
        try:
            logits = self.ordinary(inputs).numpy()
        finally:
            handle.remove()
        features = torch.cat(values).numpy()
        if not np.isfinite(features).all():
            raise ValueError("Nonfinite shortcut features")
        return features, logits

    @contextlib.contextmanager
    def patch(self, weight, bias):
        head = self.head()
        weight, bias = np.asarray(weight), np.asarray(bias)
        if (weight.shape != tuple(head.weight.shape) or bias.shape != tuple(head.bias.shape)
                or weight.dtype.kind != "f" or bias.dtype.kind != "f"
                or not np.isfinite(weight).all() or not np.isfinite(bias).all()):
            raise ValueError("Invalid affine shortcut weight patch")
        previous = [p.detach().clone() for p in (head.weight, head.bias)]
        cpu_rng = torch.get_rng_state()
        mps_rng = torch.mps.get_rng_state() if self.device.type == "mps" else None
        training = self.model.training
        started = time.monotonic()
        try:
            try:
                with torch.no_grad():
                    head.weight.copy_(torch.as_tensor(weight, device=self.device, dtype=torch.float32))
                    head.bias.copy_(torch.as_tensor(bias, device=self.device, dtype=torch.float32))
                if not torch.isfinite(head.weight).all() or not torch.isfinite(head.bias).all():
                    raise ValueError("Patch overflows deployed float32")
                self.model.eval()
            finally:
                self.synchronize()
                self.intervention_seconds += time.monotonic() - started
            yield
        finally:
            started = time.monotonic()
            with torch.no_grad():
                head.weight.copy_(previous[0]); head.bias.copy_(previous[1])
            self.model.train(training)
            torch.set_rng_state(cpu_rng)
            if mps_rng is not None:
                torch.mps.set_rng_state(mps_rng)
            self.synchronize()
            self.intervention_seconds += time.monotonic() - started

    def verify_reset(self, inputs):
        before_state = tensor_digest(self.model.state_dict())
        before = self.ordinary(inputs).numpy()
        weight = self.head().weight.detach().cpu().numpy().copy()
        bias = self.head().bias.detach().cpu().numpy().copy()
        with self.patch(weight, bias):
            noop = self.ordinary(inputs).numpy()
        cpu_rng = torch.get_rng_state().clone()
        changed_bias = bias + np.array([0.125, -0.125], dtype=np.float32)
        try:
            with self.patch(weight, changed_bias):
                changed = self.ordinary(inputs).numpy()
                torch.rand(2)
                raise RuntimeError("intentional shortcut cleanup check")
        except RuntimeError as error:
            if str(error) != "intentional shortcut cleanup check":
                raise
        after = self.ordinary(inputs).numpy()
        if (before_state != tensor_digest(self.model.state_dict()) or not torch.equal(cpu_rng, torch.get_rng_state())
                or not np.array_equal(before, noop) or not np.array_equal(before, after)):
            raise AssertionError("Shortcut no-op or exception reset changed original state")
        if np.array_equal(before, changed):
            raise AssertionError("Controlled head intervention had no observed effect")
        return {"noop_exact": True, "after_exception_exact": True, "restored_state_sha256": before_state,
                "max_controlled_logit_change": float(np.max(np.abs(changed - before)))}

    def costs(self):
        return {"load_seconds": self.load_seconds, "forward_examples": self.forward_examples,
                "forward_calls": self.forward_calls, "forward_seconds": self.forward_seconds,
                "intervention_seconds": self.intervention_seconds, "parameter_count": self.parameter_count,
                "editable_parameters": self.head().weight.numel() + self.head().bias.numel()}


def export_features(directory, output, *, device="cpu"):
    """Only FIT/VERIFY inference. The caller opens CHECK separately after selection."""
    started = time.monotonic()
    directory, output = Path(directory), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    target = None
    try:
        target = ShortcutTarget(directory, device=device)
        return _export_features(target, directory, output, device, started)
    except Exception as error:
        write_json(output / "failure.json", {"phase": "failed", "error": type(error).__name__ + ": " + str(error),
                                             "wall_seconds": time.monotonic() - started,
                                             "attempted_target_costs": target.costs() if target is not None else None,
                                             "backend_source_sha256": digest(__file__), "check_inference_performed": False})
        raise


def _export_features(target, directory, output, device, started):
    arrays, rows, phase_costs = {}, {}, {}
    for part in ("fit", "verify"):
        rows[part] = load_rows(directory, part)
        inputs = target.inputs(rows[part])
        before = target.costs()
        features, logits = target.extract_features(inputs)
        phase_costs[part] = {k: target.costs()[k] - before[k]
                             for k in ("forward_examples", "forward_calls", "forward_seconds")}
        arrays[part + "_features"] = features
        arrays[part + "_labels"] = np.array([r["label"] for r in rows[part]], dtype=np.int64)
        arrays[part + "_updated"] = logits
    arrays["weight"] = target.head().weight.detach().cpu().numpy().copy()
    arrays["bias"] = target.head().bias.detach().cpu().numpy().copy()
    tolerance = target.config["execution"]["logit_tolerance"]
    cached_checks = {}
    for part in ("fit", "verify"):
        calculated = torch.nn.functional.linear(torch.from_numpy(arrays[part + "_features"]),
                                                torch.from_numpy(arrays["weight"]), torch.from_numpy(arrays["bias"])).numpy()
        expected = arrays[part + "_updated"]
        cached_checks[part] = {"max_abs_error": float(np.max(np.abs(calculated - expected))),
                              "prediction_changes": int((calculated.argmax(1) != expected.argmax(1)).sum())}
        if not np.allclose(calculated, expected, **tolerance) or cached_checks[part]["prediction_changes"]:
            raise AssertionError("Cached affine head differs from live target")
    before = target.costs()
    reset = target.verify_reset(target.inputs(rows["fit"][:min(16, len(rows["fit"]))]))
    phase_costs["reset"] = {k: target.costs()[k] - before[k]
                            for k in ("forward_examples", "forward_calls", "forward_seconds", "intervention_seconds")}
    np.savez(output / "assets.npz", **arrays)
    write_json(output / "data.json", {"fit_rows": rows["fit"], "verify_rows": rows["verify"],
                                      "verify_groups": [r["group"] for r in rows["verify"]]})
    result = {"version": 1, "case_id": target.config["case_id"], "case_group": target.config["case_group"],
              "objective": "original_error_repair", "head_module": "fc", "device": device,
              "data_directory": str(directory.resolve()), "manifest_sha256": digest(directory / "manifest.json"),
              "assets_sha256": digest(output / "assets.npz"), "data_sha256": digest(output / "data.json"),
              "backend_source_sha256": digest(__file__), "initial_state_sha256": target.initial_state_sha256,
              "original_state_sha256": target.initial_state_sha256, "config": {"logit_tolerance": tolerance},
              "environment": {"torch": torch.__version__, "torchvision": torchvision.__version__, "numpy": np.__version__},
              "cost_phases": phase_costs, "total_costs": target.costs(), "reset": reset,
              "shared_acquisition": {"feature_phases": phase_costs, "load_seconds": target.load_seconds,
                                     "initial_download_receipt": str((directory / "acquisition-initial.json").resolve()),
                                     "initial_download_receipt_sha256": digest(directory / "acquisition-initial.json"),
                                     "interpretation": "Charge original data/model acquisition and FIT/VERIFY feature extraction once; cached reads do not erase their cost."},
              "cached_live_checks": cached_checks, "export_wall_seconds": time.monotonic() - started,
              "check_inference_performed": False,
              "interpretation": "One published learned classifier. Original errors are repair targets; original correct answers are protected. No fabricated reference/gain cohorts."}
    write_json(output / "task.json", result)
    return result
