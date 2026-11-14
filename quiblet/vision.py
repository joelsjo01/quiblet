"""Audited CIFAR100 acquisition and a frozen-head CLIP vision update backend."""

import csv
import hashlib
import tarfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer, CLIPConfig, CLIPModel, CLIPVisionConfig, CLIPImageProcessorPil

from .cases import digest, download, read_json, write_json
from .targets import TargetPair, tensor_digest, validate_candidate


def parse_binary(data, expected_count):
    if len(data) != expected_count * 3074:
        raise ValueError("CIFAR binary member has the wrong size")
    rows = np.frombuffer(data, dtype=np.uint8).reshape(expected_count, 3074)
    if np.any(rows[:, 0] >= 20) or np.any(rows[:, 1] >= 100):
        raise ValueError("CIFAR labels outside declared taxonomy")
    return rows


def split_images(train, test, train_pairs, test_pairs, seed):
    """Union published visual relatives and exact pixels before excluding/splitting."""
    offset = len(train)
    parent = list(range(offset + len(test)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(a, b):
        a, b = find(a), find(b)
        parent[max(a, b)] = min(a, b)

    pixels = {}
    exact_pairs = 0
    for index, row in enumerate(list(train) + list(test)):
        fingerprint = hashlib.sha256(row[2:].tobytes()).digest()
        if fingerprint in pixels:
            union(index, pixels[fingerprint])
            exact_pairs += 1
        pixels[fingerprint] = index
    for pairs, other_count, other_offset in ((train_pairs, len(train), 0), (test_pairs, len(test), offset)):
        for row in pairs:
            a, b, judgment = int(row["TestID"]), int(row["TrainID"]), int(row["Judgment"])
            if not 0 <= a < len(test) or not 0 <= b < other_count or judgment not in (0, 1, 2):
                raise ValueError("Invalid published duplicate relation")
            union(offset + a, other_offset + b)
    train_roots = {find(index) for index in range(offset)}
    result = {"discovery": [], "check": []}
    excluded = 0
    for index, row in enumerate(test):
        root = find(offset + index)
        if root in train_roots:
            excluded += 1
            continue
        group = f"cifar100-component:{root}"
        bucket = int(hashlib.sha256(f"{seed}:{group}".encode()).hexdigest(), 16) % 2
        result["discovery" if bucket == 0 else "check"].append({
            "id": f"cifar100-test:{index}", "index": index, "group": group,
            "label": int(row[1]), "coarse_label": int(row[0]), "round": "cifar100",
        })
    for rows in result.values():
        rows.sort(key=lambda row: hashlib.sha256(f"{seed}:{row['id']}".encode()).digest())
    if not all(result.values()):
        raise ValueError("No independent images remain in one partition")
    audit = {"train_images": len(train), "test_images": len(test), "exact_duplicate_pairs": exact_pairs,
             "published_train_pairs": len(train_pairs), "published_test_pairs": len(test_pairs),
             "judgments_grouped": [0, 1, 2], "excluded_train_related_test_images": excluded,
             "partitions": {name: {"rows": len(rows), "groups": len({r['group'] for r in rows}),
                                    "labels": dict(Counter(r["label"] for r in rows))}
                            for name, rows in result.items()}}
    return result, audit


def prepare_vision(config_path, directory, *, data_only=False):
    """Download pinned artifacts; parse only fixed binary members, never pickle data."""
    config = read_json(config_path)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    receipts = []
    data = config["dataset"]
    previous = read_json(directory / "manifest.json") if (directory / "manifest.json").exists() else {}
    known_hashes = {item["url"]: item["sha256"] for item in previous.get("acquisition", [])}

    def acquire(url, relative, expected=None):
        receipt = download(url, directory / relative, expected or known_hashes.get(url))
        receipt["relative_path"] = relative
        receipts.append(receipt)
        return directory / relative

    archive = acquire(data["url"], "cifar100-binary.tar.gz", data.get("sha256"))
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != data["md5"]:
            raise ValueError("Official CIFAR100 archive MD5 mismatch")
    with tarfile.open(archive, "r:gz") as bundle:
        def member(name, size):
            info = bundle.getmember("cifar-100-binary/" + name)
            if not info.isfile() or info.size != size:
                raise ValueError("Unexpected CIFAR archive member")
            return bundle.extractfile(info).read()

        train = parse_binary(member("train.bin", 50000 * 3074), 50000)
        test_bytes = member("test.bin", 10000 * 3074)
        test = parse_binary(test_bytes, 10000)
        fine_info = bundle.getmember("cifar-100-binary/fine_label_names.txt")
        if not fine_info.isfile() or fine_info.size > 10000:
            raise ValueError("Invalid CIFAR taxonomy member")
        fine_names = bundle.extractfile(fine_info).read().decode("ascii").splitlines()
    published_names = list(fine_names)
    if len(published_names) != 100 or published_names[26] != "crab":
        raise ValueError("Unexpected CIFAR100 original fine-label order")
    published_names[26] = "cra"  # Preserve the published fine-tuning head's spelling.
    if published_names != config["class_names"]:
        raise ValueError("Dataset class order differs from frozen text head")
    pairs = {}
    for name, item in data["duplicate_relations"].items():
        path = acquire(item["url"], name + ".csv", item["sha256"])
        with path.open(newline="") as stream:
            pairs[name] = list(csv.DictReader(stream))
    partitions, audit = split_images(train, test, pairs["train_duplicates"], pairs["test_duplicates"], data["split_seed"])
    (directory / "test.bin").write_bytes(test_bytes)
    for name, rows in partitions.items():
        write_json(directory / (name + ".json"), rows)
    if not data_only:
        for role, info in config["models"].items():
            for filename in info["files"]:
                url = f"https://huggingface.co/{info['repo']}/resolve/{info['revision']}/{filename}"
                acquire(url, role + "/" + filename, info["sha256"] if filename == info["weights"] else None)
    manifest = {"config": config, "config_sha256": digest(config_path), "split_audit": audit,
                "partition_sha256": {name: digest(directory / (name + ".json")) for name in partitions},
                "derived_sha256": {"test.bin": digest(directory / "test.bin")}, "acquisition": receipts,
                "class_names_original": fine_names, "external_compute_usd": 0,
                "provenance_limit": "Fine-tuning split/seed/selection history and CLIP pretraining overlap are unverified; development only.",
                "model_license": "OpenAI CLIP upstream MIT; fine-tune card has no separate weight license; no redistribution."}
    write_json(directory / "manifest.json", manifest)
    return manifest


def vision_block(name):
    if name.startswith("encoder.layers."):
        return "layer." + name.split(".")[2]
    if name.startswith("embeddings."):
        return "embeddings"
    if name.startswith(("pre_layrnorm.", "post_layernorm.")):
        return "normalization"
    raise ValueError(f"Unrecognized vision tensor: {name}")


def strip_vision_prefix(state):
    if not state or any(not name.startswith("vision_model.") for name in state):
        raise ValueError("Fine-tune must contain only vision_model tensors")
    return {name.removeprefix("vision_model."): value for name, value in state.items()}


def load_clip_state(model, state):
    """Handle only verified historical position buffers, then load strictly."""
    state = dict(state)
    expected = model.state_dict()
    for name in set(state) - set(expected):
        if name not in {"text_model.embeddings.position_ids", "vision_model.embeddings.position_ids"}:
            raise ValueError(f"Unexpected CLIP state tensor: {name}")
        value = state.pop(name)
        length = (model.config.text_config.max_position_embeddings if name.startswith("text_model.")
                  else (model.config.vision_config.image_size // model.config.vision_config.patch_size) ** 2 + 1)
        if not torch.equal(value, torch.arange(length).unsqueeze(0)):
            raise ValueError("Invalid historical CLIP positions")
    model.load_state_dict(state, strict=True)


def prompt_average(projected):
    return F.normalize(F.normalize(projected, dim=-1).mean(dim=0), dim=-1)


class VisionTargetPair(TargetPair):
    """One resettable vision encoder; both endpoints share a fixed CLIP text head."""

    def __init__(self, directory, *, device="cpu", healthy=False):
        start = time.monotonic()
        self.directory = Path(directory)
        self.manifest = read_json(self.directory / "manifest.json")
        self.config = self.manifest["config"]
        self.execution = self.config["execution"]
        self.label_names = self.config["class_names"]
        self.observation_page_size = 16
        self.device = torch.device(device)
        if self.device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS unavailable")
        torch.set_num_threads(4)
        torch.manual_seed(self.execution["seed"])
        if self.device.type == "mps":
            torch.mps.manual_seed(self.execution["seed"])
        self._verify_artifacts()
        base_config = CLIPConfig.from_pretrained(self.directory / "reference", local_files_only=True)
        fine_config = CLIPVisionConfig.from_pretrained(self.directory / "updated", local_files_only=True)
        for field in ("hidden_act", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
                      "image_size", "patch_size", "num_channels", "layer_norm_eps", "attention_dropout"):
            if getattr(base_config.vision_config, field) != getattr(fine_config, field):
                raise ValueError(f"Vision execution configs differ: {field}")
        base_state = torch.load(self.directory / "reference" / self.config["models"]["reference"]["weights"],
                                weights_only=True, map_location="cpu")
        base = CLIPModel._from_config(base_config, attn_implementation=self.execution["attention"])
        load_clip_state(base, base_state)
        base.eval()
        self.reference = {name: value.detach().clone() for name, value in base.vision_model.state_dict().items()}
        updated = strip_vision_prefix(load_file(str(self.directory / "updated" / self.config["models"]["updated"]["weights"])))
        if set(updated) != set(self.reference):
            raise ValueError("Vision endpoint keys differ")
        for name, value in updated.items():
            if value.shape != self.reference[name].shape or value.dtype != self.reference[name].dtype or value.dtype != torch.float32:
                raise ValueError(f"Vision state mismatch: {name}")
        self.updated = updated
        self.healthy = healthy
        if healthy:
            self.reference = self.updated
        del base_state
        head_start = time.monotonic()
        tokenizer = AutoTokenizer.from_pretrained(self.directory / "reference", local_files_only=True)
        head = []
        with torch.inference_mode():
            for classname in self.config["class_names"]:
                prompts = [template.format(c=classname) for template in self.config["templates"]]
                tokens = tokenizer(prompts, padding=True, return_tensors="pt")
                pooled = base.text_model(**tokens).pooler_output
                head.append(prompt_average(base.text_projection(pooled)))
        self.head_seconds = time.monotonic() - head_start
        self.head = torch.stack(head).to(self.device)
        self.projection = base.visual_projection.weight.detach().clone().to(self.device)
        self.logit_scale = base.logit_scale.detach().clone().to(self.device)
        self.model = base.vision_model
        self.model.load_state_dict(self.updated, strict=True)
        self.model.eval().to(self.device)
        del base
        self.processor = CLIPImageProcessorPil.from_pretrained(self.directory / "reference", local_files_only=True)
        self.images = np.memmap(self.directory / "test.bin", dtype=np.uint8, mode="r", shape=(10000, 3074))
        self.blocks = ["layer." + str(index) for index in range(fine_config.num_hidden_layers)] + ["embeddings", "normalization"]
        self.editable_parameter_count = sum(p.numel() for p in self.model.parameters())
        self.parameter_count = self.editable_parameter_count + self.projection.numel() + self.head.numel() + 1
        self.frozen_sha256 = self._frozen_digest()
        self.load_seconds = time.monotonic() - start
        self.forward_examples = self.forward_tokens = 0
        self.forward_seconds = self.intervention_seconds = 0.0

    def _verify_artifacts(self):
        for item in self.manifest["acquisition"]:
            relative = Path(item["relative_path"])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Invalid artifact receipt path")
            path = self.directory / relative
            if not path.is_file() or digest(path) != item["sha256"]:
                raise ValueError(f"Vision artifact changed: {relative}")
        for relative, expected in self.manifest["derived_sha256"].items():
            if relative != "test.bin" or digest(self.directory / relative) != expected:
                raise ValueError("Derived image bytes changed")
        for role, info in self.config["models"].items():
            if digest(self.directory / role / info["weights"]) != info["sha256"]:
                raise ValueError("Vision checkpoint checksum mismatch")

    def _frozen_digest(self):
        return tensor_digest({"head": self.head, "projection": self.projection, "logit_scale": self.logit_scale})

    def materialize(self, candidate):
        candidate = validate_candidate(candidate, self.blocks)
        if candidate["kind"] != "weights":
            raise ValueError("Only weight candidates can be materialized")
        result = {}
        for name, old in self.reference.items():
            alpha = candidate["blocks"].get(vision_block(name), candidate["alpha"])
            result[name] = self.updated[name] if alpha == 1 else old if alpha == 0 else torch.lerp(old, self.updated[name], alpha)
        return result

    def inputs(self, records):
        indices = []
        fingerprint = hashlib.sha256()
        for record in records:
            index = record["index"]
            if type(index) is not int or not 0 <= index < len(self.images) or int(self.images[index, 1]) != record["label"]:
                raise ValueError("Image record index/label mismatch")
            indices.append(index)
            fingerprint.update(index.to_bytes(8, "little"))
            fingerprint.update(self.images[index].tobytes())
        self.tokenization = {"modality": "image", "examples": len(indices), "raw_input_sha256": fingerprint.hexdigest(),
                             "processor": "CLIPImageProcessorPil", "frozen_head_sha256": self.frozen_sha256,
                             "image_size": 224, "patch_size": 32, "prompts": len(self.head) * len(self.config["templates"])}
        return indices

    def ordinary(self, inputs, *, deadline=None):
        start = time.monotonic()
        outputs = []
        try:
            with torch.inference_mode():
                for offset in range(0, len(inputs), self.execution["batch_size"]):
                    if deadline is not None and time.monotonic() >= deadline:
                        raise TimeoutError("Vision execution deadline reached")
                    indices = inputs[offset:offset + self.execution["batch_size"]]
                    images = [Image.fromarray(np.array(self.images[i, 2:]).reshape(3, 32, 32).transpose(1, 2, 0)) for i in indices]
                    batch = self.processor(images=images, return_tensors="pt")["pixel_values"].to(self.device)
                    self.forward_examples += len(indices)
                    self.forward_tokens += len(indices) * 50
                    features = self.model(pixel_values=batch).pooler_output
                    projected = F.linear(features, self.projection)
                    logits = F.normalize(projected, dim=-1) @ self.head.T * self.logit_scale.exp()
                    if not torch.isfinite(logits).all().item():
                        raise ValueError("Non-finite CLIP output")
                    outputs.append(logits.detach().cpu())
        finally:
            self.synchronize()
            self.forward_seconds += time.monotonic() - start
        return torch.cat(outputs)

    def costs(self):
        return {**super().costs(), "modality": "image", "head_seconds": self.head_seconds,
                "head_prompts": len(self.head) * len(self.config["templates"]),
                "editable_parameter_count": self.editable_parameter_count,
                "sequence_position_definition": "50 vision positions per image; no padding"}

    def verify_reset(self, inputs):
        result = super().verify_reset(inputs)
        if self._frozen_digest() != self.frozen_sha256:
            raise AssertionError("Frozen CLIP head or projection changed")
        result["frozen_head_sha256"] = self.frozen_sha256
        return result
