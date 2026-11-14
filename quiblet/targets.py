"""Pinned RoBERTa targets and resettable, replayable weight interventions."""

import contextlib
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from .cases import digest, read_json


def parameter_block(name):
    pieces = name.split(".")
    if name.startswith("roberta.encoder.layer."):
        return "layer." + pieces[3]
    return "embeddings" if name.startswith("roberta.embeddings.") else "classifier"


def validate_candidate(candidate, blocks, num_labels=None):
    if isinstance(candidate, dict) and candidate.get("kind") == "gate":
        if set(candidate) != {"kind", "min_reference_confidence", "max_updated_confidence", "reference_label"}:
            raise ValueError("Invalid confidence-gate fields")
        for key in ("min_reference_confidence", "max_updated_confidence"):
            value = candidate[key]
            if type(value) not in {int, float} or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Gate confidence limits must be finite in [0, 1]")
        label = candidate["reference_label"]
        if label is not None and (type(label) is not int or label < 0 or (num_labels is not None and label >= num_labels)):
            raise ValueError("Invalid gate reference label")
        return {"kind": "gate", "min_reference_confidence": float(candidate["min_reference_confidence"]),
                "max_updated_confidence": float(candidate["max_updated_confidence"]), "reference_label": label}
    if isinstance(candidate, dict) and candidate.get("kind") == "threshold":
        if num_labels is not None and num_labels != 2:
            raise ValueError("A binary threshold requires exactly two labels")
        value = candidate.get("threshold")
        if (set(candidate) != {"kind", "threshold"} or type(value) not in {int, float}
                or not math.isfinite(value) or not 0 < value < 1):
            raise ValueError("A decision threshold must be finite and strictly between 0 and 1")
        return {"kind": "threshold", "threshold": float(value)}
    if not isinstance(candidate, dict) or set(candidate) - {"kind", "alpha", "blocks"}:
        raise ValueError("Invalid intervention fields")
    if candidate.get("kind") not in {"weights", "ensemble"}:
        raise ValueError("Unknown intervention kind")
    alpha = candidate.get("alpha")
    def coefficient(value):
        if type(value) not in {int, float} or not math.isfinite(value) or not -2 <= value <= 2:
            raise ValueError("Coefficients must be finite numbers in [-2, 2]")
        return float(value)
    alpha = coefficient(alpha)
    overrides = candidate.get("blocks", {})
    if not isinstance(overrides, dict) or set(overrides) - set(blocks):
        raise ValueError("Unknown parameter block")
    overrides = {key: coefficient(value) for key, value in sorted(overrides.items())}
    if candidate["kind"] == "ensemble" and (overrides or not 0 <= alpha <= 1):
        raise ValueError("A probability ensemble requires alpha in [0, 1] and no blocks")
    return {"kind": candidate["kind"], "alpha": alpha, "blocks": overrides}


def is_unchanged(candidate, blocks):
    if candidate["kind"] == "gate":
        return False
    if candidate["kind"] == "threshold":
        return candidate["threshold"] == 0.5
    return all(candidate["blocks"].get(block, candidate["alpha"]) == 1 for block in blocks)


def tensor_digest(state):
    result = hashlib.sha256()
    for name, value in sorted(state.items()):
        result.update(name.encode())
        result.update(str(value.dtype).encode())
        result.update(str(tuple(value.shape)).encode())
        result.update(value.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


class TargetPair:
    def __init__(self, directory, *, device="cpu", healthy=False):
        start = time.monotonic()
        self.directory = Path(directory)
        self.manifest = read_json(self.directory / "manifest.json")
        self.config = self.manifest["config"]
        self.execution = self.config["execution"]
        self.device = torch.device(device)
        if device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS unavailable; request --device cpu explicitly or grant local GPU access")
        torch.set_num_threads(4)
        torch.manual_seed(self.execution["seed"])
        if device == "mps":
            torch.mps.manual_seed(self.execution["seed"])
        self._verify_artifacts()
        states = {}
        configs = {}
        for role, info in self.config["models"].items():
            path = self.directory / role
            configs[role] = AutoConfig.from_pretrained(path, local_files_only=True)
            states[role] = torch.load(path / info["weights"], weights_only=True, map_location="cpu")
        if configs["reference"].id2label != configs["updated"].id2label:
            raise ValueError("Reference/update label mappings differ")
        if configs["updated"].id2label != {0: "nothate", 1: "hate"}:
            raise ValueError("Unverified target label mapping")
        for field in ("model_type", "hidden_act", "hidden_size", "intermediate_size", "layer_norm_eps",
                      "num_attention_heads", "num_hidden_layers", "max_position_embeddings",
                      "position_embedding_type", "pad_token_id", "type_vocab_size", "vocab_size"):
            if getattr(configs["reference"], field, None) != getattr(configs["updated"], field, None):
                raise ValueError(f"Reference/update execution configs differ: {field}")
        if set(states["reference"]) != set(states["updated"]):
            raise ValueError("Reference/update state keys differ")
        for name, value in states["reference"].items():
            other = states["updated"][name]
            if value.shape != other.shape or value.dtype != other.dtype:
                raise ValueError(f"Incompatible state: {name}")
            if not value.is_floating_point() and not torch.equal(value, other):
                raise ValueError(f"Non-floating buffer changed: {name}")
        self.model = AutoModelForSequenceClassification.from_config(
            configs["updated"], attn_implementation=self.execution["attention"])
        # Historical Transformers checkpoints stored this deterministic buffer.
        expected = self.model.state_dict()
        for role in states:
            for name in set(states[role]) - set(expected):
                if name != "roberta.embeddings.position_ids":
                    raise ValueError(f"Unexpected checkpoint tensor: {name}")
                value = states[role].pop(name)
                if not torch.equal(value, torch.arange(value.shape[1]).unsqueeze(0)):
                    raise ValueError("Invalid historical position_ids buffer")
            if set(states[role]) != set(expected):
                raise ValueError("Missing checkpoint tensors")
        self.reference = states["updated"] if healthy else states["reference"]
        self.updated = states["updated"]
        self.healthy = healthy
        self.model.load_state_dict(self.updated, strict=True)
        self.model.eval().to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.directory / "updated", local_files_only=True)
        self.blocks = sorted({parameter_block(name) for name in self.updated},
                             key=lambda name: (not name.startswith("layer."),
                                               int(name.split(".")[1]) if name.startswith("layer.") else 0,
                                               name))
        self.parameter_count = sum(p.numel() for p in self.model.parameters())
        self.label_names = ["nothate", "hate"]
        self.observation_page_size = 128
        self.load_seconds = time.monotonic() - start
        self.forward_examples = 0
        self.forward_tokens = 0
        self.forward_seconds = 0.0
        self.intervention_seconds = 0.0

    def _verify_artifacts(self):
        for role, info in self.config["models"].items():
            if digest(self.directory / role / info["weights"]) != info["sha256"]:
                raise ValueError(f"{role} checkpoint checksum mismatch")
        for filename in ("vocab.json", "merges.txt"):
            if digest(self.directory / "reference" / filename) != digest(self.directory / "updated" / filename):
                raise ValueError(f"Tokenizer mismatch: {filename}")
        for item in self.manifest["acquisition"]:
            original = Path(item["file"])
            relative = item.get("relative_file", item.get("relative_path"))
            if relative is not None:
                relative = Path(relative)
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError("Invalid artifact receipt path")
                path = self.directory / relative
            elif original.parent.name in self.config["models"]:
                path = self.directory / original.parent.name / original.name
            elif original.name == "source.csv":
                path = self.directory / original.name
            else:
                raise ValueError("Unrecognized artifact receipt")
            # Resolve against this data root, including after directory relocation.
            if not path.is_file() or digest(path) != item["sha256"]:
                raise ValueError(f"Artifact changed after preparation: {path.name}")

    def synchronize(self):
        if self.device.type == "mps":
            torch.mps.synchronize()

    def materialize(self, candidate):
        candidate = validate_candidate(candidate, self.blocks)
        if candidate["kind"] != "weights":
            raise ValueError("An ensemble has two endpoint states, not one materialized state")
        result = {}
        for name, old in self.reference.items():
            alpha = candidate["blocks"].get(parameter_block(name), candidate["alpha"])
            new = self.updated[name]
            if not old.is_floating_point() or alpha == 1:
                result[name] = new
            elif alpha == 0:
                result[name] = old
            else:
                result[name] = torch.lerp(old, new, alpha)
        return result

    @contextlib.contextmanager
    def intervention(self, candidate):
        cpu_rng = torch.get_rng_state()
        mps_rng = torch.mps.get_rng_state() if self.device.type == "mps" else None
        start = time.monotonic()
        try:
            self.model.load_state_dict(self.materialize(candidate), strict=True)
            self.model.eval()
            self.synchronize()
            self.intervention_seconds += time.monotonic() - start
            yield
        finally:
            start = time.monotonic()
            self.model.load_state_dict(self.updated, strict=True)
            self.model.eval()
            torch.set_rng_state(cpu_rng)
            if mps_rng is not None:
                torch.mps.set_rng_state(mps_rng)
            self.synchronize()
            self.intervention_seconds += time.monotonic() - start

    def inputs(self, records):
        limit = self.execution["max_length"]
        raw_lengths = [len(self.tokenizer.encode(r["text"], truncation=False)) for r in records]
        encoded = self.tokenizer([r["text"] for r in records], truncation=True, max_length=limit,
                                 padding=False, return_attention_mask=True)
        inputs = [{key: values[i] for key, values in encoded.items()} for i in range(len(records))]
        self.tokenization = {"max_length": limit, "truncated_examples": sum(n > limit for n in raw_lengths),
                             "max_original_length": max(raw_lengths),
                             "encoded_sha256": hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()}
        return inputs

    def ordinary(self, inputs, *, deadline=None):
        start = time.monotonic()
        outputs = []
        try:
            with torch.inference_mode():
                for offset in range(0, len(inputs), self.execution["batch_size"]):
                    if deadline is not None and time.monotonic() >= deadline:
                        raise TimeoutError("Target execution deadline reached")
                    items = inputs[offset:offset + self.execution["batch_size"]]
                    batch = self.tokenizer.pad(items, padding=True, return_tensors="pt").to(self.device)
                    # Count attempted execution even if the model raises or emits NaNs.
                    self.forward_examples += len(items)
                    self.forward_tokens += batch["input_ids"].numel()
                    logits = self.model(**batch).logits
                    if not torch.isfinite(logits).all().item():
                        raise ValueError("Non-finite target output")
                    outputs.append(logits.detach().cpu())
        finally:
            self.synchronize()
            self.forward_seconds += time.monotonic() - start
        return torch.cat(outputs)

    def predict(self, candidate, inputs, *, endpoints=None, deadline=None):
        candidate = validate_candidate(candidate, self.blocks, len(self.label_names) if hasattr(self, "label_names") else None)
        if candidate["kind"] == "gate":
            updated = endpoints[1] if endpoints is not None else self.predict(
                {"kind": "weights", "alpha": 1}, inputs, deadline=deadline)
            eligible = (updated.max(-1).values.double() <= candidate["max_updated_confidence"]).nonzero().flatten()
            if not len(eligible):
                return updated
            reference = endpoints[0][eligible] if endpoints is not None else self.predict(
                {"kind": "weights", "alpha": 0}, [inputs[i] for i in eligible.tolist()], deadline=deadline)
            selected = updated[eligible]
            mask = ((reference.max(-1).values.double() >= candidate["min_reference_confidence"])
                    & (reference.argmax(-1) != selected.argmax(-1)))
            if candidate["reference_label"] is not None:
                mask &= reference.argmax(-1) == candidate["reference_label"]
            result = updated.clone()
            result[eligible[mask]] = reference[mask]
            return result
        if candidate["kind"] == "threshold":
            # Keep the original probabilities. The trusted decision rule applies
            # the recorded threshold when converting them to predicted labels.
            return endpoints[1] if endpoints is not None else self.predict(
                {"kind": "weights", "alpha": 1}, inputs, deadline=deadline)
        if candidate["kind"] == "ensemble":
            if endpoints is None:
                endpoints = tuple(self.predict({"kind": "weights", "alpha": a}, inputs,
                                               deadline=deadline) for a in (0, 1))
            return torch.lerp(endpoints[0], endpoints[1], candidate["alpha"])
        with self.intervention(candidate):
            return self.ordinary(inputs, deadline=deadline).softmax(-1)

    def costs(self):
        return {"load_seconds": self.load_seconds, "forward_seconds": self.forward_seconds,
                "intervention_seconds": self.intervention_seconds,
                "forward_examples": self.forward_examples, "padded_tokens": self.forward_tokens,
                "device": str(self.device), "dtype": "float32", "parameter_count": self.parameter_count,
                "external_compute_usd": 0}

    def verify_reset(self, inputs):
        start = time.monotonic()
        before = self.ordinary(inputs)
        updated_hash = tensor_digest(self.updated)
        with self.intervention({"kind": "weights", "alpha": 1}):
            noop = self.ordinary(inputs)
        try:
            with self.intervention({"kind": "weights", "alpha": 0}):
                changed = self.ordinary(inputs)
                torch.rand(3)  # State must be restored after an exception too.
                raise RuntimeError("intentional cleanup check")
        except RuntimeError as error:
            if str(error) != "intentional cleanup check":
                raise
        after = self.ordinary(inputs)
        restored_hash = tensor_digest(self.model.state_dict())
        noop_error = (before - noop).abs().max().item()
        reset_error = (before - after).abs().max().item()
        if updated_hash != restored_hash or noop_error > 1e-6 or reset_error > 1e-6:
            raise AssertionError("Target no-op/reset invariant failed")
        return {"noop_max_abs_logit_error": noop_error, "reset_max_abs_logit_error": reset_error,
                "reference_intervention_max_abs_effect": (before - changed).abs().max().item(),
                "restored_state_sha256": restored_hash, "seconds": time.monotonic() - start}


def open_target(directory, *, device="cpu", healthy=False):
    config = read_json(Path(directory) / "manifest.json")["config"]
    backend = config.get("target_backend", "roberta")
    if backend == "clip":
        from .vision import VisionTargetPair
        return VisionTargetPair(directory, device=device, healthy=healthy)
    if backend != "roberta":
        raise ValueError("Unknown target backend")
    return TargetPair(directory, device=device, healthy=healthy)
