"""Development-only research kits and data-only, independent parameter checking.

An investigator may use arbitrary Python/PyTorch inside its isolated workspace.
This module never executes its code. Only finite replacement parameter tensors
cross into the trusted evaluator; ordinary target inference defines the outcome.
"""

import contextlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from . import head_repair as hr
from .cases import digest, read_json, write_json
from .contrast import partition
from .evidence_study import score
from .investigation_task import load_task
from .runner import environment, load_partition
from .targets import TargetPair, tensor_digest


# Copied into the readonly kit. It imports no repository modules or private data.
LAB_SOURCE = '''"""Optional helpers; the model, tokenizer and parameters are directly accessible.

from lab import ResearchCase
case = ResearchCase(case_dir)        # CPU by default; no downloads
case.fit / case.verify               # human-labeled development examples
case.model / case.tokenizer          # ordinary editable PyTorch/Transformers objects
case.original_state / case.reference_state  # original CPU checkpoint tensors
case.assets                          # cached ORIGINAL features/logits, never edited features
case.batch(rows)                     # differentiable model inputs; case.model(**batch)
case.predict(rows, role="current")   # batched no-grad logits; also updated/reference
case.reset()                         # restore tensors/eval mode; clear module hooks/grads
case.save_patch(path)                # only changed original parameter values, safetensors

Write strategy.py with investigate(case_dir, output_dir), returning a relative
safetensors filename within output_dir. Empty tensors mean unchanged/abstention.
CHECK is absent. FIT and VERIFY are both development data; neither is a final test.
Small numerical fitting/gradient experiments are available; substantial retraining
is not authorized. Generated examples have no automatic trustworthy label.
reset() does not reset RNG, parameter/global hooks, or arbitrary user-created
state. Manage those explicitly. Fresh processes isolate strategy tests/checking.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

class ResearchCase:
    def __init__(self, directory, *, device="cpu"):
        self.directory = Path(directory)
        self.info = json.loads((self.directory / "case.json").read_text())
        for name, expected in self.info["files"].items():
            with (self.directory / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError("Changed research input: " + name)
        self.device = torch.device(device)
        if self.device.type not in {"cpu", "mps"}:
            raise ValueError("Only local CPU/MPS execution is available")
        torch.set_num_threads(4)
        torch.manual_seed(self.info["execution"]["seed"])
        self.fit = json.loads((self.directory / "fit.json").read_text())
        self.verify = json.loads((self.directory / "verify.json").read_text())
        with np.load(self.directory / "assets.npz", allow_pickle=False) as values:
            self.assets = {key: values[key] for key in values.files}
        config = AutoConfig.from_pretrained(self.directory / "updated", local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_config(
            config, attn_implementation=self.info["execution"]["attention"])
        expected = set(self.model.state_dict())
        def state(role):
            value = torch.load(self.directory / role / self.info["models"][role]["weights"],
                               weights_only=True, map_location="cpu")
            for name in set(value) - expected:
                if name != "roberta.embeddings.position_ids":
                    raise ValueError("Unexpected checkpoint tensor")
                del value[name]
            return value
        self.original_state = state("updated")
        self.reference_state = state("reference")
        self.tokenizer = AutoTokenizer.from_pretrained(self.directory / "updated", local_files_only=True)
        self.model.load_state_dict(self.original_state, strict=True)
        self.model.eval().to(self.device)
        self.original_buffers = {name: value.detach().cpu().clone()
                                 for name, value in self.model.named_buffers()}
        self.helper_forward_calls = self.helper_forward_examples = 0

    def batch(self, rows):
        return self.tokenizer([row["text"] for row in rows], padding=True, truncation=True,
                              max_length=self.info["execution"]["max_length"],
                              return_tensors="pt").to(self.device)

    def predict(self, rows, *, role="current", batch_size=None):
        if role not in {"current", "updated", "reference"} or not rows:
            raise ValueError("Invalid role or empty observations")
        size = self.info["execution"]["batch_size"] if batch_size is None else batch_size
        if type(size) is not int or size < 1:
            raise ValueError("batch_size must be a positive integer")
        previous = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()} if role != "current" else None
        training = self.model.training
        outputs = []
        try:
            if role != "current":
                self.model.load_state_dict(self.original_state if role == "updated" else self.reference_state)
            self.model.eval()
            with torch.no_grad():
                for start in range(0, len(rows), size):
                    batch = rows[start:start + size]
                    self.helper_forward_calls += 1
                    self.helper_forward_examples += len(batch)
                    values = self.model(**self.batch(batch)).logits
                    if not torch.isfinite(values).all():
                        raise ValueError("Nonfinite target output")
                    outputs.append(values.detach().cpu())
            return torch.cat(outputs)
        finally:
            if previous is not None:
                self.model.load_state_dict(previous, strict=True)
            self.model.train(training)

    def reset(self):
        for module in self.model.modules():
            for name in ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks",
                         "_backward_pre_hooks", "_forward_hooks_with_kwargs",
                         "_forward_hooks_always_called", "_forward_pre_hooks_with_kwargs"):
                hooks = getattr(module, name, None)
                if hooks is not None:
                    hooks.clear()
            module._is_full_backward_hook = None
        for parameter in self.model.parameters():
            parameter.grad = None
        self.model.load_state_dict(self.original_state, strict=True)
        with torch.no_grad():
            for name, value in self.model.named_buffers():
                value.copy_(self.original_buffers[name].to(value.device))
        self.model.eval()

    def save_patch(self, path):
        parameters = dict(self.model.named_parameters())
        if set(parameters) != set(self.info["parameters"]):
            raise ValueError("The final architecture must retain all original parameter names")
        for name, value in self.model.named_buffers():
            if not torch.equal(value.detach().cpu(), self.original_buffers[name]):
                raise ValueError("Final buffer changes are not parameter repairs: " + name)
        patch = {}
        for name, value in parameters.items():
            value = value.detach().cpu().contiguous()
            original = self.original_state[name]
            if value.shape != original.shape or value.dtype != original.dtype or not torch.isfinite(value).all():
                raise ValueError("Invalid final parameter: " + name)
            if not torch.equal(value, original):
                patch[name] = value.clone()
        save_file(patch, str(path))
        return str(path)
'''


def checker_sources():
    names = ("research_case.py", "targets.py", "cases.py", "checking.py", "head_repair.py",
             "evidence_study.py", "runner.py", "investigation_task.py", "contrast.py")
    return {name: digest(Path(__file__).parent / name) for name in names}


def _relative(name):
    value = Path(name)
    if not isinstance(name, str) or value.is_absolute() or ".." in value.parts or not value.parts:
        raise ValueError("Expected a relative artifact path")
    return value


def _verify_bundle(bundle, expected=None):
    bundle = Path(bundle)
    if expected and digest(bundle / "case.json") != expected:
        raise ValueError("Research case manifest changed")
    info = read_json(bundle / "case.json")
    if info.get("version") != 1:
        raise ValueError("Unknown research case version")
    for name, checksum in info["files"].items():
        path = bundle / _relative(name)
        if path.is_symlink() or not path.is_file() or digest(path) != checksum:
            raise ValueError("Changed research input: " + name)
    return info


def prepare_case(discovery_dir, output):
    """Create output/bundle and output/private.json; read no CHECK examples.

    The caller exposes only bundle to the strategy. Model files are independent
    copies, never hardlinks/symlinks into the original cache. All originals stay
    unchanged. Existing output is rejected rather than silently regenerated.
    """
    started = time.monotonic()
    discovery_dir, output = Path(discovery_dir), Path(output)
    task, data, raw = load_task(discovery_dir)
    data_dir = Path(task["data_directory"])
    if digest(data_dir / "manifest.json") != task["manifest_sha256"]:
        raise ValueError("Source case manifest changed")
    manifest = read_json(data_dir / "manifest.json")
    rows = load_partition(data_dir, "discovery", manifest)
    fit_ids, verify_ids = partition(rows)
    fit, verify = [rows[i] for i in fit_ids], [rows[i] for i in verify_ids]
    if fit != data["fit_rows"] or [row["group"] for row in verify] != data["verify_groups"]:
        raise ValueError("Existing development split differs")
    if [row["label"] for row in verify] != raw["verify_labels"].tolist():
        raise ValueError("Verification labels differ from cached evidence")
    pair = TargetPair(data_dir, device="cpu", healthy=task["healthy"])
    if tensor_digest(pair.model.state_dict()) != task["updated_state_sha256"]:
        raise ValueError("Target state differs from cached development evidence")
    parameters = {name: {"shape": list(p.shape), "dtype": str(p.dtype),
                         "bytes": p.numel() * p.element_size()}
                  for name, p in pair.model.named_parameters()}
    output.mkdir(parents=True, exist_ok=False)
    bundle = output / "bundle"
    bundle.mkdir()
    write_json(bundle / "fit.json", fit)
    write_json(bundle / "verify.json", verify)
    shutil.copyfile(discovery_dir / "assets.npz", bundle / "assets.npz")
    shutil.copyfile(Path(__file__).with_name("evidence_selection.py"), bundle / "evidence_selection.py")
    shutil.copyfile(Path(__file__).with_name("balanced_head.py"), bundle / "balanced_head.py")
    (bundle / "lab.py").write_text(LAB_SOURCE)
    models = {}
    for role in ("reference", "updated"):
        source_role = "updated" if task["healthy"] else role
        model = manifest["config"]["models"][source_role]
        models[role] = {key: model[key] for key in ("repo", "revision", "weights", "sha256")}
        target = bundle / role
        target.mkdir()
        allowed = {model["weights"], "config.json", "tokenizer.json", "tokenizer_config.json",
                   "special_tokens_map.json", "vocab.json", "merges.txt", "added_tokens.json"}
        for filename in sorted(allowed):
            source = data_dir / source_role / filename
            if source.is_file():
                shutil.copyfile(source, target / filename)
        if digest(target / model["weights"]) != model["sha256"]:
            raise ValueError("Copied checkpoint checksum differs")
    info = {"version": 1, "case_id": task["case_id"], "case_group": task["case_group"],
            "healthy": task["healthy"], "models": models, "parameters": parameters,
            "execution": {key: manifest["config"]["execution"][key]
                          for key in ("seed", "batch_size", "max_length", "attention")},
            "label_names": ["nothate", "hate"],
            "files": {str(p.relative_to(bundle)): digest(p) for p in sorted(bundle.rglob("*")) if p.is_file()},
            "objective": "Recover update regressions with zero losses among originally correct examples; ordinary inference after parameter reload. Abstain if no useful repair is selected.",
            "data_scope": "Previously inspected development cases. FIT and VERIFY are visible; CHECK is absent. Cached features belong only to original updated weights.",
            "shared_acquisition": task["shared_acquisition"]}
    write_json(bundle / "case.json", info)
    private = {"version": 1, "bundle": str(bundle.resolve()), "bundle_sha256": digest(bundle / "case.json"),
               "data_directory": str(data_dir.resolve()), "manifest_sha256": task["manifest_sha256"],
               "updated_state_sha256": task["updated_state_sha256"], "healthy": task["healthy"],
               "device": task["device"], "tolerance": task["config"]["logit_tolerance"],
               "discovery_task_sha256": digest(discovery_dir / "task.json"),
               "source_sha256": checker_sources(), "environment": environment(),
               "preparation_seconds": time.monotonic() - started, "load_seconds": pair.load_seconds}
    write_json(output / "private.json", private)
    return {"bundle": str(bundle.resolve()), "private_manifest": str((output / "private.json").resolve()),
            "bundle_sha256": private["bundle_sha256"], "private_sha256": digest(output / "private.json"),
            "preparation_seconds": private["preparation_seconds"]}


def _load_private(path):
    private = read_json(path)
    if private.get("version") != 1 or private["source_sha256"] != checker_sources():
        raise ValueError("Research checker source changed")
    if private["environment"] != environment():
        raise ValueError("Research checker environment changed")
    if digest(Path(private["data_directory"]) / "manifest.json") != private["manifest_sha256"]:
        raise ValueError("Source case manifest changed")
    info = _verify_bundle(private["bundle"], private["bundle_sha256"])
    return private, info


def validate_patch(bundle, patch):
    """Validate data only against original names/shapes/dtypes and finite values."""
    info, patch = _verify_bundle(bundle), Path(patch)
    specs = info["parameters"]
    if patch.is_symlink() or not patch.is_file() or patch.suffix != ".safetensors":
        raise ValueError("Patch must be a regular safetensors file")
    if patch.stat().st_size > sum(v["bytes"] for v in specs.values()) + 2 * 1024 * 1024:
        raise ValueError("Patch exceeds the complete parameter size")
    with safe_open(patch, framework="pt", device="cpu") as tensors:
        names = list(tensors.keys())
        if not set(names) <= set(specs):
            raise ValueError("Patch contains unknown/non-parameter names")
        for name in names:
            if list(tensors.get_slice(name).get_shape()) != specs[name]["shape"]:
                raise ValueError("Patch parameter shape differs: " + name)
            value = tensors.get_tensor(name)
            if str(value.dtype) != specs[name]["dtype"] or not value.is_floating_point() or not torch.isfinite(value).all():
                raise ValueError("Patch parameter dtype/value invalid: " + name)
    return {"sha256": digest(patch), "bytes": patch.stat().st_size,
            "names": sorted(names), "empty": not names}


@contextlib.contextmanager
def parameter_patch(pair, tensors):
    """Apply replacement values and restore complete state/RNG even on failure."""
    params = dict(pair.model.named_parameters())
    original = {k: v.detach().clone() for k, v in pair.model.state_dict().items()}
    buffers = {name: value.detach().clone() for name, value in pair.model.named_buffers()}
    modes = {name: module.training for name, module in pair.model.named_modules()}
    cpu_rng = torch.get_rng_state()
    mps_rng = torch.mps.get_rng_state() if pair.device.type == "mps" else None
    started = time.monotonic()
    try:
        with torch.no_grad():
            for name, value in tensors.items():
                if name not in params or value.shape != params[name].shape or value.dtype != params[name].dtype or not torch.isfinite(value).all():
                    raise ValueError("Invalid actual parameter replacement: " + name)
                params[name].copy_(value.to(params[name].device))
        pair.model.eval()
        pair.synchronize()
        pair.intervention_seconds += time.monotonic() - started
        yield
    finally:
        started = time.monotonic()
        pair.model.load_state_dict(original, strict=True)
        with torch.no_grad():
            for name, value in pair.model.named_buffers():
                value.copy_(buffers[name])
        for name, module in pair.model.named_modules():
            module.training = modes[name]
        torch.set_rng_state(cpu_rng)
        if mps_rng is not None:
            torch.mps.set_rng_state(mps_rng)
        pair.synchronize()
        pair.intervention_seconds += time.monotonic() - started


def _measure(pair, rows, tensors, tolerance, *, audit_reset):
    inputs = pair.inputs(rows)
    updated = pair.ordinary(inputs).numpy()
    with pair.intervention({"kind": "weights", "alpha": 0}):
        reference = pair.ordinary(inputs).numpy()
    original_hash = tensor_digest(pair.model.state_dict())
    reset = {}
    if audit_reset:
        clean = pair.ordinary(inputs[:8]).numpy()
        with parameter_patch(pair, {}):
            noop = pair.ordinary(inputs[:8]).numpy()
        rng = torch.get_rng_state().clone()
        try:
            with parameter_patch(pair, tensors):
                pair.ordinary(inputs[:8])
                torch.rand(3)
                raise RuntimeError("intentional research patch cleanup")
        except RuntimeError as error:
            if str(error) != "intentional research patch cleanup":
                raise
        restored = pair.ordinary(inputs[:8]).numpy()
        if not torch.equal(rng, torch.get_rng_state()):
            raise AssertionError("Parameter edit leaked RNG state")
        reset = {"noop": hr.compare_logits(noop, clean, tolerance),
                 "exception_restore": hr.compare_logits(restored, clean, tolerance)}
    with parameter_patch(pair, tensors):
        proposed = pair.ordinary(inputs).numpy()
    if tensor_digest(pair.model.state_dict()) != original_hash:
        raise AssertionError("Parameter edit leaked target state")
    labels = np.asarray([row["label"] for row in rows], dtype=np.int64)
    result = score(labels, updated, proposed, reference)
    result["abstained"] = not tensors
    if not tensors and not np.array_equal(updated, proposed):
        raise AssertionError("Empty patch changed ordinary inference")
    return result, {"labels": labels, "reference": reference, "updated": updated, "proposed": proposed}, reset


def _target(private):
    pair = TargetPair(private["data_directory"], device=private["device"], healthy=private["healthy"])
    if tensor_digest(pair.model.state_dict()) != private["updated_state_sha256"]:
        raise ValueError("Actual target differs from staged case")
    return pair


def evaluate_patch(private_manifest, patch, output=None):
    """Independently score a data-only patch on visible FIT/VERIFY; no CHECK read."""
    started = time.monotonic()
    private_hash = digest(private_manifest)
    private, info = _load_private(private_manifest)
    identity = validate_patch(private["bundle"], patch)
    if output is not None and (Path(output).exists() or Path(output).with_suffix(".failure.json").exists()):
        raise FileExistsError("Preserve previous development evaluation")
    pair = None
    try:
        tensors = load_file(str(patch), device="cpu")
        pair = _target(private)
        report = {"phase": "complete", "private_sha256": private_hash, "patch": identity,
                  "case_id": info["case_id"], "scores": {}}
        for part in ("fit", "verify"):
            rows = read_json(Path(private["bundle"]) / (part + ".json"))
            report["scores"][part], _, _ = _measure(pair, rows, tensors, private["tolerance"], audit_reset=False)
        if digest(patch) != identity["sha256"] or digest(private_manifest) != private_hash or checker_sources() != private["source_sha256"]:
            raise ValueError("Research inputs/source changed during evaluation")
        report.update(costs=pair.costs(), wall_seconds=time.monotonic() - started)
        if output is not None:
            write_json(output, report)
        return report
    except Exception as error:
        failure = {"phase": "failed", "error": str(error), "private_sha256": private_hash, "patch": identity,
                   "costs": pair.costs() if pair is not None else None,
                   "wall_seconds": time.monotonic() - started}
        if output is not None:
            write_json(Path(output).with_suffix(".failure.json"), failure)
        error.research_failure = failure
        raise


def check_patch(private_manifest, patch, output, *, replay_report=None):
    """Fresh independent CHECK, then explicit fresh-process replay of the same patch.

    The session controller must freeze all selections before calling this function.
    No generated strategy or submitted Python is executed in this process.
    """
    started = time.monotonic()
    output, patch = Path(output), Path(patch)
    registration = output.with_suffix(".registration.json")
    if output.exists() or registration.exists():
        raise FileExistsError("Preserve earlier checker results and failed attempts")
    private_hash = digest(private_manifest)
    private, info = _load_private(private_manifest)
    identity = validate_patch(private["bundle"], patch)
    prior = None
    if replay_report is not None:
        prior = read_json(replay_report)
        receipt = read_json(Path(replay_report).with_suffix(".receipt.json"))
        if receipt != {"report_sha256": digest(replay_report), "raw_sha256": prior["raw_sha256"]}:
            raise ValueError("Original CHECK report receipt changed")
        if prior.get("phase") != "complete" or prior["private_sha256"] != private_hash or prior["patch"] != identity:
            raise ValueError("Replay differs from the original checked submission")
        if digest(Path(replay_report).with_suffix(".npz")) != prior["raw_sha256"]:
            raise ValueError("Original CHECK arrays changed")
    registration_value = {"private_sha256": private_hash, "patch": identity,
                          "replay_report_sha256": digest(replay_report) if replay_report else None}
    write_json(registration, registration_value)
    pair = None
    try:
        tensors = load_file(str(patch), device="cpu")
        pair = _target(private)
        rows = load_partition(private["data_directory"], "check", pair.manifest)
        development = [row for part in ("fit", "verify") for row in read_json(Path(private["bundle"]) / (part + ".json"))]
        if {r["group"] for r in rows} & {r["group"] for r in development}:
            raise ValueError("CHECK groups overlap development")
        result, raw, reset = _measure(pair, rows, tensors, private["tolerance"], audit_reset=True)
        report = {"phase": "complete", "stage": "replay" if prior else "check", "case_id": info["case_id"],
                  "private_sha256": private_hash, "patch": identity, "score": result, "reset": reset,
                  "rows": [{k: r[k] for k in ("id", "group", "label")} for r in rows],
                  "restored_state_sha256": tensor_digest(pair.model.state_dict()), "costs": pair.costs()}
        if prior is not None:
            with np.load(Path(replay_report).with_suffix(".npz"), allow_pickle=False) as previous:
                exact = set(previous.files) == set(raw) and all(np.array_equal(previous[k], raw[k]) for k in raw)
            if not exact or report["score"] != prior["score"] or report["rows"] != prior["rows"]:
                raise AssertionError("Fresh replay differs from original CHECK")
            report.update(replay_exact=True, original_check_sha256=digest(replay_report))
        if digest(patch) != identity["sha256"] or digest(private_manifest) != private_hash or checker_sources() != private["source_sha256"]:
            raise ValueError("Research inputs/source changed during checking")
        report["raw_sha256"] = hr.save_arrays(output.with_suffix(".npz"), raw)
        report["wall_seconds"] = time.monotonic() - started
        write_json(output, report)
        write_json(output.with_suffix(".receipt.json"), {"report_sha256": digest(output), "raw_sha256": report["raw_sha256"]})
        return report
    except Exception as error:
        write_json(output.with_suffix(".failure.json"), {"phase": "failed", "error": str(error),
                   "private_sha256": private_hash, "patch": identity,
                   "costs": pair.costs() if pair is not None else None,
                   "wall_seconds": time.monotonic() - started})
        raise
