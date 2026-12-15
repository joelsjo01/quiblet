"""Stage and independently check a local Llama fine-tuning regression."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
import torch

from . import benchmark, causal_answers, causal_evaluation, causal_lab, research_case
from .cases import QUALIFIED_CAUSAL_CHECKPOINTS as QUALIFIED_INTERFACE
from .cases import digest, publish_json, read_json, write_json
from .research_case import _verify_bundle, validate_patch


CASE_NAMES = ("update", "healthy")
SINGLE_CASE = "case"
ROLES = ("reference", "updated")
FILES = {"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
         "special_tokens_map.json", "chat_template.jinja", "model.safetensors.index.json"}


def case_paths(root):
    root = Path(root).resolve()
    names = CASE_NAMES
    if (root / SINGLE_CASE).exists():
        if any((root / name).exists() for name in CASE_NAMES):
            raise ValueError("Ambiguous trial root contains both paired and standalone cases")
        names = (SINGLE_CASE,)
    return {name: str(root / name) for name in names}


def _sources():
    modules = (causal_lab, causal_answers, causal_evaluation, research_case, benchmark)
    paths = [Path(__file__), *(Path(module.__file__) for module in modules), benchmark.ROOT / "requirements-inspect.lock"]
    return {path.name: digest(path) for path in paths}


def _copy(source, target):
    # APFS clones have independent inodes and avoid duplicating unchanged weights.
    if subprocess.run(["/bin/cp", "-c", str(source), str(target)], capture_output=True).returncode:
        shutil.copyfile(source, target)


def _verified_file(source, name, receipt, files):
    path = source / name
    if Path(name).name != name or not path.is_file():
        raise ValueError(f"Invalid checkpoint file: {name}")
    checksum = digest(path)
    if receipt is not None and receipt["files"].get(name, {}).get("sha256") != checksum:
        raise ValueError(f"Source file changed: {name}")
    files[name] = {"sha256": checksum}
    return path


def _stage_checkpoint(source, destination, *, vocabulary, adapt=None):
    receipt_file = source / "quiblet-download.json"
    receipt = read_json(receipt_file) if receipt_file.is_file() else None
    files = {}

    def verify(name):
        return _verified_file(source, name, receipt, files)

    destination.mkdir()
    for name in sorted(FILES - {"model.safetensors.index.json"}):
        if (source / name).is_file():
            _copy(verify(name), destination / name)
    config = read_json(destination / "config.json")
    provenance = ("_name_or_path", "name_or_path", "base_model_name_or_path", "_commit_hash")
    for field in provenance:
        config.pop(field, None)
    tokenizer_config = destination / "tokenizer_config.json"
    if tokenizer_config.is_file():
        tokenizer_metadata = read_json(tokenizer_config)
        if any(field in tokenizer_metadata for field in provenance):
            write_json(tokenizer_config, {k: v for k, v in tokenizer_metadata.items() if k not in provenance})
    index_name = "model.safetensors.index.json"
    if (source / index_name).is_file():
        original = read_json(verify(index_name))["weight_map"]
        shards = sorted(set(original.values()))
    else:
        original = None
        shards = ["model.safetensors"]
    if any(Path(shard).name != shard for shard in shards):
        raise ValueError("Checkpoint index contains an invalid shard filename")
    index, parameters, seen = {}, {}, set()
    for number, shard in enumerate(shards):
        path = verify(shard)
        with safe_open(path, framework="pt", device="cpu") as handle:
            pending, size, chunk = {}, 0, 0

            def flush():
                if pending:
                    filename = f"weights-{number:02d}-{chunk:02d}.safetensors"
                    save_file(pending, str(destination / filename), metadata={"format": "pt"})
                    index.update(dict.fromkeys(pending, filename))
                    pending.clear()

            for name in handle.keys():
                if name in seen or (original is not None and original.get(name) != shard):
                    raise ValueError(f"Weight does not match its checkpoint index: {name}")
                seen.add(name)
                value = handle.get_tensor(name)
                if name == "lm_head.weight" and config.get("tie_word_embeddings"):
                    embedding = "model.embed_tokens.weight"
                    if original is not None and embedding not in original:
                        raise ValueError("Tied head lacks its input embedding")
                    embedding_path = source / original[embedding] if original is not None else path
                    with safe_open(embedding_path, framework="pt", device="cpu") as other:
                        if embedding not in other.keys():
                            raise ValueError("Tied head lacks its input embedding")
                        shared = other.get_tensor(embedding)
                        if (shared.shape != value.shape or shared.dtype != value.dtype
                                or not torch.equal(shared.view(torch.uint8), value.view(torch.uint8))):
                            raise ValueError("Tied head and input embedding differ")
                        del shared
                    continue
                if not value.is_floating_point():
                    raise ValueError(f"Expected floating-point Llama weight: {name}")
                if name in {"model.embed_tokens.weight", "lm_head.weight"}:
                    # The fine-tune stores 64 extra padding rows. Neither tokenizer has those IDs.
                    if value.shape[0] < vocabulary:
                        raise ValueError("Checkpoint is missing tokenizer vocabulary rows")
                    value = value[:vocabulary]
                if adapt is not None:
                    value = adapt(name, value)
                value = value.to(torch.float16).contiguous()
                if size + value.nbytes > 512 * 1024 ** 2 and pending:
                    flush()
                    size, chunk = 0, chunk + 1
                pending[name] = value
                size += value.nbytes
                parameters[name] = {"shape": list(value.shape), "dtype": str(value.dtype), "bytes": value.nbytes}
            flush()
    if not index or (original is not None and seen != set(original)):
        raise ValueError("Checkpoint index differs from its tensor files")
    config["vocab_size"] = vocabulary
    config.pop("torch_dtype", None)
    config["dtype"] = "float16"
    write_json(destination / "config.json", config)
    write_json(destination / "model.safetensors.index.json", {
        "metadata": {"total_size": sum(item["bytes"] for item in parameters.values())},
        "weight_map": index,
    })
    return {**(receipt or {}), "files": files}, parameters


def _stage_lora(source, destination, base, base_receipt, parameters, vocabulary):
    """Materialize ordinary PEFT linear LoRA in FP32 before the shared FP16 cast."""
    receipt_path = source / "quiblet-download.json"
    receipt = read_json(receipt_path) if receipt_path.is_file() else None
    files = {}
    config = read_json(_verified_file(source, "adapter_config.json", receipt, files))
    for name in FILES:
        if (source / name).is_file():
            _verified_file(source, name, receipt, files)
    if (source / "model.safetensors").is_file() or (source / "model.safetensors.index.json").is_file():
        raise ValueError("Choose a single adapter or full model as the updated checkpoint")
    parent = config.get("base_model_name_or_path")
    # Meta's Llama 3.2 1B Instruct Git-LFS pointer 5daf23edd80cedb879a4a18e6049a19b2417a3f7
    # binds this SHA-256 and byte length. It also identifies byte-identical mirrors.
    verified_mirror = (parent == "meta-llama/Llama-3.2-1B-Instruct"
        and base_receipt["files"].get("model.safetensors", {}).get("sha256")
        == "1ff795ff6a07e6a68085d206fb84417da2f083f68391c2843cd2b8ac6df8538f")
    if (not isinstance(parent, str) or not parent
            or not (base_receipt.get("source") == parent or Path(parent).resolve() == base.resolve() or verified_mirror)
            or (config.get("revision") and base_receipt.get("revision") != config["revision"])):
        raise ValueError("The supplied reference does not match the adapter's declared base and revision")
    if config.get("peft_type") != "LORA" or config.get("bias", "none") != "none":
        raise ValueError("Expected an ordinary bias-free linear LoRA adapter")
    # Training metadata and the standard linear inference fields. Reject active
    # extensions rather than silently interpreting a different algorithm as LoRA.
    metadata = {"peft_type", "peft_version", "bias", "base_model_name_or_path", "revision", "task_type",
                "r", "lora_alpha", "lora_dropout", "inference_mode", "target_modules", "megatron_core",
                "qalora_group_size"}
    for key, value in config.items():
        if key == "init_lora_weights" and type(value) is bool:
            continue
        if key not in metadata and value not in (None, False, {}, []):
            raise ValueError(f"Unsupported linear LoRA setting: {key}")
    rank, alpha, modules = config.get("r"), config.get("lora_alpha"), config.get("target_modules")
    if (type(rank) is not int or rank < 1 or type(alpha) not in (int, float) or not math.isfinite(alpha)
            or not isinstance(modules, list) or not modules or not all(isinstance(m, str) and m for m in modules)):
        raise ValueError("Expected a positive LoRA rank, finite alpha and explicit target modules")
    targets = set()
    for module in modules:
        suffix = module + ".weight"
        matches = {name for name in parameters if name == suffix or name.endswith("." + suffix)}
        if not matches or "model.embed_tokens.weight" in matches:
            raise ValueError(f"LoRA target must identify linear weights in the reference: {module}")
        targets.update(matches)
    path = _verified_file(source, "adapter_model.safetensors", receipt, files)
    with safe_open(path, framework="pt", device="cpu") as factors:
        prefixes = {name: "base_model.model." + name.removesuffix(".weight") for name in targets}
        expected = {prefix + suffix for prefix in prefixes.values() for suffix in (".lora_A.weight", ".lora_B.weight")}
        if set(factors.keys()) != expected:
            raise ValueError("Adapter matrices do not match the declared target modules")

        def adapt(name, weight):
            if name not in prefixes:
                return weight
            a = factors.get_tensor(prefixes[name] + ".lora_A.weight")
            b = factors.get_tensor(prefixes[name] + ".lora_B.weight")
            if (weight.ndim != 2 or a.shape != (rank, weight.shape[1]) or b.shape != (weight.shape[0], rank)
                    or not a.is_floating_point() or not b.is_floating_point()):
                raise ValueError(f"Invalid LoRA factor shapes or dtypes for {name}")
            merged = torch.addmm(weight.float(), b.float(), a.float(), alpha=alpha / rank).to(torch.float16)
            if not torch.isfinite(merged).all():
                raise ValueError(f"Nonfinite merged LoRA weight: {name}")
            return merged

        base_used, staged = _stage_checkpoint(base, destination, vocabulary=vocabulary, adapt=adapt)
    if base_used != base_receipt:
        raise ValueError("Reference changed while merging adapter")
    return {**(receipt or {}), "files": files, "base": base_used,
            "merge": {"method": "linear_lora_fp32_then_fp16", "adapted_matrices": len(targets)}}, staged


def prepare(reference, updated, source, output, *, case_group, max_new_tokens, healthy_updated=None,
            blind_start=False, standalone_healthy=False):
    """Stage a paired repair study or one fresh investigation of a healthy update."""
    if standalone_healthy and healthy_updated is not None:
        raise ValueError("The standalone trial takes its two checkpoints as reference and updated")
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".causal-") as scratch:
        staged = Path(scratch) / "cases"
        _prepare(reference, updated, source, staged, output, case_group=case_group,
                 max_new_tokens=max_new_tokens, healthy_updated=healthy_updated, blind_start=blind_start,
                 standalone_healthy=standalone_healthy)
        staged.rename(output)


def _prepare(reference, updated, source, output, final, *, case_group, max_new_tokens, healthy_updated, blind_start,
             standalone_healthy):
    started = time.monotonic()
    reference, updated, source = map(Path, (reference, updated, source))
    if not isinstance(case_group, str) or not case_group.strip() or type(max_new_tokens) is not int or max_new_tokens <= 0:
        raise ValueError("Declare a case group and a positive generation allowance for the suite")
    suite = read_json(source)
    causal_evaluation.validate_suite(suite, standalone_healthy=standalone_healthy)
    splits = suite["parts"]
    names = (SINGLE_CASE,) if standalone_healthy else CASE_NAMES
    bundle = output / names[0] / "bundle"
    bundle.mkdir(parents=True)
    ref_tokenizer = causal_lab.AutoTokenizer.from_pretrained(reference, local_files_only=True)
    for path in (updated,) if healthy_updated is None else (updated, healthy_updated):
        path = Path(path)
        if (path / "adapter_config.json").is_file() and not any(path.glob("tokenizer*")):
            continue  # An adapter without tokenizer files inherits its declared base tokenizer.
        tokenizer = causal_lab.AutoTokenizer.from_pretrained(path, local_files_only=True)
        if ref_tokenizer.get_vocab() != tokenizer.get_vocab() or ref_tokenizer.chat_template != tokenizer.chat_template:
            raise ValueError("Checkpoints differ in tokenizer vocabulary or chat template")
    vocabulary = len(ref_tokenizer)
    ref, ref_parameters = _stage_checkpoint(reference, bundle / "reference", vocabulary=vocabulary)
    if (updated / "adapter_config.json").is_file():
        upd, parameters = _stage_lora(updated, bundle / "updated", reference, ref, ref_parameters, vocabulary)
    else:
        upd, parameters = _stage_checkpoint(updated, bundle / "updated", vocabulary=vocabulary)
    if ref_parameters != parameters:
        raise ValueError("The released Llama checkpoints have different parameter sets")
    # One chat template and tokenizer for both checkpoints.
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json"):
        if (bundle / "reference" / name).is_file():
            shutil.copyfile(bundle / "reference" / name, bundle / "updated" / name)
    execution = {"batch_size": 4, "max_new_tokens": max_new_tokens, "chat_template_date": causal_lab.CHAT_TEMPLATE_DATE}
    reference_config = bundle / "reference/generation_config.json"
    config = read_json(reference_config if reference_config.is_file() else bundle / "reference/config.json")
    stop = config.get("eos_token_id", ref_tokenizer.eos_token_id)
    stop_ids = [stop] if type(stop) is int else stop
    if (not isinstance(stop_ids, list) or not stop_ids
            or any(type(i) is not int or not 0 <= i < vocabulary for i in stop_ids)
            or ref_tokenizer.eos_token_id is None):
        raise ValueError("Reference checkpoint needs known stop tokens in the shared vocabulary")
    execution["eos_token_ids"] = list(dict.fromkeys([*stop_ids, ref_tokenizer.eos_token_id]))
    originals = {role: tree_hash(bundle / role) for role in ROLES}
    if standalone_healthy:
        indices = {role: read_json(bundle / role / "model.safetensors.index.json")["weight_map"] for role in ROLES}
        for name, shard in indices["reference"].items():
            with safe_open(bundle / "reference" / shard, framework="pt") as before, \
                    safe_open(bundle / "updated" / indices["updated"][name], framework="pt") as after:
                if not torch.equal(before.get_tensor(name), after.get_tensor(name)):
                    break
        else:
            raise ValueError("The standalone healthy trial requires at least one genuinely changed weight")
    for case_name in names:
        directory = output / case_name
        case_bundle = directory / "bundle"
        healthy = standalone_healthy or case_name == "healthy"
        sources = {"reference": ref, "update": upd}
        if case_name == "healthy":
            for role in ROLES if healthy_updated is None else ("reference",):
                (case_bundle / role).mkdir(parents=True)
                for path in (bundle / "updated").iterdir():
                    _copy(path, case_bundle / role / path.name)
            sources = {"reference": upd, "update": upd}
            if healthy_updated is not None:
                healthy_receipt, healthy_parameters = _stage_checkpoint(
                    Path(healthy_updated), case_bundle / "updated", vocabulary=vocabulary)
                if healthy_parameters != parameters:
                    raise ValueError("Control checkpoint parameter set differs")
                for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json"):
                    if (case_bundle / "reference" / name).is_file():
                        shutil.copyfile(case_bundle / "reference" / name, case_bundle / "updated" / name)
                sources["update"] = healthy_receipt
        shutil.copyfile(causal_lab.__file__, case_bundle / "lab.py")
        shutil.copyfile(causal_answers.__file__, case_bundle / "causal_answers.py")
        for part in ("fit", "verify"):
            write_json(case_bundle / f"{part}.json", splits[part])
        write_json(directory / "check.json", splits["check"])
        hashes = {role: tree_hash(case_bundle / role) for role in ROLES} if case_name == "healthy" else originals
        info = {
            "version": 1, "interface": QUALIFIED_INTERFACE,
            "case_id": "causal-checkpoint-pair",
            "objective": "Find and recover regressions while preserving useful behavior. Leave healthy weights unchanged.",
            "data_scope": "Public labeled development examples with individual answer contracts.",
            "parameters": parameters, "execution": execution,
            "files": {p.relative_to(case_bundle).as_posix(): digest(p)
                      for p in sorted(case_bundle.rglob("*")) if p.is_file()},
        }
        write_json(case_bundle / "case.json", info)
        if not blind_start:
            report = causal_evaluation.prepare_public_report(case_bundle, hashes, final.parent / ".public-baselines")
            report_name = "development-benchmark.json"
            write_json(case_bundle / report_name, report)
            info["files"][report_name] = digest(case_bundle / report_name)
            info["fit_summary"] = report["summary"]
            write_json(case_bundle / "case.json", info)
        private = {
            "version": 2, "backend": "causal", "bundle": str(final / case_name / "bundle"),
            "bundle_sha256": digest(case_bundle / "case.json"),
            "check_sha256": digest(directory / "check.json"), "healthy": healthy,
            "case_id": f"{case_group}-{case_name}",
            "case_group": case_group,
            "models": hashes, "source_sha256": _sources(),
            "preparation_seconds": time.monotonic() - started,
            "sources": {**sources, "examples_sha256": digest(source)},
        }
        write_json(directory / "qualification.json", splits["qualification"])
        if standalone_healthy:
            private["standalone_healthy"] = True
        private.update(contract=suite["contract"], qualification_sha256=digest(directory / "qualification.json"))
        if not blind_start:
            for split, predictions in report["answers"].items():
                rows = read_json(case_bundle / f"{split}.json")
                causal_evaluation.seed_public_cache(directory, private, info, split, rows, predictions)
        write_json(directory / "private.json", private)
        validate_public_case(case_bundle)


def tree_hash(directory):
    hashes = {p.name: digest(p) for p in sorted(directory.iterdir()) if p.is_file()}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def validate_public_case(bundle, expected=None):
    bundle = Path(bundle)
    if bundle.is_symlink():
        raise ValueError("The public bundle must be an independent directory")
    info = _verify_bundle(bundle, expected)
    if info.get("interface") != QUALIFIED_INTERFACE or info["files"].get("lab.py") != digest(causal_lab.__file__):
        raise ValueError("Unexpected causal checkpoint interface")
    if info["files"].get("causal_answers.py") != digest(causal_answers.__file__):
        raise ValueError("Unexpected public grading helper")
    observed = set()
    for path in bundle.rglob("*"):
        if path.is_symlink() or (path.is_file() and path.stat().st_nlink != 1):
            raise ValueError("Checkpoint bundles require independent files")
        if path.is_file():
            observed.add(path.relative_to(bundle).as_posix())
    if observed != set(info["files"]) | {"case.json"}:
        raise ValueError("Unexpected unmanifested causal case file")
    allowed = {"case.json", "fit.json", "verify.json", "lab.py", "causal_answers.py"}
    report_name = "development-benchmark.json"
    if "fit_summary" in info:
        if (report_name not in observed
                or info["fit_summary"] != read_json(bundle / report_name)["summary"]):
            raise ValueError("Public FIT benchmark does not match the case briefing")
        allowed.add(report_name)
    for role in ROLES:
        index = read_json(bundle / role / "model.safetensors.index.json")["weight_map"]
        if not index or not all(re.fullmatch(r"weights-[0-9]+-[0-9]+\.safetensors", v) for v in index.values()):
            raise ValueError("Invalid qualified checkpoint index")
        if not {f"{role}/{name}" for name in index.values()} <= observed:
            raise ValueError("Missing weights in the qualified checkpoint")
        allowed.update(f"{role}/{name}" for name in FILES | set(index.values()))
    if (observed - allowed or not {"fit.json", "verify.json"} <= observed
            or not all(f"{role}/{name}" in observed for role in ROLES for name in
                       ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json"))):
        raise ValueError("Unexpected file in the public qualified case")
    return info


def load_private(path):
    private = read_json(path)
    if private.get("version") != 2 or private.get("backend") != "causal":
        raise ValueError("Prepare the case with the current qualified checkpoint format")
    if private["source_sha256"] != _sources():
        raise ValueError("Causal checker source changed")
    if digest(Path(path).with_name("check.json")) != private["check_sha256"]:
        raise ValueError("Protected causal examples changed")
    if digest(Path(path).with_name("qualification.json")) != private["qualification_sha256"]:
        raise ValueError("Causal qualification examples changed")
    info = validate_public_case(private["bundle"], private["bundle_sha256"])
    return private, info


def require_qualification(path):
    private, _ = load_private(path)
    return causal_evaluation.require_qualification(path, private)


def qualify_case(path):
    return causal_evaluation.qualify_case(path, load_private=load_private)


def evaluate_patch(private_path, patch, output=None, *, limit=None):
    started = time.monotonic()
    private, info = load_private(private_path)
    identity = validate_patch(private["bundle"], patch)
    case = causal_lab.ResearchCase(private["bundle"])
    scores, receipts = causal_evaluation.measure_public(private, info, case, patch, identity, limit)
    report = {"phase": "complete", "private_sha256": digest(private_path), "patch": identity,
              "case_id": info["case_id"], "scores": scores, "wall_seconds": time.monotonic() - started}
    if limit is not None:
        report["public_limit_per_split"] = limit
    report["inference"] = receipts
    if output is not None:
        write_json(output, report)
    return report


def check_patch(private_path, patch, output, *, replay_report=None):
    started = time.monotonic()
    private, info = load_private(private_path)
    output = Path(output)
    registration = output.with_suffix(".registration.json")
    if output.exists() or registration.exists():
        raise FileExistsError(output)
    identity = validate_patch(private["bundle"], patch)
    provenance = {"private_sha256": digest(private_path), "patch": identity,
                  "replay_report_sha256": digest(replay_report) if replay_report else None}
    provenance["qualification_sha256"] = causal_evaluation.require_qualification(Path(private_path), private)
    publish_json(registration, provenance)
    case = causal_lab.ResearchCase(private["bundle"])
    rows = read_json(Path(private_path).with_name("check.json"))
    if {r["id"] for r in rows} & {r["id"] for r in case.fit + case.verify}:
        raise ValueError("Development examples overlap independent checking")
    scores, raw, receipts = causal_evaluation.measure(private, info, case, {"check": rows}, patch, identity,
                                                       audit_reset=True, replay=replay_report is not None)
    raw = {key: np.asarray(values, dtype=str) for key, values in raw.items()}
    if digest(patch) != identity["sha256"]:
        raise ValueError("Patch changed during independent checking")
    result = scores["check"]
    result["abstained"] = identity["empty"]
    if identity["empty"] and not np.array_equal(raw["check_updated"], raw["check_proposed"]):
        raise AssertionError("Empty patch changed ordinary outputs")
    report = {"phase": "complete", "stage": "replay" if replay_report else "check", "case_id": info["case_id"],
              "private_sha256": digest(private_path), "patch": identity, "score": result,
              "rows": [row["id"] for row in rows], "wall_seconds": time.monotonic() - started}
    report["inference"] = receipts["check"]
    report["qualification_sha256"] = provenance["qualification_sha256"]
    if replay_report:
        prior = read_json(replay_report)
        prior_raw = Path(replay_report).with_suffix(".npz")
        if (prior["private_sha256"] != report["private_sha256"] or prior["patch"] != identity
                or prior.get("qualification_sha256") != report.get("qualification_sha256")
                or prior["rows"] != report["rows"] or prior["score"] != result
                or prior["raw_sha256"] != digest(prior_raw)):
            raise ValueError("Original independent result differs from replay")
        with np.load(prior_raw, allow_pickle=False) as previous:
            if set(previous.files) != set(raw) or any(not np.array_equal(previous[k], raw[k]) for k in raw):
                raise AssertionError("Fresh Llama replay changed generated responses")
        report.update(replay_exact=True, original_check_sha256=digest(replay_report))
    raw_path = output.with_suffix(".npz")
    np.savez_compressed(raw_path, **raw)
    report["raw_sha256"] = digest(raw_path)
    write_json(output, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    if len(sys.argv) > 1 and sys.argv[1] == "compare-blends":
        parser.add_argument("command", choices=("compare-blends",))
        parser.add_argument("case", type=Path)
        parser.add_argument("output", type=Path)
        parser.add_argument("--reference-fractions", nargs="+", type=float, required=True)
        args = parser.parse_args()
        result = causal_evaluation.compare_blends(args.case / "private.json", args.reference_fractions,
                                                  args.output, load_private=load_private)
        print(json.dumps({"status": result["status"], "selected": result["selected"]}))
        raise SystemExit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "qualify":
        parser.add_argument("command", choices=("qualify",))
        parser.add_argument("case", type=Path)
        args = parser.parse_args()
        result = qualify_case(args.case / "private.json")["result"]
        print(json.dumps(result, indent=2))
        raise SystemExit({"pass": 0, "fail": 1, "inconclusive": 2}[result["status"]])
    for name in ("reference", "updated", "source", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--case-group", required=True, help="Use source as a frozen behavior suite with this checkpoint lineage")
    parser.add_argument("--max-new-tokens", type=int, required=True)
    parser.add_argument("--healthy-updated", type=Path, help="Optional genuinely updated control to qualify")
    parser.add_argument("--standalone-healthy", action="store_true",
                        help="Investigate this healthy pair directly with an independently qualified preservation suite")
    parser.add_argument("--blind-start", action="store_true",
                        help="Omit the public FIT baseline when measuring independent discovery")
    prepare(**vars(parser.parse_args()))
