"""Historical prefix-continuation case under the current Transformers runtime.

This source-port reproduction preserves the exact upstream methods. Everything
else uses the installed runtime, not the historical software environment.
"""

import ast
import contextlib
import copy
import hashlib
import time
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from .cases import digest, download, read_json, write_json
from .runner import environment, source_hashes
from .targets import tensor_digest


# Upstream Transformers source is Apache-2.0; copyright Hugging Face Inc.
# Exact methods, including original comments and whitespace, from the pinned revisions.
UPSTREAM_METHODS = {
    "buggy": r'''def _prefill(
        self: "GenerativePreTrainedModel",
        input_ids: torch.LongTensor,
        generation_config: GenerationConfig,
        model_kwargs: dict,
        is_first_iteration: bool = True,
    ):
        """
        Perform the prefill stage of generation.

        Note that usually, the prefill stage is always the first iteration of a new input batch, and thus multimodal inputs etc
        should be treated as if it's the first iteration. However, for assisted decoding, assistants call `generate`
        several time in a row for a same batch of inputs, so we need to pass `is_first_iteration` here for such cases.
        """
        # When restarting from previous cache, the `input_ids` are either the FULL sequence, including previous inputs,
        # or only the new tokens but in this case the attention_mask still contains the FULL sequence (because otherwise we may
        # lose some early padding tokens information). So slice inputs according to that if needed
        # When restarting from `inputs_embeds`, it's always the FULL sequence, and we always need to slice
        next_sequence_length = None
        inputs_embeds = model_kwargs.get("inputs_embeds")
        use_inputs_embeds = False
        if not self.config.is_encoder_decoder and inputs_embeds is not None and is_first_iteration:
            use_inputs_embeds = True
        if (cache := model_kwargs.get("past_key_values")) is not None:
            past_length = cache.get_seq_length()
            # It will be sliced as inputs_embeds = inputs_embeds[:, -next_sequence_length:, :] in `prepare_inputs_for_generation`
            if use_inputs_embeds:
                next_sequence_length = model_kwargs["inputs_embeds"].shape[1] - past_length
            else:
                attention_mask_key = "decoder_attention_mask" if self.config.is_encoder_decoder else "attention_mask"
                attention_mask = model_kwargs.get(attention_mask_key)
                mask_length = (
                    attention_mask.shape[1]
                    if attention_mask is not None
                    else getattr(generation_config, "_mask_length", -1)
                )
                # In this case we need to slice - if it's smaller than the mask, only the new inputs were passed -> no need to do anything
                if mask_length == input_ids.shape[1]:
                    # inputs will be sliced as `input_ids[:, -next_sequence_length :]` in `prepare_inputs_for_generation`
                    next_sequence_length = input_ids.shape[1] - past_length

        # Usual prefill
        if generation_config.prefill_chunk_size is None:
            model_inputs = self.prepare_inputs_for_generation(
                input_ids,
                next_sequence_length=next_sequence_length,
                is_first_iteration=is_first_iteration,
                **model_kwargs,
            )
            return self(**model_inputs, return_dict=True)

        # Chunked prefill (for very large contexts)
        else:
            # Even if we are not compiling the forward, flex is always compiled when used. With chunked prefill, we may
            # end up needing just a bit more graphs than the default (which is 8). Doing this avoids very cryptic warnings
            getattr(torch, "_dynamo").config.cache_size_limit = 64

            chunk_size = generation_config.prefill_chunk_size
            input_chunks = torch.split(input_ids, chunk_size, dim=-1)

            if "past_key_values" not in model_kwargs:
                raise ValueError("Cannot use prefill chunking without a cache")

            model_forward = (
                self.get_compiled_call(generation_config.compile_config)
                if self._valid_auto_compile_criteria(model_kwargs, generation_config)
                else self.__call__
            )

            attention_mask = model_kwargs.pop("attention_mask", None)
            position_ids = model_kwargs.pop("position_ids", None)
            past_length = 0
            for input_chunk in input_chunks:
                current_length = past_length + input_chunk.shape[-1]
                if attention_mask is not None:
                    model_kwargs["attention_mask"] = attention_mask[:, :current_length]
                if position_ids is not None:
                    # Always slice on `seq-length` (last dim)
                    model_kwargs["position_ids"] = position_ids[..., past_length:current_length]
                model_inputs = self.prepare_inputs_for_generation(input_chunk, **model_kwargs)

                outputs = model_forward(**model_inputs, return_dict=True)

                model_kwargs["past_key_values"] = outputs.past_key_values
                past_length = current_length

            # Recreate the kwargs based on the full length
            model_kwargs["attention_mask"] = attention_mask
            model_kwargs["position_ids"] = position_ids

            # Latest outputs contain next token logits
            return outputs''',
    "fixed": r'''def _prefill(
        self: "GenerativePreTrainedModel",
        input_ids: torch.LongTensor,
        generation_config: GenerationConfig,
        model_kwargs: dict,
        is_first_iteration: bool = True,
    ):
        """
        Perform the prefill stage of generation.

        Note that usually, the prefill stage is always the first iteration of a new input batch, and thus multimodal inputs etc
        should be treated as if it's the first iteration. However, for assisted decoding, assistants call `generate`
        several time in a row for a same batch of inputs, so we need to pass `is_first_iteration` here for such cases.
        """
        # When restarting from previous cache, the `input_ids` are either the FULL sequence, including previous inputs,
        # or only the new tokens but in this case the attention_mask still contains the FULL sequence (because otherwise we may
        # lose some early padding tokens information). So slice inputs according to that if needed
        # When restarting from `inputs_embeds`, it's always the FULL sequence, and we always need to slice
        next_sequence_length = None
        inputs_embeds = model_kwargs.get("inputs_embeds")
        cache = model_kwargs.get("past_key_values")
        use_inputs_embeds = False
        if not self.config.is_encoder_decoder and inputs_embeds is not None and is_first_iteration:
            use_inputs_embeds = True
        if cache is not None:
            past_length = cache.get_seq_length()
            # It will be sliced as inputs_embeds = inputs_embeds[:, -next_sequence_length:, :] in `prepare_inputs_for_generation`
            if use_inputs_embeds:
                next_sequence_length = model_kwargs["inputs_embeds"].shape[1] - past_length
            else:
                attention_mask_key = "decoder_attention_mask" if self.config.is_encoder_decoder else "attention_mask"
                attention_mask = model_kwargs.get(attention_mask_key)
                mask_length = (
                    attention_mask.shape[1]
                    if attention_mask is not None
                    else getattr(generation_config, "_mask_length", -1)
                )
                # In this case we need to slice - if it's smaller than the mask, only the new inputs were passed -> no need to do anything
                if mask_length == input_ids.shape[1]:
                    # inputs will be sliced as `input_ids[:, -next_sequence_length :]` in `prepare_inputs_for_generation`
                    next_sequence_length = input_ids.shape[1] - past_length

        # Usual prefill
        if generation_config.prefill_chunk_size is None:
            model_inputs = self.prepare_inputs_for_generation(
                input_ids,
                next_sequence_length=next_sequence_length,
                is_first_iteration=is_first_iteration,
                **model_kwargs,
            )
            return self(**model_inputs, return_dict=True)

        # Chunked prefill (for very large contexts)
        else:
            if cache is None:
                raise ValueError("Cannot use prefill chunking without a cache")

            # Even if we are not compiling the forward, flex is always compiled when used. With chunked prefill, we may
            # end up needing just a bit more graphs than the default (which is 8). Doing this avoids very cryptic warnings
            getattr(torch, "_dynamo").config.cache_size_limit = 64

            chunk_size = generation_config.prefill_chunk_size
            # In case we are restarting from non-empty Cache and the input_ids also contain the old ones, we need to slice
            next_sequence_length = 0 if next_sequence_length is None else next_sequence_length
            input_chunks = torch.split(input_ids[:, -next_sequence_length:], chunk_size, dim=-1)

            model_forward = (
                self.get_compiled_call(generation_config.compile_config)
                if self._valid_auto_compile_criteria(model_kwargs, generation_config)
                else self.__call__
            )

            attention_mask = model_kwargs.pop("attention_mask", None)
            position_ids = model_kwargs.pop("position_ids", None)
            past_length = cache.get_seq_length()
            for input_chunk in input_chunks:
                current_length = past_length + input_chunk.shape[-1]
                if attention_mask is not None:
                    model_kwargs["attention_mask"] = attention_mask[:, :current_length]
                if position_ids is not None:
                    # Always slice on `seq-length` (last dim)
                    model_kwargs["position_ids"] = position_ids[..., past_length:current_length]
                model_inputs = self.prepare_inputs_for_generation(input_chunk, **model_kwargs)

                outputs = model_forward(**model_inputs, return_dict=True)

                model_kwargs["past_key_values"] = outputs.past_key_values
                past_length = current_length

            # Recreate the kwargs based on the full length
            model_kwargs["attention_mask"] = attention_mask
            model_kwargs["position_ids"] = position_ids

            # Latest outputs contain next token logits
            return outputs''',
}


def extract_prefill(source):
    tree = ast.parse(source)
    mixin = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "GenerationMixin")
    method = next(n for n in mixin.body if isinstance(n, ast.FunctionDef) and n.name == "_prefill")
    return ast.get_source_segment(source, method)


def compile_prefill(source):
    """Only an already hash-verified, pinned upstream method reaches this path."""
    namespace = {"torch": torch}
    exec(compile("from __future__ import annotations\n" + source, "<pinned-prefix-prefill>", "exec"), namespace)
    return namespace["_prefill"]


@contextlib.contextmanager
def prefill_override(model, implementation):
    """Restore the method, RNG and upstream's Dynamo configuration mutation."""
    if implementation not in {"current", "buggy", "fixed"}:
        raise ValueError("Unknown prefill implementation")
    previous = model.__dict__.get("_prefill")
    had_override = "_prefill" in model.__dict__
    cpu_rng = torch.get_rng_state()
    device = next(model.parameters()).device
    mps_rng = torch.mps.get_rng_state() if device.type == "mps" else None
    old_cache_limit = torch._dynamo.config.cache_size_limit
    try:
        if implementation != "current":
            model._prefill = MethodType(compile_prefill(UPSTREAM_METHODS[implementation]), model)
        yield
    finally:
        if had_override:
            model._prefill = previous
        elif "_prefill" in model.__dict__:
            del model._prefill
        torch.set_rng_state(cpu_rng)
        if mps_rng is not None:
            torch.mps.set_rng_state(mps_rng)
        torch._dynamo.config.cache_size_limit = old_cache_limit


class ForwardMeter:
    """Count prefix building, references, interventions and replay."""

    def __init__(self, model):
        self.model, self.events = model, []
        self.device = next(model.parameters()).device
        self.phase = "unspecified"

    def sync(self):
        if self.device.type == "mps":
            torch.mps.synchronize()

    def __enter__(self):
        def before(module, args, kwargs):
            self.sync()
            tokens = kwargs.get("input_ids", args[0] if args else None)
            self.events.append({"input_tokens": int(tokens.numel()), "input_shape": list(tokens.shape), "phase": self.phase,
                                "started": time.perf_counter()})

        def after(module, args, kwargs, output):
            self.sync()
            event = self.events[-1]
            event["forward_seconds"] = time.perf_counter() - event.pop("started")
            event["completed"] = output is not None

        self.handles = [self.model.register_forward_pre_hook(before, with_kwargs=True),
                        self.model.register_forward_hook(after, with_kwargs=True, always_call=True)]
        return self

    def __exit__(self, *args):
        for handle in self.handles:
            handle.remove()

    def costs(self, start=0):
        events = self.events[start:]
        def summary(selected):
            return {"forward_calls": len(selected), "input_tokens": sum(e["input_tokens"] for e in selected),
                    "forward_seconds": sum(e.get("forward_seconds", 0) for e in selected)}
        return {**summary(events),
                "by_phase": {phase: summary([e for e in events if e["phase"] == phase])
                             for phase in sorted({e["phase"] for e in events})}}


def compare_logits(actual, expected, *, atol, rtol):
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape:
        raise ValueError("Logit shapes differ")
    finite = bool(np.isfinite(actual).all() and np.isfinite(expected).all())
    error = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    return {"within_tolerance": finite and bool(np.allclose(actual, expected, atol=atol, rtol=rtol)),
            "finite": finite, "max_abs_error": float(error.max()) if finite else None,
            "mean_abs_error": float(error.mean()) if finite else None,
            "argmax_disagreements": int(np.count_nonzero(actual.argmax(-1) != expected.argmax(-1)))}


def _validate_schedule(prompt, prefix, chunk, teacher, size):
    if any(type(v) is not int or v <= 0 for v in (prompt, prefix, chunk, teacher)):
        raise ValueError("Schedule lengths must be positive integers")
    if prefix >= prompt or prompt + teacher > size:
        raise ValueError("Prefix must be shorter than prompt; prose must include teacher tokens")


def evaluate_arm(model, tokens, *, prompt, prefix, chunk, teacher, implementation,
                 reuse, chunked, input_form="full", meter=None):
    """Repeated independent teacher-forced queries, not self-generated decoding."""
    _validate_schedule(prompt, prefix, chunk, teacher, tokens.shape[-1])
    if tokens.ndim != 2 or tokens.shape[0] != 1 or input_form not in {"full", "suffix"}:
        raise ValueError("Expected a single token sequence and full/suffix input form")
    logits, cache_lengths = [], []
    config = copy.deepcopy(model.generation_config)
    config.prefill_chunk_size = chunk if chunked else None
    config.disable_compile = True
    device = next(model.parameters()).device
    tokens = tokens.to(device)
    with torch.inference_mode(), prefill_override(model, implementation):
        for step in range(teacher):
            length = prompt + step
            cache = DynamicCache(config=model.config)
            if reuse:
                if meter is not None:
                    meter.phase = "prefix_build"
                model(input_ids=tokens[:, :prefix], attention_mask=torch.ones_like(tokens[:, :prefix]),
                      position_ids=torch.arange(prefix, device=device)[None], past_key_values=cache,
                      use_cache=True, logits_to_keep=1)
            current = tokens[:, :length]
            inputs = current[:, prefix:] if reuse and input_form == "suffix" else current
            kwargs = {"attention_mask": torch.ones_like(current),
                      "position_ids": torch.arange(length, device=device)[None],
                      "past_key_values": cache, "use_cache": True, "logits_to_keep": 1}
            if meter is not None:
                meter.phase = "continuation_prefill"
            output = model._prefill(inputs, config, kwargs)
            logits.append(output.logits[:, -1].detach().float().cpu())
            cache_lengths.append(int(output.past_key_values.get_seq_length()))
    return torch.cat(logits).numpy(), cache_lengths


def uncached_reference(model, tokens, prompt, teacher):
    """Independent causal full-prefix forward; no generation/cache utilities."""
    device = next(model.parameters()).device
    inputs = tokens[:, :prompt + teacher - 1].to(device)
    with torch.inference_mode():
        output = model(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                       position_ids=torch.arange(inputs.shape[-1], device=device)[None],
                       use_cache=False)
    return output.logits[0, prompt - 1:prompt + teacher - 1].detach().float().cpu().numpy()


def _artifact_specs(config):
    model = config["model"]
    for item in model["files"]:
        yield "model/" + item["name"], {
            **item, "url": f"https://huggingface.co/{model['repo']}/resolve/{model['revision']}/{item['name']}"}
    for role, item in config["sources"].items():
        yield "sources/" + role + ".py", item


def prepare(config_path, directory):
    config, directory = read_json(config_path), Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    if manifest_path.exists() and read_json(manifest_path)["config"] != config:
        raise ValueError("Use a new directory for a different frozen configuration")
    receipts = []
    for relative, spec in _artifact_specs(config):
        receipt = download(spec["url"], directory / relative, spec["sha256"])
        if receipt["bytes"] != spec["bytes"]:
            raise ValueError("Artifact size differs from its pinned size")
        receipts.append({**receipt, "relative_file": relative})
    for role, spec in config["sources"].items():
        source = extract_prefill((directory / "sources" / (role + ".py")).read_text())
        if hashlib.sha256(source.encode()).hexdigest() != spec["method_sha256"] or source != UPSTREAM_METHODS[role]:
            raise ValueError("Pinned historical method differs from embedded source")
    manifest = {"config": config, "config_sha256": digest(config_path), "acquisition": receipts,
                "external_compute_usd": 0,
                "interpretation": "Exact historical methods ported to the current runtime; not the historical environment."}
    write_json(manifest_path, manifest)
    return manifest


def run(directory, output, *, device="cpu"):
    directory, output = Path(directory), Path(output)
    logits_path = output.with_suffix(".logits.npz")
    if output.exists() or logits_path.exists():
        raise FileExistsError("Preserve previous results; use new output paths")
    if device not in {"cpu", "mps"}:
        raise ValueError("This local case supports CPU or MPS")
    manifest = read_json(directory / "manifest.json")
    config = manifest["config"]
    for relative, spec in _artifact_specs(config):
        path = directory / relative
        if path.stat().st_size != spec["bytes"] or digest(path) != spec["sha256"]:
            raise ValueError("Prepared artifact changed: " + relative)
    for role, spec in config["sources"].items():
        if hashlib.sha256(UPSTREAM_METHODS[role].encode()).hexdigest() != spec["method_sha256"]:
            raise ValueError("Historical method changed after acquisition")
    report = {"case_id": config["case_id"], "manifest": manifest, "environment": environment(),
              "source_sha256": source_hashes(), "device": device, "dtype": "float32", "attention": "eager",
              "cpu_threads": torch.get_num_threads(), "cpu_interop_threads": torch.get_num_interop_threads(),
              "phase": "protocol_frozen", "interpretation": manifest["interpretation"],
              "selection": "Fixed conventional contrast panel; no policy, training, or adaptive method selection.",
              "contract": config["contract"], "records": []}
    write_json(output, report)
    started = time.monotonic()
    torch.manual_seed(config["execution"]["seed"])
    load_start = time.monotonic()
    try:
        tokenizer = AutoTokenizer.from_pretrained(directory / "model", local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(directory / "model", local_files_only=True,
                                                   dtype=torch.float32, attn_implementation="eager").to(device).eval()
    except Exception as error:
        report.update(phase="load_failed", error=f"{type(error).__name__}: {error}",
                      load_seconds=time.monotonic() - load_start, wall_seconds=time.monotonic() - started)
        write_json(output, report)
        raise
    report["load_seconds"] = time.monotonic() - load_start
    report["parameter_count"] = sum(parameter.numel() for parameter in model.parameters())
    weights_before = tensor_digest(model.state_dict())
    raw = {}
    try:
        with ForwardMeter(model) as meter:
            for example in config["examples"]:
                report["active_example"] = example["id"]
                tokens = tokenizer(example["text"], add_special_tokens=False, return_tensors="pt")["input_ids"]
                schedule = {key: example[key] for key in ("prompt", "prefix", "chunk", "teacher")}
                _validate_schedule(**schedule, size=tokens.shape[-1])
                if example["prompt"] + example["prefix"] + example["teacher"] >= model.config.n_positions:
                    raise ValueError("The corrupted sequence could exceed the pretrained position limit")
                record = {"id": example["id"], "split": example["split"], "schedule": schedule,
                          "token_ids": tokens[0, :example["prompt"] + example["teacher"]].tolist(), "arms": {}}
                report["records"].append(record)
                checkpoint = len(meter.events)
                meter.phase = "uncached_reference"
                reference = uncached_reference(model, tokens, example["prompt"], example["teacher"])
                record["reference_costs"] = meter.costs(checkpoint)
                raw[example["id"] + "/reference"] = reference
                expected_lengths = list(range(example["prompt"], example["prompt"] + example["teacher"]))
                for implementation in ("buggy", "fixed", "current"):
                    for reuse in (False, True):
                        for chunked in (False, True):
                            name = f"{implementation}_{'reuse' if reuse else 'fresh'}_{'chunk' if chunked else 'whole'}"
                            report["active_arm"] = name
                            checkpoint, arm_start = len(meter.events), time.monotonic()
                            values, lengths = evaluate_arm(model, tokens, **schedule, implementation=implementation,
                                                           reuse=reuse, chunked=chunked, meter=meter)
                            raw[example["id"] + "/" + name] = values
                            expected_work = sum(length + (example["prefix"] if implementation == "buggy" and reuse and chunked else 0)
                                                for length in expected_lengths)
                            arm = {**compare_logits(values, reference, **config["contract"]["tolerance"]),
                                   "cache_lengths": lengths, "expected_cache_lengths": expected_lengths,
                                   "cache_length_correct": lengths == expected_lengths,
                                   "costs": meter.costs(checkpoint), "wall_seconds": time.monotonic() - arm_start,
                                   "predicted_input_tokens": expected_work,
                                   "canonical_input_tokens": sum(expected_lengths)}
                            arm["extra_input_tokens"] = arm["costs"]["input_tokens"] - arm["canonical_input_tokens"]
                            arm["recorded_cost_matches_prediction"] = arm["costs"]["input_tokens"] == expected_work
                            arm["verified_correct"] = arm["within_tolerance"] and arm["cache_length_correct"]
                            if not arm["recorded_cost_matches_prediction"]:
                                raise AssertionError("Unexpected target token accounting")
                            record["arms"][name] = arm
                record["fixed_matches_current"] = all(
                    compare_logits(raw[example["id"] + f"/fixed_{state}_{chunking}"],
                                   raw[example["id"] + f"/current_{state}_{chunking}"],
                                   **config["contract"]["tolerance"])["within_tolerance"]
                    for state in ("fresh", "reuse") for chunking in ("whole", "chunk"))
                for implementation in ("buggy", "fixed", "current"):
                    name = f"{implementation}_reuse_chunk_suffix"
                    report["active_arm"] = name
                    checkpoint, arm_start = len(meter.events), time.monotonic()
                    values, lengths = evaluate_arm(model, tokens, **schedule, implementation=implementation,
                                                   reuse=True, chunked=True, input_form="suffix", meter=meter)
                    raw[example["id"] + "/" + name] = values
                    costs = meter.costs(checkpoint)
                    if costs["input_tokens"] != sum(expected_lengths):
                        raise AssertionError("Unexpected suffix-only token accounting")
                    record["arms"][name] = {
                        **compare_logits(values, reference, **config["contract"]["tolerance"]),
                        "cache_lengths": lengths, "expected_cache_lengths": expected_lengths,
                        "cache_length_correct": lengths == expected_lengths, "costs": costs,
                        "predicted_input_tokens": sum(expected_lengths), "canonical_input_tokens": sum(expected_lengths),
                        "extra_input_tokens": costs["input_tokens"] - sum(expected_lengths),
                        "recorded_cost_matches_prediction": True,
                        "wall_seconds": time.monotonic() - arm_start}
                    arm = record["arms"][name]
                    arm["verified_correct"] = arm["within_tolerance"] and arm["cache_length_correct"]
                record["fixed_matches_current"] &= compare_logits(
                    raw[example["id"] + "/fixed_reuse_chunk_suffix"],
                    raw[example["id"] + "/current_reuse_chunk_suffix"],
                    **config["contract"]["tolerance"])["within_tolerance"]
                checkpoint = len(meter.events)
                meter.phase = "reset_reference"
                after = uncached_reference(model, tokens, example["prompt"], example["teacher"])
                raw[example["id"] + "/reference_after"] = after
                record["reset_reference"] = compare_logits(after, reference, **config["contract"]["tolerance"])
                record["reset_costs"] = meter.costs(checkpoint)
                record["remedies"] = {"targeted_fix": "fixed_reuse_chunk", "disable_chunk": "buggy_reuse_whole",
                                      "rebuild_without_prefix_reuse": "buggy_fresh_chunk",
                                      "naive_suffix_only": "buggy_reuse_chunk_suffix"}
                record["healthy_controls_valid"] = record["fixed_matches_current"] and all(
                    arm["verified_correct"] for name, arm in record["arms"].items()
                    if name.startswith(("fixed_", "current_")))
                record["failure_reproduced"] = not record["arms"]["buggy_reuse_chunk"]["verified_correct"]
                record["verified_remedies"] = {
                    name: record["failure_reproduced"] and record["healthy_controls_valid"]
                          and record["reset_reference"]["within_tolerance"]
                          and record["arms"][arm_name]["verified_correct"]
                    for name, arm_name in record["remedies"].items()}
                report.update(phase="running", total_costs=meter.costs())
                write_json(output, report)
                print(example["id"], "prefix panel complete", flush=True)
            report["forward_trace"] = meter.events
            report["total_costs"] = meter.costs()
        report["weights_unchanged"] = tensor_digest(model.state_dict()) == weights_before
        report["method_restored"] = "_prefill" not in model.__dict__
        if not report["weights_unchanged"] or not report["method_restored"]:
            raise AssertionError("Target state was not restored")
        if any(not r["healthy_controls_valid"] or not r["reset_reference"]["within_tolerance"] for r in report["records"]):
            raise AssertionError("Independent healthy-control oracle or reset mismatch")
        report["phase"] = "complete"
        report.pop("active_example", None)
        report.pop("active_arm", None)
    except Exception as error:
        report.update(phase="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        if "meter" in locals():
            report["forward_trace"] = meter.events
            report["total_costs"] = meter.costs()
        np.savez_compressed(logits_path, **raw)
        report.update(logits_file=str(logits_path), logits_sha256=digest(logits_path),
                      wall_seconds=time.monotonic() - started)
        write_json(output, report)
    return report
