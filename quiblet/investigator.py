"""Bounded, offline MLX program generation, separate from target execution.

The parent uses only the standard library; MLX runs in an isolated subprocess.
Raw tokens, truncations and failures survive independently of code extraction.
"""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import re
import subprocess
import threading
import time
from functools import lru_cache
from pathlib import Path

from .cases import atomic_json as write, digest as sha, read_json as read


def actual_sampling_seed(seed, sampling_seed=None):
    """Keep the declared episode identity separate from each turn's RNG stream."""
    if sampling_seed is None:
        return seed  # Historical requests used the declared episode seed directly.
    if type(sampling_seed) is not int or not 0 <= sampling_seed < 2**32:
        raise ValueError("sampling_seed must be a nonnegative 32-bit integer")
    return sampling_seed


def extract_native_response(raw, finish_reason, enable_thinking=True, *, reasoning_format=None):
    """Split the publisher's implicit or explicit reasoning boundary from executable calls."""
    if finish_reason != "stop" or type(enable_thinking) is not bool or reasoning_format is not None:
        raise ValueError("Bonsai requires a complete native turn before executing tools")
    thinking, offset, content, reasoning = enable_thinking, 0, [], []
    for marker in re.finditer(r"<think>|</think>|<tool_call>", raw):
        (reasoning if thinking else content).append(raw[offset : marker.start()])
        value = marker.group()
        if value == "<tool_call>":
            content.append(raw[marker.start() :])
            break
        if value == "<think>" and not thinking:
            thinking = True
        elif value == "</think>" and thinking:
            thinking = False
        else:
            (reasoning if thinking else content).append(value)
        offset = marker.end()
    else:
        if thinking:
            raise ValueError("Missing completed Qwen reasoning or native tool transition")
        content.append(raw[offset:])
    final = re.sub(r"(?:<\|im_end\|>|<\|endoftext\|>)\s*$", "", "".join(content)).strip()
    return final, "".join(reasoning)


class ExactRepetitionDetector:
    """Streaming exact periodic suffix evidence, independent of output length caps.

    For each period p, runs[p] counts consecutive matches to the token p positions
    earlier. Thus runs[p] + p is the length of the current periodic suffix. Only
    whole copies count; the smallest eligible period is reported deterministically.
    """

    def __init__(self, thresholds, started_unix_seconds=None):
        fields = {"min_copies", "min_repeated_tokens", "max_period_tokens"}
        if (
            not isinstance(thresholds, dict)
            or set(thresholds) != fields
            or any(type(value) is not int or value <= 0 for value in thresholds.values())
            or thresholds["min_copies"] < 2
        ):
            raise ValueError("Invalid exact repetition evidence thresholds")
        self.thresholds = dict(thresholds)
        self.tokens, self.seconds = [], []
        self.runs = [0] * (thresholds["max_period_tokens"] + 1)
        self.started_unix_seconds = started_unix_seconds

    def append(self, token, seconds):
        if type(token) is not int or token < 0 or not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Invalid generated token or timestamp")
        self.tokens.append(token)
        self.seconds.append(seconds)
        count = len(self.tokens)
        for period in range(1, min(count - 1, len(self.runs) - 1) + 1):
            self.runs[period] = self.runs[period] + 1 if token == self.tokens[-1 - period] else 0
            copies = self.runs[period] // period + 1
            repeated = copies * period
            if copies >= self.thresholds["min_copies"] and repeated >= self.thresholds["min_repeated_tokens"]:
                start = count - repeated
                result = {
                    "period_tokens": period,
                    "copies": copies,
                    "repeated_tokens": repeated,
                    "start_token": start,
                    "end_token_exclusive": count,
                    "pattern_token_ids": self.tokens[start : start + period],
                    "start_seconds": self.seconds[start],
                    "detected_seconds": seconds,
                    "thresholds": self.thresholds,
                    "interpretation": "Exact repeated-suffix evidence; not an output or time quota.",
                }
                if self.started_unix_seconds is not None:
                    result.update(
                        start_unix_seconds=self.started_unix_seconds + self.seconds[start],
                        detected_unix_seconds=self.started_unix_seconds + seconds,
                    )
                return result
        return None


def validate_reasoning_format(config, kind):
    if kind != "qwen" or config.get("reasoning_format") is not None:
        raise ValueError("Expected the native Bonsai reasoning format")


def validate_prompt_prefix(rendered, enable_thinking):
    if type(enable_thinking) is not bool:
        raise ValueError("Thinking mode must be a boolean")
    suffix = (
        "<|im_start|>assistant\n<think>\n"
        if enable_thinking
        else "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    if not rendered.endswith(suffix):
        raise ValueError("Rendered prompt differs from the declared continuation mode")


BONSAI_DIRECTORY = Path(__file__).resolve().parents[1] / "data/cache/investigators/bonsai-2.5-27b-mlx"
BONSAI = {
    "repository": "prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit",
    "revision": "aa432fd0e17612f6684e728d4d3c42b6656bcabb",
}
BONSAI_FILES = {
    "LICENSE": "69849221bfb90053de2134ef5e6d540287b4b98062326492f1f96f5da685524b",
    "NOTICE.txt": "de0e0c48fb6f691a31e74f338e3ccf93f9ecdfe2866ab769c4bf8b79a7636a30",
    "config.json": "238de7c512cc56a733421e3fd011d88f8260739e3d00e32c5d65b7943cc9f837",
    "generation_config.json": "2a9c067fc2d6a652e174ffee36afede3a6c66261a88e4ac9baba476cee1d377e",
    "chat_template.jinja": "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041",
    "model.safetensors": "b7b1cbfa351fca7039d0c9d5ac20e5ba3d69ec03c8a0d236a16e0c7f45b7cdd1",
    "tokenizer.json": "87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4",
    "tokenizer_config.json": "b11349aafa7cdc6a320767cf7ceb29ed82f7eda5d65e8e0819e76f0ce947bf27",
}


def _file_version(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=64)
def _immutable_digest(path, version):
    digest = sha(path)
    if _file_version(path) != version:
        raise ValueError("File changed during verification")
    return digest


def immutable_digest(path):
    """Cache only large read-only files for this process. Audits still hash all bytes."""
    version = _file_version(path)
    if version[2] < 16 * 1024**2:
        return sha(path)
    return _immutable_digest(path, version)


def _check_pack_contents(directory):
    allowed = BONSAI_FILES.keys() | {".cache", ".download.lock", ".DS_Store", "quiblet-manifest.json"}
    unknown = {p.name for p in directory.iterdir()} - allowed
    if unknown:
        raise ValueError(f"Unexpected files in model directory: {', '.join(sorted(unknown))}")


def _pinned_manifest(directory):
    """Derive one reproducible policy identity from the pinned text inputs."""
    _check_pack_contents(directory)
    files = []
    for name, checksum in sorted(BONSAI_FILES.items()):
        path = directory / name
        if path.is_symlink() or not path.is_file() or immutable_digest(path) != checksum:
            raise ValueError("Model artifact changed or missing: " + name)
        files.append({"path": name, "bytes": path.stat().st_size, "sha256": checksum})
    return {**BONSAI, "files": files}


def _require_revision(model):
    if any(model.get(key) != value for key, value in BONSAI.items()):
        raise ValueError(f"Expected {BONSAI['repository']} at {BONSAI['revision']}")


def verify_model(directory, expected):
    _require_revision(expected)
    directory = Path(directory).resolve()
    path = directory / "quiblet-manifest.json"
    if path.is_symlink():
        raise ValueError("Expected a local model manifest")
    manifest = read(path)
    _require_revision(manifest)
    if manifest != _pinned_manifest(directory):
        raise ValueError("Model manifest differs from the pinned text checkpoint")
    return manifest


def download_model(directory):
    """Acquire pinned language-model inputs. A receipt is published only after checking every file."""
    from filelock import FileLock
    from huggingface_hub import snapshot_download

    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(directory / ".download.lock"):
        manifest_path = directory / "quiblet-manifest.json"
        if manifest_path.exists() or manifest_path.is_symlink():
            return verify_model(directory, BONSAI)
        _check_pack_contents(directory)
        if not all((directory / name).is_file() for name in BONSAI_FILES):
            snapshot_download(
                BONSAI["repository"],
                revision=BONSAI["revision"],
                allow_patterns=list(BONSAI_FILES),
                local_dir=directory,
            )
        manifest = _pinned_manifest(directory)
        write(manifest_path, manifest)
        return manifest


def prepare_messages(config_path, messages, output, *, tools=None):
    """Freeze the exact supplied conversation; no rewriting or history removal.

    messages_sha256 hashes canonical UTF-8 JSON (sorted object keys, no extra
    whitespace). Message order, content strings and any extra metadata survive.
    """
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if (
        not isinstance(messages, list)
        or not messages
        or any(
            not isinstance(message, dict)
            or message.get("role") not in ("system", "user", "assistant", "tool")
            or not isinstance(message.get("content"), str)
            for message in messages
        )
    ):
        raise ValueError("Expected a nonempty conversation with textual messages")
    encoded = json.dumps(
        messages, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    protocol = {
        "config": read(config_path),
        "messages": messages,
        "config_sha256": sha(config_path),
        "generator_sha256": sha(__file__),
        "messages_sha256": hashlib.sha256(encoded).hexdigest(),
    }
    if not isinstance(tools, list) or not tools:
        raise ValueError("Native workspace protocol requires frozen tool schemas")
    protocol["tools"] = tools
    protocol["tools_sha256"] = hashlib.sha256(
        json.dumps(tools, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    write(output, protocol)


def template_options(protocol, kind):
    """Supply the checkpoint's native tools branch without changing old prompts."""
    config = protocol["config"]
    validate_reasoning_format(config, kind)
    options = {"add_generation_prompt": True, "enable_thinking": config["enable_thinking"], "tokenize": True}
    if "reasoning_effort" in config:
        if (
            config.get("models", {}).get(kind, {}).get("loader") != "bonsai_text"
            or not config["enable_thinking"]
            or config["reasoning_effort"] not in ("medium", "xhigh")
        ):
            raise ValueError("Unsupported Bonsai thinking mode")
        options["reasoning_effort"] = config["reasoning_effort"]
    if config.get("action_protocol") != "qwen3_coder" or config.get("response_mode") != "workspace":
        raise ValueError("Bonsai requires its native workspace tool protocol")
    schemas = protocol.get("tools")
    if not isinstance(schemas, list) or not schemas:
        raise ValueError("Missing native tool schemas")
    checksum = hashlib.sha256(
        json.dumps(
            schemas, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()
    if checksum != protocol.get("tools_sha256"):
        raise ValueError("Native tool schemas changed")
    options["tools"] = schemas
    return options


def generation_allowance(config, model_config, prompt_length):
    """Share the effective context between the actual prompt and generation."""
    if config.get("generation_policy") != "native_context":
        raise ValueError("The investigator requires the target device's native context settings")
    context = model_config.get("text_config", model_config)["max_position_embeddings"]
    if type(context) is not int or context <= prompt_length:
        raise ValueError("Prompt exhausts the model's native context")
    limit = config.get("device_context_tokens", context)
    if type(limit) is not int or not prompt_length < limit <= context:
        raise ValueError("Invalid device context or prompt exceeds available room")
    return limit - prompt_length, limit


def long_turn_cache_options(config):
    if "quantized_kv_start" not in config:
        return {}
    start = config["quantized_kv_start"]
    prompt_limit = config.get("team", {}).get("max_prompt_tokens")
    total_limit = config.get("device_context_tokens")
    if (
        type(start) is not int
        or type(prompt_limit) is not int
        or type(total_limit) is not int
        or config.get("models", {}).get("qwen", {}).get("loader") != "bonsai_text"
        or config.get("generation_policy") != "native_context"
        or config.get("record_logprobs")
        or not 0 < prompt_limit < start < total_limit
    ):
        raise ValueError(
            "Long-turn KV compression requires a native-precision Bonsai prompt and room to decode"
        )
    return {"kv_bits": 8, "kv_group_size": 64, "quantized_kv_start": start}


def memory_boundary(generation):
    if generation.get("supervision"):
        return False
    if generation.get("status") == "error":
        return "kIOGPUCommandBufferCallbackErrorOutOfMemory" in generation.get("error", "")
    return (
        generation.get("finish_reason") == "length"
        and generation.get("termination_detail") == "device_context_exhausted"
    )


def memory_feedback(folder, generation):
    # The investigator's own draft can preserve its immediate intent. This
    # excerpt is feedback only and never goes through the tool parser.
    tail = ""
    if generation.get("raw_sha256"):
        path = folder / "raw-response.txt"
        if sha(path) != generation["raw_sha256"]:
            raise ValueError("Incomplete generation changed before memory recovery")
        tail = path.read_text()[-1200:]
    return {
        "memory_boundary": True,
        "unexecuted_draft_tail": tail,
        "next": "Your turn reached a device memory boundary. Your files and earlier results are saved. "
        "Use one complete tool call for the next runnable step or save a short working note.",
    }


def _validate_learning(learning, manifest_sha):
    """Keep the reported policy and the weights that will actually run in sync."""
    policy = learning["policy"]
    if policy["base"] != manifest_sha:
        raise ValueError("Adapter belongs to a different base model")
    if type(learning["capture"]) is not bool:
        raise ValueError("Expected a boolean capture flag")
    if policy["adapter"] is None:
        if policy["sha256"] != manifest_sha or "query_rank" in policy:
            raise ValueError("A trained policy requires an adapter")
    elif not isinstance(policy["adapter"], str) or not policy["adapter"]:
        raise ValueError("Expected an adapter path")
    if "query_rank" in policy and learning["capture"]:
        raise ValueError("Query policies require pre-attention capture and cannot supply RL samples")


def worker(request_path):
    """Called only in the isolated MLX interpreter, with offline environment."""
    request = read(request_path)
    out = Path(request_path).parent
    # Refuse archived requests before writing anything. The parent verifies
    # the large immutable files on both sides of this worker's lifetime.
    protocol = request["protocol"]
    _require_revision(protocol["config"]["models"][request["kind"]])
    _require_revision(request["model_manifest"])
    manifest_path = Path(request["model_directory"]) / "quiblet-manifest.json"
    if (
        sha(__file__) != request["generator_sha256"]
        or protocol["generator_sha256"] != request["generator_sha256"]
        or sha(manifest_path) != request["model_manifest_sha256"]
        or read(manifest_path) != request["model_manifest"]
    ):
        raise ValueError("Stale generator or model manifest in worker request")
    learning = request.get("learning")
    if learning is not None:
        _validate_learning(learning, request["model_manifest_sha256"])
    started = time.monotonic()
    result = {
        "status": "started",
        "phase": "initializing",
        "paid_usd": 0,
        "started_unix_seconds": time.time(),
        "kind": request["kind"],
        "seed": request["seed"],
        "sampling_seed": request.get("sampling_seed", request["seed"]),
        "generator_sha256": sha(__file__),
        "request_sha256": sha(request_path),
    }
    token_ids, tokenizer, generation_start, checkpoint = [], None, None, None
    write(out / "generation.json", result)
    try:
        result["sampling_seed"] = actual_sampling_seed(request["seed"], request.get("sampling_seed"))
        import mlx.core as mx
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        config = request["protocol"]["config"]
        response_mode = config["response_mode"]
        if response_mode != "workspace":
            raise ValueError("Unknown response mode")
        detector = (
            ExactRepetitionDetector(config["exact_repetition"]) if "exact_repetition" in config else None
        )
        result.update(
            response_mode=response_mode,
            action_protocol=config.get("action_protocol", "text"),
            reasoning_format=validate_reasoning_format(config, request["kind"]),
            tools_sha256=request["protocol"].get("tools_sha256"),
            generation_policy=config.get("generation_policy", "fixed_budget"),
            exact_repetition=config.get("exact_repetition"),
        )
        if hasattr(mx, "device_info"):
            result["device_info"] = mx.device_info()
        memory_limit = config["mlx_memory_limit_bytes"]
        if memory_limit == "device_recommended":
            memory_limit = result["device_info"]["max_recommended_working_set_size"]
        mx.set_memory_limit(memory_limit)
        result["mlx_memory_limit_bytes"] = memory_limit
        mx.set_cache_limit(config["mlx_cache_limit_bytes"])
        result["mlx_cache_limit_bytes"] = config["mlx_cache_limit_bytes"]
        mx.random.seed(result["sampling_seed"])
        result["phase"] = "loading_model"
        write(out / "generation.json", result)
        load_start = time.monotonic()
        if (
            config["models"][request["kind"]].get("loader") != "bonsai_text"
            or config.get("activation_precision", "native") != "native"
            or config.get("record_logprobs")
        ):
            raise ValueError("Expected frozen Bonsai inference at native precision")
        from .bonsai import load_text

        model, tokenizer = load_text(request["model_directory"])
        recorder = None
        if learning is not None:
            from .learning.adapter import Recorder, attach, load_factors

            policy = learning["policy"]
            params = load_factors(policy, model.args) if policy["adapter"] is not None else None
            tap = attach(model, params)
            if learning["capture"]:
                recorder = Recorder(tap, config["models"][request["kind"]]["sampling"])
            result["learning"] = learning
            # Sampling is independent of model construction and adapter initialization.
            mx.random.seed(result["sampling_seed"])
        result["activation_precision"] = "native"
        result["load_seconds"] = time.monotonic() - load_start
        prompt_ids = tokenizer.apply_chat_template(
            request["protocol"]["messages"], **template_options(request["protocol"], request["kind"])
        )
        max_tokens, context = generation_allowance(
            config, read(Path(request["model_directory"]) / "config.json"), len(prompt_ids)
        )
        result.update(max_output_tokens=max_tokens, max_context_tokens=context)
        write(out / "prompt-tokens.json", prompt_ids)
        rendered = tokenizer.decode(prompt_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        (out / "prompt.txt").write_text(rendered)
        validate_prompt_prefix(rendered, config["enable_thinking"])
        result["prompt_tokens"] = len(prompt_ids)
        long_cache = long_turn_cache_options(config)
        if long_cache:
            if len(prompt_ids) >= long_cache["quantized_kv_start"]:
                raise ValueError("Prompt exceeds native-precision KV checkpoint range")
            result["long_turn_cache"] = long_cache
        result["eos_token_ids"] = sorted(tokenizer.eos_token_ids)
        gen_config_path = Path(request["model_directory"]) / "generation_config.json"
        gen_config = read(gen_config_path) if gen_config_path.exists() else {}
        expected_eos = gen_config.get("eos_token_id", [])
        expected_eos = [expected_eos] if isinstance(expected_eos, int) else expected_eos
        if not set(expected_eos) <= tokenizer.eos_token_ids:
            raise ValueError("Tokenizer omits a declared end-of-turn token")
        suppressed = gen_config.get("suppress_tokens", [])

        def suppress(_tokens, logits):
            return logits.at[..., mx.array(suppressed)].add(float("-inf"))

        model_config = config["models"][request["kind"]]
        sampler = recorder.sample if recorder else make_sampler(**model_config["sampling"])
        generation_prompt, cache_options = prompt_ids, {}
        if request.get("prefix_cache") is not None:
            cache_setup_start = time.monotonic()
            result["phase"] = "preparing_prefix_cache"
            write(out / "generation.json", result)
            from mlx_lm.models import cache as cache_api

            from . import prefix_cache as disk

            cache_request = request["prefix_cache"]
            sources = {
                str(p.relative_to(Path(__file__).parent)): sha(p)
                for p in sorted(Path(__file__).parent.glob("*.py"))
            }
            if sources != cache_request["sources"]:
                raise ValueError("Cache implementation/source changed after request")
            parent = cache_request.get("parent_generation")
            if parent is not None and sha(parent["path"]) != parent["sha256"]:
                raise ValueError("Prior cache generation receipt changed")
            library = Path(cache_api.__file__).resolve().parents[1]
            identity = {
                "version": 1,
                "kind": request["kind"],
                "model_manifest_sha256": request["model_manifest_sha256"],
                "model_artifacts_sha256": disk.fingerprint(request["model_manifest"]),
                "model_directory": request["model_directory"],
                "config_sha256": request["protocol"]["config_sha256"],
                "tools_sha256": request["protocol"]["tools_sha256"],
                "quiblet_sources_sha256": disk.fingerprint(sources),
                "mlx_lm_sources_sha256": disk.fingerprint(
                    {str(p.relative_to(library)): sha(p) for p in sorted(library.rglob("*.py"))}
                ),
                "environment": {
                    name: importlib.metadata.version(name)
                    for name in ("mlx", "mlx-metal", "mlx-lm", "transformers", "tokenizers")
                },
                "device": result.get("device_info"),
                "seed": request["seed"],
            }
            result["prefix_cache"] = {"enabled": True, "status": "initializing"}
            if learning is not None:
                identity["learning_policy"] = learning["policy"]["sha256"]
                identity["adapter_source"] = sha(Path(__file__).parent / "learning/adapter.py")
            write(out / "generation.json", result)
            opening = 0
            if "rebuild_prompt_tokens" in config.get("team", {}):
                protocol = request["protocol"]
                opening_ids = tokenizer.apply_chat_template(
                    protocol["messages"][:2], **template_options(protocol, request["kind"])
                )
                opening = disk.opening_length(opening_ids, prompt_ids, config["prefill_step_size"])
            checkpoint = disk.PrefixCheckpoint(
                cache_request["directory"],
                identity,
                prompt_ids,
                expected_receipt_sha256=cache_request["expected_receipt_sha256"],
                opening_tokens=opening,
                expected_opening_receipt_sha256=cache_request.get("expected_opening_receipt_sha256"),
                prefill_step_size=config["prefill_step_size"],
                factory=lambda: cache_api.make_prompt_cache(model),
                load=cache_api.load_prompt_cache,
                save=cache_api.save_prompt_cache,
                report=lambda: write(out / "generation.json", result),
                stats=result["prefix_cache"],
            )
            result["prefix_cache"] = checkpoint.stats
            result["prefix_cache"]["identity_sha256"] = disk.fingerprint(identity)
            result["prefix_cache"]["directory"] = cache_request["directory"]
            result["prefix_cache"]["setup_seconds_inclusive"] = time.monotonic() - cache_setup_start
            generation_prompt = checkpoint.remaining_tokens
            cache_options = {
                "prompt_cache": checkpoint.cache,
                "prompt_progress_callback": checkpoint.progress,
            }
            result["prompt_tps_scope"] = (
                "uncached suffix only; prompt_tokens and native allowance retain full prompt"
            )
            write(out / "generation.json", result)
        processors = [suppress] if suppressed else []
        if model_config.get("presence_penalty", 0):
            raise ValueError("Pinned Bonsai sampling uses no presence penalty")
        generation_start = time.monotonic()
        result.update(
            phase="generating",
            generation_started_unix_seconds=time.time(),
            prompt_sha256=sha(out / "prompt.txt"),
            prompt_tokens_sha256=sha(out / "prompt-tokens.json"),
        )
        if detector is not None:
            detector.started_unix_seconds = result["generation_started_unix_seconds"]
        write(out / "generation.json", result)
        response = None
        responses = stream_generate(
            model,
            tokenizer,
            generation_prompt,
            max_tokens=max_tokens,
            sampler=sampler,
            prefill_step_size=config["prefill_step_size"],
            logits_processors=processors or None,
            **cache_options,
            **long_cache,
        )
        with (
            (out / "tokens.jsonl").open("w", buffering=1) as stream,
            (out / "partial-response.txt").open("w", buffering=1) as preview,
        ):
            try:
                for response in responses:
                    token_ids.append(int(response.token))
                    if recorder:
                        recorder.accept(int(response.token))
                    elapsed = time.monotonic() - generation_start
                    preview.write(response.text)
                    preview.flush()
                    stream.write(
                        json.dumps(
                            {
                                "token": int(response.token),
                                "seconds": elapsed,
                                "generation_tokens": response.generation_tokens,
                                "finish_reason": response.finish_reason,
                            },
                            allow_nan=False,
                        )
                        + "\n"
                    )
                    evidence = detector.append(int(response.token), elapsed) if detector else None
                    if evidence is not None:
                        result["repetition"] = evidence
                        break
                    if len(token_ids) % 256 == 0:
                        result.update(recorded_generation_tokens=len(token_ids), generation_seconds=elapsed)
                        write(out / "generation.json", result)
                        print(
                            json.dumps(
                                {
                                    "tokens": len(token_ids),
                                    "tokens_per_second": response.generation_tps,
                                    "peak_memory_gb": response.peak_memory,
                                }
                            ),
                            flush=True,
                        )
            finally:
                if hasattr(responses, "close"):
                    responses.close()
        if response is None:
            raise ValueError("Generation produced no responses")
        result.update(
            {
                key: getattr(response, key)
                for key in (
                    "generation_tokens",
                    "prompt_tps",
                    "generation_tps",
                    "peak_memory",
                    "finish_reason",
                )
            }
        )
        result["generation_seconds"] = time.monotonic() - generation_start
        if "repetition" in result:
            result.update(finish_reason="repetition", termination_detail="exact_repeated_token_suffix")
        elif response.finish_reason == "length" and config.get("generation_policy") == "native_context":
            result["termination_detail"] = (
                "device_context_exhausted"
                if "device_context_tokens" in config
                else "native_context_exhausted"
            )
        result["mlx_peak_bytes"] = mx.get_peak_memory()
        if long_cache and "prompt_cache" in cache_options:
            result["quantized_attention_layers"] = sum(
                getattr(layer, "bits", None) == long_cache["kv_bits"]
                for layer in cache_options["prompt_cache"]
            )
        raw = tokenizer.decode(token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        (out / "raw-response.txt").write_text(raw)
        write(out / "response-tokens.json", token_ids)
        if recorder:
            result["features_sha256"] = recorder.save(out / "features.safetensors")
        result["response_tokens_sha256"] = sha(out / "response-tokens.json")
        result["token_log_sha256"] = sha(out / "tokens.jsonl")
        result["raw_sha256"] = sha(out / "raw-response.txt")
        result["status"] = "generated"
        try:
            final, reasoning = extract_native_response(
                raw, result["finish_reason"], config["enable_thinking"]
            )
            (out / "reasoning-response.txt").write_text(reasoning)
            result.update(reasoning_content=reasoning, reasoning_sha256=sha(out / "reasoning-response.txt"))
            tool_start, think_end = raw.find("<tool_call>"), raw.find("</think>")
            result["native_reasoning_boundary"] = (
                "implicit_tool_start"
                if config["enable_thinking"] and tool_start >= 0 and (think_end < 0 or tool_start < think_end)
                else "explicit_or_thinking_disabled"
            )
            (out / "final-response.txt").write_text(final)
            result.update(
                final_response=final,
                final_response_sha256=sha(out / "final-response.txt"),
                status="response_ready",
            )
        except (ValueError, SyntaxError) as error:
            result["extraction_error"] = str(error)
    except Exception as error:
        result.update(status="error", error=type(error).__name__ + ": " + str(error))
    finally:
        result.update(phase="complete", recorded_generation_tokens=len(token_ids))
        # Preserve partial evidence on an ordinary worker exception too. The parent
        # reconstructs counts from tokens.jsonl after forced process interruption.
        if tokenizer is not None and token_ids and not (out / "response-tokens.json").exists():
            write(out / "response-tokens.json", token_ids)
            try:
                raw = tokenizer.decode(
                    token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
                )
                (out / "raw-response.txt").write_text(raw)
                result["raw_sha256"] = sha(out / "raw-response.txt")
            except Exception as error:
                result["raw_decode_error"] = type(error).__name__ + ": " + str(error)
        if generation_start is not None and result["status"] not in ("generated", "response_ready"):
            result["generation_seconds"] = time.monotonic() - generation_start
        result.setdefault("generation_tokens", len(token_ids))
        result["worker_seconds"] = time.monotonic() - started
        result["environment"] = {}
        for package in ("mlx", "mlx-metal", "mlx-lm", "transformers", "tokenizers", "numpy", "safetensors"):
            try:
                result["environment"][package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                result["environment"][package] = None
        write(out / "generation.json", result)
        print(json.dumps(result), flush=True)
    return result


def recorded_tokens(path, *, interrupted):
    """Only an interrupted worker may leave an unfinished final JSONL record."""
    with path.open("rb") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except (UnicodeDecodeError, json.JSONDecodeError):
                if interrupted and not line.endswith(b"\n"):
                    break
                raise
            if not isinstance(row, dict) or type(row.get("token")) is not int or row["token"] < 0:
                raise ValueError("Invalid generated token receipt")
            yield row["token"]


def generate(
    protocol_path,
    model_directory,
    kind,
    seed,
    output,
    interpreter,
    *,
    prefix_cache_directory=None,
    prefix_cache_parent=None,
    control=None,
    sampling_seed=None,
    learning=None,
):
    started = time.monotonic()
    sampling_seed = actual_sampling_seed(seed, sampling_seed)
    protocol = read(protocol_path)
    protocol_sha = sha(protocol_path)
    config = protocol["config"]
    validate_reasoning_format(config, kind)
    use_cache = config.get("prefix_cache", False)
    if type(use_cache) is not bool:
        raise ValueError("prefix_cache must be an explicit boolean")
    if use_cache and (
        kind != "qwen"
        or config.get("action_protocol") != "qwen3_coder"
        or config.get("response_mode") != "workspace"
        or config.get("generation_policy") != "native_context"
    ):
        raise ValueError("Prefix caching is limited to the native Qwen research workspace")
    if bool(prefix_cache_directory is not None) != use_cache or (
        prefix_cache_parent is not None and not use_cache
    ):
        raise ValueError("Opt-in prefix caching requires its host-owned directory")
    if protocol["generator_sha256"] != sha(__file__):
        raise ValueError("Generator changed since protocol freeze")
    if seed not in config["seeds"] or kind not in config["models"]:
        raise ValueError("Model or seed outside declared comparison")
    manifest = verify_model(model_directory, config["models"][kind])
    manifest_sha = sha(Path(model_directory) / "quiblet-manifest.json")
    if learning is not None:
        _validate_learning(learning, manifest_sha)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    request = {
        "protocol": protocol,
        "protocol_sha256": protocol_sha,
        "model_directory": str(Path(model_directory).resolve()),
        "model_manifest": manifest,
        "model_manifest_sha256": manifest_sha,
        "kind": kind,
        "seed": seed,
        "sampling_seed": sampling_seed,
        "generator_sha256": sha(__file__),
    }
    if learning is not None:
        request["learning"] = learning
    if use_cache:
        from . import prefix_cache as disk

        cache_directory = Path(prefix_cache_directory).resolve()
        if cache_directory == output or cache_directory.is_relative_to(output):
            raise ValueError("Shared cache must be outside the generation artifact directory")
        sources = {
            str(p.relative_to(Path(__file__).parent)): sha(p)
            for p in sorted(Path(__file__).parent.glob("*.py"))
        }
        cache_request = {
            "directory": str(cache_directory),
            "sources": sources,
            "expected_receipt_sha256": None,
            "parent_generation": None,
        }
        if "rebuild_prompt_tokens" in config.get("team", {}):
            cache_request["expected_opening_receipt_sha256"] = None
        if prefix_cache_parent is not None:
            previous = Path(prefix_cache_parent).resolve()
            previous_record = read(previous)
            previous_request_path = previous.parent / "request.json"
            if sha(previous_request_path) != previous_record["request_sha256"]:
                raise ValueError("Prior generation request changed")
            previous_request = read(previous_request_path)
            if previous_request.get("prefix_cache", {}).get("directory") != str(cache_directory):
                raise ValueError("Prior cache receipt belongs to another directory")
            saved = previous_record.get("prefix_cache", {})
            if "expected_opening_receipt_sha256" in cache_request:
                # A worker interrupted before prefill can still pass on its host-owned opening.
                cache_request["expected_opening_receipt_sha256"] = saved.get(
                    "opening_receipt_sha256",
                    previous_request["prefix_cache"].get("expected_opening_receipt_sha256"),
                )
            checkpoint_sha = (
                saved.get("saved_receipt_sha256")
                if saved.get("save_status") in ("saved", "retained")
                else None
            )
            cache_request.update(
                expected_receipt_sha256=checkpoint_sha,
                parent_checkpoint_status="saved" if checkpoint_sha else "not_saved_cold_fallback",
                parent_generation={"path": str(previous), "sha256": sha(previous)},
            )
        request["prefix_cache"] = cache_request
    if control is not None:
        request["control"] = control.describe()
    write(output / "request.json", request)
    if control is not None:
        requested_stop = control.poll()
        if requested_stop is not None:
            result = {
                "status": "error",
                "error": requested_stop["reason"],
                "seed": seed,
                "sampling_seed": sampling_seed,
                "termination_detail": requested_stop["reason"],
                "supervision": requested_stop,
                "request_sha256": sha(output / "request.json"),
                "paid_usd": 0,
                "recorded_generation_tokens": 0,
                "total_seconds": time.monotonic() - started,
                "phase": "cancelled_before_worker",
                "returncode": None,
            }
            write(output / "generation.json", result)
            return result
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    env.pop("OPENAI_API_KEY", None)
    # Resolving the venv's python symlink would silently select the base runtime.
    command = [
        str(Path(interpreter).absolute()),
        "-m",
        "quiblet.investigator",
        "worker",
        str(output / "request.json"),
    ]
    peak_rss, failure, supervision = 0, None, None
    from .supervision import kill_process_group

    with (output / "worker.log").open("w") as log:
        control_done, control_events, control_thread = threading.Event(), [], None
        if control is not None:

            def watch_control():
                while not control_done.wait(0.02) and process.poll() is None:
                    try:
                        event = control.poll()
                    except Exception as error:
                        event = {
                            "reason": "supervision_monitor_failure",
                            "scope": "session",
                            "message": type(error).__name__ + ": " + str(error),
                        }
                    if event is not None:
                        control_events.append(event)
                        kill_process_group(process)
                        return

            control_thread = threading.Thread(target=watch_control, daemon=True)
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=Path(__file__).resolve().parents[1],
            start_new_session=True,
        )
        child_started = time.monotonic()
        try:
            if control_thread is not None:
                control_thread.start()
            while process.poll() is None:
                check = subprocess.run(
                    ["/bin/ps", "-o", "rss=", "-p", str(process.pid)],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if check.returncode or not check.stdout.strip():
                    if process.poll() is not None:
                        break
                    raise RuntimeError("Cannot measure running worker memory")
                peak_rss = max(peak_rss, int(check.stdout.strip()) * 1024)
                if (
                    config["process_rss_limit_bytes"] is not None
                    and peak_rss > config["process_rss_limit_bytes"]
                ):
                    failure = "process_memory_limit"
                if (
                    config["seconds_per_generation"] is not None
                    and time.monotonic() - child_started > config["seconds_per_generation"]
                ):
                    failure = "generation_time_limit"
                if failure:
                    break
                time.sleep(0.25)
        except (Exception, KeyboardInterrupt) as error:
            failure = "monitor_failure: " + type(error).__name__ + ": " + str(error)
        finally:
            control_done.set()
            if control_thread is not None and control_thread.ident is not None:
                control_thread.join(timeout=1)
            if control_events:
                supervision = control_events[0]
                failure = supervision["reason"]
            if process.poll() is None:
                kill_process_group(process)
            process.wait()
    result_path = output / "generation.json"
    result = read(result_path) if result_path.exists() else {"status": "error", "paid_usd": 0}
    result.setdefault("seed", seed)
    result.setdefault("sampling_seed", sampling_seed)
    if (
        sha(__file__) != request["generator_sha256"]
        or sha(protocol_path) != protocol_sha
        or sha(Path(model_directory) / "quiblet-manifest.json") != manifest_sha
    ):
        failure = "source_protocol_or_manifest_changed_during_generation"
    if use_cache:
        result.setdefault("prefix_cache", {"enabled": True, "status": "worker_did_not_reach_cache"})
        try:
            if {
                str(p.relative_to(Path(__file__).parent)): sha(p)
                for p in sorted(Path(__file__).parent.glob("*.py"))
            } != request["prefix_cache"]["sources"]:
                failure = "cache_source_changed_during_generation"
            parent = request["prefix_cache"]["parent_generation"]
            if parent is not None and sha(parent["path"]) != parent["sha256"]:
                failure = "cache_parent_receipt_changed_during_generation"
            result["prefix_cache"]["post_worker_directory_bytes"] = disk.directory_bytes(
                request["prefix_cache"]["directory"]
            )
        except Exception as error:
            failure = "cache_integrity_or_accounting_error"
            result["prefix_cache"]["accounting_error"] = type(error).__name__ + ": " + str(error)
        result["prefix_cache"]["io_completed"] = result["prefix_cache"].get("save_status") in (
            "saved",
            "retained",
            "opening_only",
            "short_prompt_no_checkpoint",
            "error",
        )
    if not process.returncode and not failure:
        policy = learning["policy"] if learning is not None else None
        if (
            verify_model(model_directory, config["models"][kind]) != manifest
            or policy
            and policy["adapter"]
            and sha(policy["adapter"]) != policy["sha256"]
        ):
            failure = "policy_changed_during_generation"
    if process.returncode or failure:
        result.update(status="error", error=failure or "worker_exit", returncode=process.returncode)
    if supervision is not None:
        result.update(
            supervision=supervision,
            termination_detail=supervision["reason"],
            interrupted_action="Partial generation was retained and must not be executed.",
        )
    tokens_path = output / "tokens.jsonl"
    tokens = []
    if tokens_path.exists():
        try:
            interrupted = result["status"] == "error"
            tokens.extend(recorded_tokens(tokens_path, interrupted=interrupted))
            checksum = sha(tokens_path)
            if result.setdefault("token_log_sha256", checksum) != checksum:
                raise ValueError("Token log changed after generation")
            if not interrupted and tokens != read(output / "response-tokens.json"):
                raise ValueError("Token log disagrees with the completed response")
        except (ValueError, OSError) as error:
            result.update(status="error", error=f"Token accounting failed: {error}")
    elif "token_log_sha256" in result:
        result.update(status="error", error="Missing token log")
    result["recorded_generation_tokens"] = len(tokens)
    result.setdefault("generation_tokens", len(tokens))
    if (output / "prompt-tokens.json").exists():
        result.setdefault("prompt_tokens", len(read(output / "prompt-tokens.json")))
    result["token_accounting"] = (
        "Recorded JSONL tokens include stop and are a lower bound after interruption or write failure; "
        "response-tokens.json may preserve additional emitted tokens. Interrupted calls may perform further unrecorded work. "
        "Wall time covers the entire call."
    )
    result.update(
        total_seconds=time.monotonic() - started,
        peak_process_rss_bytes=peak_rss,
        request_sha256=sha(output / "request.json"),
    )
    write(result_path, result)
    if learning is None:
        print(json.dumps(result, indent=2), flush=True)
    else:
        # A long study may have thousands of calls. Keep full transcripts in
        # the private attempt artifacts and show only telemetry on the console.
        fields = (
            "status",
            "finish_reason",
            "prompt_tokens",
            "recorded_generation_tokens",
            "mlx_peak_bytes",
            "total_seconds",
        )
        print(json.dumps({k: result[k] for k in fields if k in result}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    download = sub.add_parser("download", help="Acquire or verify the pinned Bonsai investigator")
    download.add_argument("directory", type=Path, nargs="?", default=BONSAI_DIRECTORY)
    internal = sub.add_parser("worker")
    internal.add_argument("request")
    args = parser.parse_args()
    if args.command == "download":
        manifest = download_model(args.directory)
        print(f"{manifest['repository']} at {manifest['revision']} verified in {args.directory}")
    else:
        worker(args.request)


if __name__ == "__main__":
    main()
