"""Bounded, offline MLX program generation, separate from target execution.

The parent uses only the standard library; MLX runs in an isolated subprocess.
Raw tokens, truncations and failures survive independently of code extraction.
"""

import argparse
import ast
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def messages(task_api):
    return [{"role": "user", "content": """Write one reusable Python program defining investigate(api).
It will investigate unwanted behavior introduced by a neural classifier update
and choose a persistent patch to the classifier's real weights. The same program
must adapt to multiple cases, including a healthy identical-checkpoint control.

The objective is to recover regressions while preserving ALL previously correct
behavior, including useful new adaptation. Independent checking uses separate
examples that you cannot access. Recovery and preservation on development data
do not guarantee independent success. Prefer justified abstention to an unsafe
repair; abstaining on every case does not demonstrate repair capability.

Use observations to choose correction and protection evidence for the fixed
numerical repair tool. You may inspect examples, features, fit consequences and
aggregate verification results within the API's budgets. Work from observations,
not assumptions about particular case IDs. A numerical solver's iteration limit
does not prove a repair impossible. Every fit starts from the updated checkpoint.
The host will execute exactly your program and use exactly its returned patch;
it will not select a better candidate on your behalf. Tool calls have real cost.

Only Python's standard library is available in the program. No file, network,
subprocess, external package or model access is permitted. All target operations
must go through the provided API. Do not print. Return the required dictionary.
Do not invoke investigate yourself. Return a single complete fenced Python code
block in your FINAL answer, without additional code blocks or prose. Keep your
reasoning concise enough to finish the program within the total token budget.

Exact API and budget contract:
""" + task_api}]


def extract_native_response(raw, finish_reason, enable_thinking=True):
    """Separate completed Qwen content/reasoning without inspecting opaque args."""
    if finish_reason != 'stop' or type(enable_thinking) is not bool:
        raise ValueError('Native response requires natural EOS and an explicit thinking mode')
    thinking, offset, content, reasoning = enable_thinking, 0, [], []
    for marker in re.finditer(r'<think>|</think>|<tool_call>', raw):
        (reasoning if thinking else content).append(raw[offset:marker.start()])
        value = marker.group()
        if value == '<tool_call>':
            content.append(raw[marker.start():])
            break
        if value == '<think>' and not thinking:
            thinking = True
        elif value == '</think>' and thinking:
            thinking = False
        else:
            (reasoning if thinking else content).append(value)
        offset = marker.end()
    else:
        if thinking:
            raise ValueError('Missing completed Qwen reasoning or native tool transition')
        content.append(raw[offset:])
    final = re.sub(r'(?:<\|im_end\|>|<\|endoftext\|>)\s*$', '', ''.join(content)).strip()
    return final, ''.join(reasoning)


def extract_final(raw, kind, finish_reason, enable_thinking=True, *, action_protocol="text"):
    """Return final-channel text, never incomplete or ambiguous reasoning."""
    if kind not in ("qwen", "gemma") or type(enable_thinking) is not bool:
        raise ValueError("Unknown model family or invalid thinking mode")
    if finish_reason != "stop":
        raise ValueError("Generation did not reach an end-of-turn token")
    if action_protocol == "qwen3_coder":
        if kind != "qwen":
            raise ValueError("Native Qwen protocol requires Qwen")
        final, _ = extract_native_response(raw, finish_reason, enable_thinking)
    elif not enable_thinking:
        final = raw
    elif kind == "qwen":
        if raw.count("</think>") != 1:
            raise ValueError("Missing or ambiguous completed Qwen reasoning")
        final = raw.split("</think>", 1)[1]
    elif kind == "gemma":
        if raw.count("<|channel>thought") != 1 or raw.count("<channel|>") != 1:
            raise ValueError("Missing or ambiguous completed Gemma reasoning")
        before, final = raw.split("<channel|>", 1)
        if "<|channel>thought" not in before:
            raise ValueError("Invalid Gemma channel order")
    else:
        raise ValueError("Unknown model family")
    if action_protocol != "qwen3_coder" and any(marker in final for marker in ("<think>", "</think>", "<|channel>", "<channel|>")):
        raise ValueError("Unexpected channel change after completed reasoning")
    terminal = r"(?:<\|im_end\|>|<\|endoftext\|>)" if kind == "qwen" else r"(?:<turn\|>|<eos>|<\|tool_response>)"
    return re.sub(terminal + r"\s*$", "", final).strip()


def extract_program(raw, kind, finish_reason, enable_thinking=True):
    """Extract a complete program from the validated final channel."""
    final = extract_final(raw, kind, finish_reason, enable_thinking)
    blocks = re.findall(r"```(?:python|py)?[ \t]*\r?\n(.*?)\r?\n```", final, re.S)
    if len(blocks) != 1 or final.count("```") != 2:
        raise ValueError("Expected exactly one complete final Python block")
    if not re.fullmatch(r"\s*```(?:python|py)?[ \t]*\r?\n.*?\r?\n```\s*", final, re.S):
        raise ValueError("Unexpected text outside final code block")
    source = blocks[0] + "\n"
    tree = ast.parse(source)
    definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                   and node.name == "investigate"]
    if len(definitions) != 1:
        raise ValueError("Expected one synchronous investigate function")
    args = definitions[0].args
    if (len(args.posonlyargs) + len(args.args) != 1 or args.vararg or args.kwarg
            or args.kwonlyargs or args.defaults):
        raise ValueError("investigate must accept exactly one API argument")
    return source


def interactive_action(final):
    """Validate the two bounded controller actions; None denotes program text."""
    if final == "FINISH":
        return {"action": "finish"}
    if not final.startswith("{"):
        return None

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate interactive action field")
            result[key] = value
        return result

    action = json.loads(final, object_pairs_hook=unique_object)
    if not isinstance(action, dict):
        raise ValueError("Interactive action must be an object")
    fields = ({"action", "revision"} if action.get("action") == "finish"
              else {"action", "revision", "case", "call"})
    if action.get("action") not in ("finish", "inspect") or set(action) != fields:
        raise ValueError("Invalid interactive action fields")
    for key in ("revision", "call"):
        if key in action and (type(action[key]) is not int or action[key] < 0):
            raise ValueError("Interactive revision and call must be nonnegative integers")
    if action["action"] == "inspect" and action["case"] not in ("hatecheck", "m3-m4", "healthy"):
        raise ValueError("Unknown inspection case")
    return action


class ExactRepetitionDetector:
    """Streaming exact periodic suffix evidence, independent of output length caps.

    For each period p, runs[p] counts consecutive matches to the token p positions
    earlier. Thus runs[p] + p is the length of the current periodic suffix. Only
    whole copies count; the smallest eligible period is reported deterministically.
    """

    def __init__(self, thresholds, started_unix_seconds=None):
        fields = {"min_copies", "min_repeated_tokens", "max_period_tokens"}
        if (not isinstance(thresholds, dict) or set(thresholds) != fields
                or any(type(value) is not int or value <= 0 for value in thresholds.values())
                or thresholds["min_copies"] < 2):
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
            self.runs[period] = (self.runs[period] + 1
                                 if token == self.tokens[-1 - period] else 0)
            copies = self.runs[period] // period + 1
            repeated = copies * period
            if copies >= self.thresholds["min_copies"] and repeated >= self.thresholds["min_repeated_tokens"]:
                start = count - repeated
                result = {"period_tokens": period, "copies": copies,
                          "repeated_tokens": repeated, "start_token": start,
                          "end_token_exclusive": count,
                          "pattern_token_ids": self.tokens[start:start + period],
                          "start_seconds": self.seconds[start], "detected_seconds": seconds,
                          "thresholds": self.thresholds,
                          "interpretation": "Exact repeated-suffix evidence; not an output or time quota."}
                if self.started_unix_seconds is not None:
                    result.update(start_unix_seconds=self.started_unix_seconds + self.seconds[start],
                                  detected_unix_seconds=self.started_unix_seconds + seconds)
                return result
        return None


def validate_prompt_prefix(rendered, kind, enable_thinking):
    """Check the actual rendered continuation state before generating any tokens."""
    if type(enable_thinking) is not bool:
        raise ValueError("Thinking mode must be a boolean")
    if kind == "qwen":
        suffix = "<|im_start|>assistant\n<think>\n"
        if not enable_thinking:
            suffix = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    elif kind == "gemma":
        suffix = "<|turn>model\n"
        if enable_thinking:
            if not rendered.startswith("<bos><|turn>system\n<|think|>\n"):
                raise ValueError("Gemma thinking trigger missing from rendered prompt")
        else:
            if "<|think|>" in rendered:
                raise ValueError("Gemma direct prompt still enables thinking")
            suffix += "<|channel>thought\n<channel|>"
    else:
        raise ValueError("Unknown model family")
    if not rendered.endswith(suffix):
        raise ValueError("Rendered prompt does not match the declared continuation mode")


def make_generated_presence_penalty(penalty, prompt_length):
    """Penalize tokens present anywhere in generated output, excluding the prompt.

    Gathered assignment (also used by MLX LM's presence processor), rather than
    scatter-add, subtracts once even when a token appears repeatedly. Array
    operations work with MLX and NumPy, so this contract needs no MLX test runtime.
    """
    if (type(penalty) not in (int, float) or not math.isfinite(penalty)
            or not 0 <= penalty <= 2 or type(prompt_length) is not int or prompt_length < 0):
        raise ValueError("Invalid generated-token presence penalty")

    def apply(tokens, logits):
        if len(tokens) < prompt_length:
            raise ValueError("Logits processor received an incomplete prompt")
        generated = tokens[prompt_length:]
        if penalty == 0 or len(generated) == 0:
            return logits
        result = logits + 0  # Preserve the input array, including earlier processors.
        result[..., generated] -= penalty
        return result

    return apply


def verify_model(directory, expected):
    directory = Path(directory).resolve()
    manifest = read(directory / "quiblet-manifest.json")
    if any(manifest[key] != expected[key] for key in ("repository", "revision")):
        raise ValueError("Model repository/revision differs from frozen configuration")
    listed = set()
    for row in manifest["files"]:
        path = (directory / row["path"]).resolve()
        if path.parent != directory or row["path"] in listed:
            raise ValueError("Invalid or duplicate artifact path")
        listed.add(row["path"])
        if path.stat().st_size != row["bytes"] or sha(path) != row["sha256"]:
            raise ValueError("Model artifact changed: " + row["path"])
        if row.get("publisher_lfs_sha256") not in (None, row["sha256"]):
            raise ValueError("Model artifact differs from publisher LFS hash")
    required = {"config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                "model.safetensors.index.json"}
    if not required <= listed:
        raise ValueError("Incomplete model metadata manifest")
    index = read(directory / "model.safetensors.index.json")
    shards = set(index["weight_map"].values())
    if not shards or not shards <= listed:
        raise ValueError("Unverified model weight shards")
    # Extra files that a loader could use must not evade the manifest.
    for path in directory.iterdir():
        if (path.suffix in (".json", ".jinja", ".safetensors", ".model", ".py")
                and path.name not in listed | {"quiblet-manifest.json"}):
            raise ValueError("Unmanifested loader input: " + path.name)
    return manifest


def prepare(config, task_api, output):
    settings = read(config)
    prompt = messages(task_api)
    if settings.get("generation_policy") == "native_context":
        prompt[0]["content"] = prompt[0]["content"].replace(
            " Keep your\nreasoning concise enough to finish the program within the total token budget.", "")
    prepare_messages(config, prompt, output)


def prepare_messages(config_path, messages, output, *, tools=None):
    """Freeze the exact supplied conversation; no rewriting or history removal.

    messages_sha256 hashes canonical UTF-8 JSON (sorted object keys, no extra
    whitespace). Message order, content strings and any extra metadata survive.
    """
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if (not isinstance(messages, list) or not messages
            or any(not isinstance(message, dict)
                   or message.get("role") not in ("system", "user", "assistant", "tool")
                   or not isinstance(message.get("content"), str) for message in messages)):
        raise ValueError("Expected a nonempty conversation with textual messages")
    encoded = json.dumps(messages, sort_keys=True, ensure_ascii=False,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    protocol = {"config": read(config_path), "messages": messages,
                   "config_sha256": sha(config_path), "generator_sha256": sha(__file__),
                   "messages_sha256": hashlib.sha256(encoded).hexdigest()}
    if tools is not None:
        if not isinstance(tools, list) or not tools:
            raise ValueError("Native tools must be a nonempty schema list")
        protocol["tools"] = tools
        protocol["tools_sha256"] = hashlib.sha256(json.dumps(tools, sort_keys=True,
            ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    if protocol["config"].get("action_protocol", "text") == "qwen3_coder" and tools is None:
        raise ValueError("Native workspace protocol requires frozen tool schemas")
    write(output, protocol)


def template_options(protocol, kind):
    """Supply the checkpoint's native tools branch without changing old prompts."""
    config = protocol["config"]
    options = {"add_generation_prompt": True, "enable_thinking": config["enable_thinking"], "tokenize": True}
    mode = config.get("action_protocol", "text")
    if mode == "text":
        if "tools" in protocol:
            raise ValueError("Textual protocol cannot silently add native tools")
    elif mode == "qwen3_coder":
        if kind != "qwen" or config.get("response_mode") != "workspace":
            raise ValueError("qwen3_coder requires the Qwen workspace response mode")
        schemas = protocol.get("tools")
        if not isinstance(schemas, list) or not schemas:
            raise ValueError("Missing native tool schemas")
        checksum = hashlib.sha256(json.dumps(schemas, sort_keys=True, ensure_ascii=False,
            separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        if checksum != protocol.get("tools_sha256"):
            raise ValueError("Native tool schemas changed")
        options["tools"] = schemas
    else:
        raise ValueError("Unknown action protocol")
    return options


def generation_allowance(config, model_config, prompt_length):
    """Use the checkpoint's native context, without an extra output quota."""
    if config.get("generation_policy") == "native_context":
        text_config = model_config.get("text_config", model_config)
        context = text_config["max_position_embeddings"]
        if type(context) is not int or context <= prompt_length:
            raise ValueError("Prompt exhausts the model's native context")
        return context - prompt_length, context
    if prompt_length + config["max_tokens"] > config["max_context_tokens"]:
        raise ValueError("Prompt plus reserved generation exceeds context budget")
    return config["max_tokens"], config["max_context_tokens"]


def worker(request_path):
    """Called only in the isolated MLX interpreter, with offline environment."""
    request = read(request_path)
    out = Path(request_path).parent
    started = time.monotonic()
    result = {"status": "started", "phase": "initializing", "paid_usd": 0,
              "started_unix_seconds": time.time(), "kind": request["kind"],
              "seed": request["seed"], "generator_sha256": sha(__file__),
              "request_sha256": sha(request_path)}
    token_ids, tokenizer, generation_start, checkpoint = [], None, None, None
    write(out / "generation.json", result)
    try:
        import mlx.core as mx
        from mlx_lm import load, stream_generate
        from mlx_lm.sample_utils import make_sampler

        config = request["protocol"]["config"]
        response_mode = config.get("response_mode", "program")
        if response_mode not in ("program", "interactive", "workspace"):
            raise ValueError("Unknown response mode")
        detector = (ExactRepetitionDetector(config["exact_repetition"])
                    if "exact_repetition" in config else None)
        result.update(response_mode=response_mode,
                      action_protocol=config.get("action_protocol", "text"),
                      tools_sha256=request["protocol"].get("tools_sha256"),
                      generation_policy=config.get("generation_policy", "fixed_budget"),
                      exact_repetition=config.get("exact_repetition"))
        if hasattr(mx, "device_info"):
            result["device_info"] = mx.device_info()
        memory_limit = config["mlx_memory_limit_bytes"]
        if memory_limit == "device_recommended":
            memory_limit = result["device_info"]["max_recommended_working_set_size"]
        mx.set_memory_limit(memory_limit)
        result["mlx_memory_limit_bytes"] = memory_limit
        mx.set_cache_limit(config["mlx_cache_limit_bytes"])
        result["mlx_cache_limit_bytes"] = config["mlx_cache_limit_bytes"]
        mx.random.seed(request["seed"])
        result["phase"] = "loading_model"
        write(out / "generation.json", result)
        load_start = time.monotonic()
        model, tokenizer = load(request["model_directory"], trust_remote_code=False)
        result["load_seconds"] = time.monotonic() - load_start
        prompt_ids = tokenizer.apply_chat_template(request["protocol"]["messages"],
            **template_options(request["protocol"], request["kind"]))
        max_tokens, context = generation_allowance(config,
            read(Path(request["model_directory"]) / "config.json"), len(prompt_ids))
        result.update(max_output_tokens=max_tokens, max_context_tokens=context)
        write(out / "prompt-tokens.json", prompt_ids)
        rendered = tokenizer.decode(prompt_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        (out / "prompt.txt").write_text(rendered)
        validate_prompt_prefix(rendered, request["kind"], config["enable_thinking"])
        result["prompt_tokens"] = len(prompt_ids)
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
        sampler = make_sampler(**model_config["sampling"])
        generation_prompt, cache_options = prompt_ids, {}
        if request.get("prefix_cache") is not None:
            cache_setup_start = time.monotonic()
            result['phase'] = 'preparing_prefix_cache'
            write(out / 'generation.json', result)
            from . import prefix_cache as disk
            from mlx_lm.models import cache as cache_api
            cache_request = request["prefix_cache"]
            sources = {str(p.relative_to(Path(__file__).parent)): sha(p)
                       for p in sorted(Path(__file__).parent.glob('*.py'))}
            if sources != cache_request["sources"]:
                raise ValueError("Cache implementation/source changed after request")
            parent = cache_request.get("parent_generation")
            if parent is not None and sha(parent["path"]) != parent["sha256"]:
                raise ValueError("Prior cache generation receipt changed")
            library = Path(cache_api.__file__).resolve().parents[1]
            identity = {"version": 1, "kind": request["kind"],
                "model_manifest_sha256": request["model_manifest_sha256"],
                "model_artifacts_sha256": disk.fingerprint(request["model_manifest"]),
                "model_directory": request["model_directory"], "config_sha256": request["protocol"]["config_sha256"],
                "tools_sha256": request["protocol"]["tools_sha256"],
                "quiblet_sources_sha256": disk.fingerprint(sources),
                "mlx_lm_sources_sha256": disk.fingerprint({str(p.relative_to(library)): sha(p) for p in sorted(library.rglob('*.py'))}),
                "environment": {name: importlib.metadata.version(name) for name in ('mlx', 'mlx-metal', 'mlx-lm', 'transformers', 'tokenizers')},
                "device": result.get("device_info"), "seed": request["seed"]}
            result['prefix_cache'] = {'enabled': True, 'status': 'initializing'}
            write(out / 'generation.json', result)
            checkpoint = disk.PrefixCheckpoint(cache_request["directory"], identity, prompt_ids,
                expected_receipt_sha256=cache_request["expected_receipt_sha256"],
                prefill_step_size=config['prefill_step_size'],
                factory=lambda: cache_api.make_prompt_cache(model), load=cache_api.load_prompt_cache,
                save=cache_api.save_prompt_cache, report=lambda: write(out / 'generation.json', result), stats=result['prefix_cache'])
            result["prefix_cache"] = checkpoint.stats
            result["prefix_cache"]["identity_sha256"] = disk.fingerprint(identity)
            result["prefix_cache"]["directory"] = cache_request["directory"]
            result["prefix_cache"]["setup_seconds_inclusive"] = time.monotonic() - cache_setup_start
            generation_prompt = checkpoint.remaining_tokens
            cache_options = {"prompt_cache": checkpoint.cache, "prompt_progress_callback": checkpoint.progress}
            result["prompt_tps_scope"] = "uncached suffix only; prompt_tokens and native allowance retain full prompt"
            write(out / 'generation.json', result)
        processors = [suppress] if suppressed else []
        if model_config.get("presence_penalty", 0):
            processors.append(make_generated_presence_penalty(model_config["presence_penalty"], len(generation_prompt)))
        generation_start = time.monotonic()
        result.update(phase="generating", generation_started_unix_seconds=time.time(),
                      prompt_sha256=sha(out / "prompt.txt"),
                      prompt_tokens_sha256=sha(out / "prompt-tokens.json"))
        if detector is not None:
            detector.started_unix_seconds = result["generation_started_unix_seconds"]
        write(out / "generation.json", result)
        response = None
        responses = stream_generate(model, tokenizer, generation_prompt,
            max_tokens=max_tokens, sampler=sampler,
            prefill_step_size=config["prefill_step_size"], logits_processors=processors or None, **cache_options)
        with (out / "tokens.jsonl").open("w", buffering=1) as stream, \
                (out / "partial-response.txt").open("w", buffering=1) as preview:
            try:
                for response in responses:
                    token_ids.append(int(response.token))
                    elapsed = time.monotonic() - generation_start
                    preview.write(response.text)
                    preview.flush()
                    stream.write(json.dumps({"token": int(response.token),
                        "seconds": elapsed, "generation_tokens": response.generation_tokens,
                        "finish_reason": response.finish_reason}) + "\n")
                    evidence = detector.append(int(response.token), elapsed) if detector else None
                    if evidence is not None:
                        result["repetition"] = evidence
                        break
                    if len(token_ids) % 256 == 0:
                        result.update(recorded_generation_tokens=len(token_ids), generation_seconds=elapsed)
                        write(out / "generation.json", result)
                        print(json.dumps({"tokens": len(token_ids),
                            "tokens_per_second": response.generation_tps,
                            "peak_memory_gb": response.peak_memory}), flush=True)
            finally:
                if hasattr(responses, "close"):
                    responses.close()
        if response is None:
            raise ValueError("Generation produced no responses")
        result.update({key: getattr(response, key) for key in (
            "generation_tokens", "prompt_tps", "generation_tps", "peak_memory", "finish_reason")})
        result["generation_seconds"] = time.monotonic() - generation_start
        if "repetition" in result:
            result.update(finish_reason="repetition", termination_detail="exact_repeated_token_suffix")
        elif response.finish_reason == "length" and config.get("generation_policy") == "native_context":
            result["termination_detail"] = "native_context_exhausted"
        result["mlx_peak_bytes"] = mx.get_peak_memory()
        raw = tokenizer.decode(token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        (out / "raw-response.txt").write_text(raw)
        write(out / "response-tokens.json", token_ids)
        result["raw_sha256"] = sha(out / "raw-response.txt")
        result["status"] = "generated"
        try:
            final = extract_final(raw, request["kind"], result["finish_reason"], config["enable_thinking"],
                                  action_protocol=config.get("action_protocol", "text"))
            if config.get("action_protocol") == "qwen3_coder":
                _, reasoning = extract_native_response(raw, result['finish_reason'], config['enable_thinking'])
                (out / 'reasoning-response.txt').write_text(reasoning)
                result.update(reasoning_content=reasoning, reasoning_sha256=sha(out / 'reasoning-response.txt'))
                tool_start, think_end = raw.find("<tool_call>"), raw.find("</think>")
                result["native_reasoning_boundary"] = ("implicit_tool_start" if config["enable_thinking"]
                    and tool_start >= 0 and (think_end < 0 or tool_start < think_end) else "explicit_or_thinking_disabled")
            (out / "final-response.txt").write_text(final)
            result.update(final_response=final, final_response_sha256=sha(out / "final-response.txt"))
            action = interactive_action(final) if response_mode == "interactive" else None
            if response_mode == "workspace":
                # The workspace controller parses commands. A completed model turn
                # need not define the historical, restricted investigate(api).
                result["status"] = "response_ready"
            elif action is not None:
                result.update(action=action, status=("finished" if action["action"] == "finish"
                                                     else "inspection_requested"))
            else:
                program = extract_program(raw, request["kind"], result["finish_reason"],
                                          enable_thinking=config["enable_thinking"])
                (out / "program.py").write_text(program)
                result["program_sha256"] = sha(out / "program.py")
                result["status"] = "program_ready"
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
                raw = tokenizer.decode(token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                (out / "raw-response.txt").write_text(raw)
                result["raw_sha256"] = sha(out / "raw-response.txt")
            except Exception as error:
                result["raw_decode_error"] = type(error).__name__ + ": " + str(error)
        if (generation_start is not None
                and result["status"] not in ("generated", "program_ready", "finished", "inspection_requested", "response_ready")):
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


def generate(protocol_path, model_directory, kind, seed, output, interpreter, *,
             prefix_cache_directory=None, prefix_cache_parent=None):
    started = time.monotonic()
    protocol = read(protocol_path)
    protocol_sha = sha(protocol_path)
    config = protocol["config"]
    use_cache = config.get("prefix_cache", False)
    if type(use_cache) is not bool:
        raise ValueError("prefix_cache must be an explicit boolean")
    if use_cache and (kind != "qwen" or config.get("action_protocol") != "qwen3_coder"
                      or config.get("response_mode") != "workspace" or config.get("generation_policy") != "native_context"):
        raise ValueError("Prefix caching is limited to the native Qwen research workspace")
    if bool(prefix_cache_directory is not None) != use_cache or (prefix_cache_parent is not None and not use_cache):
        raise ValueError("Opt-in prefix caching requires its host-owned directory")
    if protocol["generator_sha256"] != sha(__file__):
        raise ValueError("Generator changed since protocol freeze")
    if seed not in config["seeds"] or kind not in config["models"]:
        raise ValueError("Model or seed outside declared comparison")
    manifest = verify_model(model_directory, config["models"][kind])
    manifest_sha = sha(Path(model_directory) / "quiblet-manifest.json")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    request = {"protocol": protocol, "protocol_sha256": protocol_sha,
               "model_directory": str(Path(model_directory).resolve()), "model_manifest": manifest,
               "model_manifest_sha256": manifest_sha,
               "kind": kind, "seed": seed, "generator_sha256": sha(__file__)}
    if use_cache:
        from . import prefix_cache as disk
        cache_directory = Path(prefix_cache_directory).resolve()
        if cache_directory == output or cache_directory.is_relative_to(output):
            raise ValueError("Shared cache must be outside the generation artifact directory")
        sources = {str(p.relative_to(Path(__file__).parent)): sha(p)
                   for p in sorted(Path(__file__).parent.glob('*.py'))}
        cache_request = {"directory": str(cache_directory), "sources": sources,
                         "expected_receipt_sha256": None, "parent_generation": None}
        if prefix_cache_parent is not None:
            previous = Path(prefix_cache_parent).resolve()
            previous_record = read(previous)
            previous_request_path = previous.parent / 'request.json'
            if sha(previous_request_path) != previous_record['request_sha256']:
                raise ValueError("Prior generation request changed")
            previous_request = read(previous_request_path)
            if previous_request.get('prefix_cache', {}).get('directory') != str(cache_directory):
                raise ValueError("Prior cache receipt belongs to another directory")
            saved = previous_record.get('prefix_cache', {})
            checkpoint_sha = saved.get('saved_receipt_sha256') if saved.get('save_status') in ('saved', 'retained') else None
            cache_request.update(expected_receipt_sha256=checkpoint_sha,
                parent_checkpoint_status='saved' if checkpoint_sha else 'not_saved_cold_fallback',
                parent_generation={"path": str(previous), "sha256": sha(previous)})
        request["prefix_cache"] = cache_request
    write(output / "request.json", request)
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    # Resolving the venv's python symlink would silently select the base runtime.
    command = [str(Path(interpreter).absolute()), "-m", "quiblet.investigator", "worker",
               str(output / "request.json")]
    peak_rss, failure = 0, None
    with (output / "worker.log").open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env,
                                   cwd=Path(__file__).resolve().parents[1],
                                   start_new_session=True)
        child_started = time.monotonic()
        try:
            while process.poll() is None:
                check = subprocess.run(["/bin/ps", "-o", "rss=", "-p", str(process.pid)],
                                       capture_output=True, text=True, timeout=5)
                if check.returncode or not check.stdout.strip():
                    if process.poll() is not None:
                        break
                    raise RuntimeError("Cannot measure running worker memory")
                peak_rss = max(peak_rss, int(check.stdout.strip()) * 1024)
                if (config["process_rss_limit_bytes"] is not None
                        and peak_rss > config["process_rss_limit_bytes"]):
                    failure = "process_memory_limit"
                if (config["seconds_per_generation"] is not None
                        and time.monotonic() - child_started > config["seconds_per_generation"]):
                    failure = "generation_time_limit"
                if failure:
                    break
                time.sleep(0.25)
        except (Exception, KeyboardInterrupt) as error:
            failure = "monitor_failure: " + type(error).__name__ + ": " + str(error)
        finally:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            process.wait()
    result_path = output / "generation.json"
    result = read(result_path) if result_path.exists() else {"status": "error", "paid_usd": 0}
    if (sha(__file__) != request["generator_sha256"] or sha(protocol_path) != protocol_sha
            or sha(Path(model_directory) / "quiblet-manifest.json") != manifest_sha):
        failure = "source_protocol_or_manifest_changed_during_generation"
    if use_cache:
        result.setdefault('prefix_cache', {'enabled': True, 'status': 'worker_did_not_reach_cache'})
        try:
            if {str(p.relative_to(Path(__file__).parent)): sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))} != request['prefix_cache']['sources']:
                failure = 'cache_source_changed_during_generation'
            parent = request['prefix_cache']['parent_generation']
            if parent is not None and sha(parent['path']) != parent['sha256']:
                failure = 'cache_parent_receipt_changed_during_generation'
            result['prefix_cache']['post_worker_directory_bytes'] = disk.directory_bytes(request['prefix_cache']['directory'])
        except Exception as error:
            failure = 'cache_integrity_or_accounting_error'
            result['prefix_cache']['accounting_error'] = type(error).__name__ + ': ' + str(error)
        result['prefix_cache']['io_completed'] = result['prefix_cache'].get('save_status') in ('saved', 'retained', 'short_prompt_no_checkpoint', 'error')
    if process.returncode or failure:
        result.update(status="error", error=failure or "worker_exit", returncode=process.returncode)
        (output / "program.py").unlink(missing_ok=True)
    tokens_path = output / "tokens.jsonl"
    recorded = 0
    if tokens_path.exists():
        for line in tokens_path.read_text().splitlines():
            try:
                json.loads(line)
                recorded += 1
            except json.JSONDecodeError:
                break  # A killed worker may leave a partial last line.
    result["recorded_generation_tokens"] = recorded
    result.setdefault("generation_tokens", recorded)
    if (output / "prompt-tokens.json").exists():
        result.setdefault("prompt_tokens", len(read(output / "prompt-tokens.json")))
    result["token_accounting"] = ("Recorded JSONL tokens include stop and are a lower bound after interruption or write failure; "
        "response-tokens.json may preserve additional emitted tokens. Interrupted calls may perform further unrecorded work. "
        "Wall time covers the entire call.")
    result.update(total_seconds=time.monotonic() - started, peak_process_rss_bytes=peak_rss,
                  request_sha256=sha(output / "request.json"))
    write(result_path, result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("config")
    prep.add_argument("output")
    gen = sub.add_parser("generate")
    gen.add_argument("protocol")
    gen.add_argument("model_directory")
    gen.add_argument("kind", choices=["gemma", "qwen"])
    gen.add_argument("seed", type=int)
    gen.add_argument("output")
    gen.add_argument("--interpreter", default=".venv-mlx/bin/python")
    gen.add_argument("--prefix-cache-directory", help="Host-only cache directory; requires prefix_cache=true")
    gen.add_argument("--prefix-cache-parent", help="Previous generation.json that saved this checkpoint")
    internal = sub.add_parser("worker")
    internal.add_argument("request")
    args = parser.parse_args()
    if args.command == "prepare":
        from .investigation_task import TASK_API
        prepare(args.config, TASK_API, args.output)
    elif args.command == "generate":
        generate(args.protocol, args.model_directory, args.kind, args.seed, args.output, args.interpreter,
                 prefix_cache_directory=args.prefix_cache_directory, prefix_cache_parent=args.prefix_cache_parent)
    else:
        worker(args.request)


if __name__ == "__main__":
    main()
