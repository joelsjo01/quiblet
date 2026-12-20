"""Shared solo test data and builders."""

from quiblet import investigator as gen, team_investigator


def call(tool, **arguments):
    params = "".join(f"<parameter={key}>\n{value}\n</parameter>\n" for key, value in arguments.items())
    return f"<tool_call>\n<function={tool}>\n{params}</function>\n</tool_call>"


def generate(protocol_path, model, kind, seed, output, interpreter, *, responses, **options):
    protocol = gen.read(protocol_path)
    supplied = next(responses)
    supplied = {"final": supplied} if isinstance(supplied, str) else dict(supplied)
    final, reasoning = supplied.pop("final", ""), supplied.pop("reasoning", "Fixture reasoning.\n")
    output.mkdir()
    request = {
        "protocol": protocol,
        "protocol_sha256": gen.sha(protocol_path),
        "generator_sha256": gen.sha(gen.__file__),
        "kind": kind,
        "seed": seed,
        "model_directory": str(model),
        "model_manifest": gen.read(model / "quiblet-manifest.json"),
        "model_manifest_sha256": gen.sha(model / "quiblet-manifest.json"),
        "sampling_seed": options.get("sampling_seed", seed),
    }
    gen.write(output / "request.json", request)
    raw = reasoning + "</think>\n" + final + "<|im_end|>"
    final, reasoning = gen.extract_native_response(
        raw, "stop", True, reasoning_format=protocol["config"].get("reasoning_format")
    )
    for filename, text in (
        ("raw-response.txt", raw),
        ("final-response.txt", final),
        ("reasoning-response.txt", reasoning),
    ):
        (output / filename).write_text(text)
    tokens = team_investigator.load_encoder(model, protocol["config"], protocol["tools"])(
        protocol["messages"]
    )
    gen.write(output / "prompt-tokens.json", tokens)
    result = {
        "status": "response_ready",
        "finish_reason": "stop",
        "final_response": final,
        "reasoning_content": reasoning,
        "request_sha256": gen.sha(output / "request.json"),
        "raw_sha256": gen.sha(output / "raw-response.txt"),
        "final_response_sha256": gen.sha(output / "final-response.txt"),
        "reasoning_sha256": gen.sha(output / "reasoning-response.txt"),
        "recorded_generation_tokens": 17,
        "total_seconds": 0.25,
        "paid_usd": 0,
    }
    result["prompt_tokens_sha256"] = gen.sha(output / "prompt-tokens.json")
    result.update(supplied)
    gen.write(output / "generation.json", result)
    return result
