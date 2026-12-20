"""Verify and stage small full-weight and LoRA specialists for Quiblet's local screen."""

from shutil import copyfile

from quiblet.cases import digest, read_json, write_json
from quiblet.supervision import fingerprint
from tools import fetch_specialization as fetch, staging

PINS = fetch.MANIFEST.with_name("expansion_domain.json")
MODELS = PINS.parents[1] / "data/cache/targets"
PARENTS = {"home-qwen": "qwen", "sql": "qwen", "home-smol": "smol", "banking": "unsloth"}
SLUGS = tuple(PARENTS)
_TEMPLATE = "chat_template.jinja"


def _sources():
    return {
        **read_json(PINS)["sources"],
        "qwen": read_json(fetch.ARITHMETIC)["models"]["original"],
        "smol": read_json(fetch.MANIFEST)["original"],
    }


def _raw(pin):
    repo, name = pin["source"].split("/")
    return MODELS / (("unsloth-" if repo == "unsloth" else "") + name)


def _compatible(base, source):
    """Compare normalized model semantics including RoPE before sharing the base interface."""
    from transformers import AutoConfig

    original, updated = staging.tokenizers((base, source))
    special = sorted(set(original.all_special_ids) | set(updated.all_special_ids))
    if (
        original.get_vocab() != updated.get_vocab()
        or not original.chat_template
        or original.chat_template != updated.chat_template
        or original.pad_token_id != updated.pad_token_id
        or original.eos_token_id != updated.eos_token_id
        or any(t.decode(special, skip_special_tokens=True) for t in (original, updated))
    ):
        raise ValueError("Incompatible text interfaces")
    if (source / "config.json").is_file():
        configs = []
        for folder in (base, source):
            cfg = AutoConfig.from_pretrained(folder, local_files_only=True).to_dict()
            for key in ("_name_or_path", "dtype", "pad_token_id", "pad_token", "bos_token", "eos_token"):
                cfg.pop(key, None)
            configs.append(cfg)
        if (
            configs[0] != configs[1]
            or read_json(base / "generation_config.json")["eos_token_id"]
            != read_json(source / "generation_config.json")["eos_token_id"]
        ):
            raise ValueError("Different checkpoint architectures or stop tokens")
    return original.chat_template


def _normalize_adapter(config):
    """Strip only the pinned loader hint. Leave every mathematical setting for _stage_lora."""
    normalized = dict(config)
    mapping = dict(
        base_model_class="Qwen3ForCausalLM",
        parent_library="transformers.models.qwen3.modeling_qwen3",
        unsloth_fixed=True,
    )
    if (
        normalized.pop("auto_mapping", None) != mapping
        or config.get("task_type") != "CAUSAL_LM"
        or config.get("base_model_name_or_path") != "unsloth/Qwen3-0.6B"
    ):
        raise ValueError("Unexpected Qwen3 adapter or Unsloth loader mapping")
    return normalized


def convert(base, source, tmp, *, normalize=None, matrices=0):
    """Use the causal loader for full weights or a checked linear LoRA merge."""
    from quiblet import causal_case

    width = read_json(base / "config.json")["vocab_size"]
    target = tmp / "converted"
    if normalize is None:
        causal_case._stage_checkpoint(source, target, vocabulary=width)
        return target

    original, params = causal_case._stage_checkpoint(base, tmp / "reference", vocabulary=width)
    normalized = tmp / "adapter"
    write_json(normalized / "adapter_config.json", normalize(read_json(source / "adapter_config.json")))
    filename = "adapter_model.safetensors"
    copyfile(source / filename, normalized / filename)
    used, merged = causal_case._stage_lora(normalized, target, base, original, params, width)
    if (
        merged != params
        or used["merge"]["adapted_matrices"] != matrices
        or used["files"][filename]["sha256"] != digest(source / filename)
    ):
        raise ValueError("Incomplete adapter merge")
    return target


def _stage(key, base, source, folder):
    template = _compatible(base, source)
    if key in ("banking", "massive", "fewnerd"):
        converted = convert(base, source, folder.parent, normalize=_normalize_adapter, matrices=28 * 7)
    else:
        converted = convert(base, source, folder.parent)
    folder.mkdir()
    staging.mlx_shards(converted, folder)
    # MLX reads rope_theta directly. SmolLM2's update moved this field into
    # rope_parameters, so retain the equivalent parent representation for both.
    config = fetch.staging_config(base)
    config.pop("torch_dtype", None)
    write_json(folder / "config.json", dict(config, dtype="float16"))
    for name in ("generation_config.json", "tokenizer.json", "special_tokens_map.json"):
        if (base / name).is_file():
            copyfile(base / name, folder / name)
    tokenizer = read_json(base / "tokenizer_config.json")
    tokenizer.pop("chat_template", None)
    write_json(folder / "tokenizer_config.json", tokenizer)
    if config["model_type"] == "qwen3":
        template = "{% set enable_thinking = false %}" + template
    (folder / _TEMPLATE).write_text(template)


def _receipt(folder, pin, parent):
    return dict(
        source=pin["source"],
        revision=pin["revision"],
        derived_from=fingerprint(pin),
        parent=fingerprint(parent),
        files=staging.files(folder),
        format="fp16",
    )


def _verify(folder, expected, pin, parent):
    path = folder / fetch.RECEIPT
    if folder.is_symlink() or path.is_symlink() or not path.is_file() or digest(path) != expected:
        raise ValueError(f"Unverified staged checkpoint: {folder}")
    receipt = read_json(path)
    if receipt["derived_from"] != fingerprint(pin) or receipt["parent"] != fingerprint(parent):
        raise ValueError("Staged weights do not match the pinned sources")
    fetch.verify_receipt(folder, receipt)


def materialize(key, parent, pin, expected, *, download, build=_stage, suffix="-domain-fp16"):
    """Build once with torch. Subsequent receipt checks also work in the MLX environment."""
    source = _raw(pin)
    fetch._checkpoint(source, pin, download=download)
    folder = source.with_name(source.name + suffix)
    with staging.cached_stage(folder, _verify, expected, pin, parent) as stage:
        if stage:
            build(key, _raw(parent), source, stage)
            write_json(stage / fetch.RECEIPT, _receipt(stage, pin, parent))
    return str(folder)


def domain_pair(parent_key, slug, pins, expected, *, download, rows):
    parent = pins[parent_key]
    result = {
        role: materialize(key, parent, pins[key], expected[key], download=download)
        for role, key in (("original", parent_key), ("updated", slug))
    }
    if rows is not None:
        encoders = staging.tokenizers([_raw(parent), _raw(pins[slug]), *result.values()])
        _verify_prompts(encoders, rows, qwen=parent_key != "smol")
    return result


def models(slug, *, download=False, rows=None):
    if slug not in PARENTS:
        raise ValueError("Unknown domain specialist")
    return domain_pair(
        PARENTS[slug], slug, _sources(), read_json(PINS)["staged"], download=download, rows=rows
    )


def _verify_prompts(encoders, rows, *, qwen):
    """Check both native prompts and both staged defaults, including the rendered text."""
    for prompt in staging.prompts(rows):
        messages = [{"role": "user", "content": prompt}]
        streams = []
        for i, tok in enumerate(encoders):
            options = {"enable_thinking": False} if qwen and i < 2 else {}
            options.update(date_string=staging.DATE, add_generation_prompt=True, return_dict=False)
            ids = tok.apply_chat_template(messages, tokenize=True, **options)
            text = tok.apply_chat_template(messages, tokenize=False, **options)
            if (
                not ids
                or (qwen and not text.endswith("<think>\n\n</think>\n\n"))
                or ids != tok.encode(text, add_special_tokens=False)
            ):
                raise ValueError("Unexpected template or tokenization")
            streams.append(ids)
        if streams.count(streams[0]) != 4:
            raise ValueError("Domain model input tokens differ")


if __name__ == "__main__":
    staging.cli(__doc__, SLUGS, models)
