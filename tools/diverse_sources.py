"""Small specialist updates with a matched generation interface for each pair."""

from shutil import copyfile

from quiblet.cases import read_json, write_json
from tools import domain_sources as domain, family_sources as liquid, fetch_specialization as fetch, staging

PINS = fetch.MANIFEST.with_name("diverse_sources.json")
LABELS = {
    "enjp": ("lfm2", "lfm2-350m", "en-ja-translation"),
    "shisa": ("lfm2", "lfm2-350m", "translation-japanese-dpo"),
    "mail": ("qwen3", "qwen3-06b", "email-intent-distillation"),
    "gsm": ("smollm2", "smollm2-135m-instruct", "math-sft"),
    "spanish": ("smollm", "smollm-135m-instruct", "bilingual-finetuning"),
    "emotion": ("smollm", "smollm-135m-instruct", "math-judge-emotion-sft"),
    "retention": ("smollm", "smollm-135m-instruct", "math-judge-emotion-continual"),
}
PARENTS = {
    "shisa": "enjp",
    "mail": "qwen",
    "gsm": "135",
    "spanish": "tiny",
    "emotion": "judge",
    "retention": "judge",
}
SLUGS = tuple(LABELS)

# The published MathInstruct judge uses three turns. Render them through
# the native chat template and check the exact tokens at each endpoint.
_JUDGE = r"""{%- if messages | length == 1 and messages[0].role == 'user'
                  and messages[0].content.startswith('[User]\n') -%}
  {%- set parts = messages[0].content[7:].split('\n\n[Assistant]\n', 1) -%}
  {%- set rest = parts[1].split('\n\n[User]\n', 1) -%}
  {%- set messages = [{'role':'user','content':parts[0]}, {'role':'assistant','content':rest[0]},
                      {'role':'user','content':rest[1]}] -%}
{%- endif -%}"""


def _judge_messages(text):
    if text.startswith(liquid.SYSTEM):
        return liquid._messages(text)
    if not text.startswith("[User]\n"):
        return [dict(role="user", content=text)]
    query, rest = text[7:].split("\n\n[Assistant]\n")
    answer, review = rest.split(liquid.USER)
    if any(not item.strip() or "<|" in item for item in (query, answer, review)):
        raise ValueError("Invalid judgment exchange")
    return [
        dict(role="user", content=query),
        dict(role="assistant", content=answer),
        dict(role="user", content=review),
    ]


def _pins():
    return dict(
        read_json(PINS)["sources"],
        qwen=domain._sources()["qwen"],
        enjp=read_json(liquid.PINS)["enjp"],
        **{"135": read_json(PINS.with_name("expansion_agent.json"))["135"]},
    )


def _check(base, source):
    from transformers import AutoConfig, AutoTokenizer

    configs, stops, tokenizers = [], [], []
    for path in (base, source):
        cfg = AutoConfig.from_pretrained(path, local_files_only=True).to_dict()
        for key in ("_name_or_path", "dtype", "use_cache", "pad_token_id", "pad_token"):
            cfg.pop(key, None)
        if cfg.get("theta") == (cfg.get("rope_parameters") or {}).get("rope_theta"):
            cfg.pop("theta", None)
        configs.append(cfg)
        stop = read_json(path / "generation_config.json")["eos_token_id"]
        stops.append(sorted(stop if isinstance(stop, list) else [stop]))
        tokenizers.append(AutoTokenizer.from_pretrained(path, local_files_only=True))
    t, u = tokenizers
    if configs[0] != configs[1] or stops[0] != stops[1] or t.eos_token_id != u.eos_token_id:
        raise ValueError("Mismatched model architecture or end of turn")
    if configs[0]["model_type"] != "lfm2":
        if t.get_vocab() != u.get_vocab() or not t.chat_template or t.chat_template != u.chat_template:
            raise ValueError("Different text interface")


def _stage(key, base, source, folder):
    _check(base, source)
    if key in ("qwen", "mail"):
        return domain._stage(key, base, source, folder)
    if key == "shisa":
        liquid._stage(liquid._raw(read_json(liquid.PINS)["original"]), source, folder)
        return
    # Preserve the parent's explicit RoPE parameters in the MLX interface.
    folder.mkdir()
    liquid._weights(source, folder)
    cfg = fetch.staging_config(base)
    cfg.pop("torch_dtype", None)
    write_json(folder / "config.json", dict(cfg, dtype="float16"))
    for name in (
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    ):
        if (base / name).is_file():
            copyfile(base / name, folder / name)
    if key in ("judge", "emotion", "retention"):
        if (
            key != "judge"
            and read_json(source / "config.json")["_name_or_path"] != _pins()["judge"]["source"]
        ):
            raise ValueError("Wrong math judgment parent")
        config = read_json(folder / "tokenizer_config.json")
        config["chat_template"] = liquid.PREAMBLE + _JUDGE + config["chat_template"]
        write_json(folder / "tokenizer_config.json", config)


def models(slug, download=False, *, rows=None):
    """Materialize via PyTorch once; thereafter verify without importing torch."""
    if slug not in LABELS:
        raise ValueError("Unknown training specialist")
    if slug == "enjp":
        return liquid.models(slug, download=download, rows=rows)
    pins = _pins()
    parent = pins[PARENTS[slug]]
    receipts = read_json(PINS)["staged"]
    result = {}
    for role, key in (("original", PARENTS[slug]), ("updated", slug)):
        if key == "enjp":
            result[role] = liquid.models("enjp", download=download)["updated"]
        else:
            result[role] = domain.materialize(
                key,
                parent,
                pins[key],
                receipts[key],
                download=download,
                build=_stage,
                suffix="-domain-fp16" if key == "qwen" else "-diverse-fp16",
            )
    if rows is not None:
        encoders = staging.tokenizers([domain._raw(parent), domain._raw(pins[slug]), *result.values()])
        _verify_prompts(slug, encoders, rows)
    return result


def _verify_prompts(slug, encoders, rows):
    aliases = set(liquid.ALIASES) if slug == "shisa" else set()
    liquid.check_vocabulary(encoders, aliases)
    options = dict(enable_thinking=False) if slug == "mail" else {}
    for prompt in staging.prompts(rows):
        native = liquid._messages(prompt) if slug == "shisa" else None
        if PARENTS[slug] == "judge":
            native = _judge_messages(prompt)
        ids = staging.matching_tokens(encoders, prompt, native=native, options=options)
        if aliases.intersection(ids):
            raise ValueError("Reserved prompt tokens")
