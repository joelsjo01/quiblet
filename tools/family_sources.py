"""Stage pinned LFM2-350M releases with native layout and one text interface."""

from shutil import copyfile

from quiblet.cases import digest, read_json, write_json
from tools import fetch_specialization as fetch, staging

PINS = fetch.MANIFEST.with_name("expansion_family.json")
MODELS = PINS.parents[1] / "data/cache/targets"
SLUGS = ("extract", "enjp", "jp-fields")
WEIGHTS = "model.safetensors"
ALIASES = range(128, 133)
SYSTEM = "[System]\n"
USER = "\n\n[User]\n"
# The catalog and public lab each supply one string. Parse the two fields in
# the shared template, then use the parent template exactly as shipped.
PREAMBLE = r"""{%- if messages | length == 1 and messages[0].role == 'user'
                   and messages[0].content.startswith('[System]\n') -%}
  {%- set parts = messages[0].content[9:].split('\n\n[User]\n', 1) -%}
  {%- set messages = [{'role':'system','content':parts[0]}, {'role':'user','content':parts[1]}] -%}
{%- endif -%}"""


def prompt(system, user):
    """Package one system instruction and one user message for the catalog."""
    if (
        not user.strip()
        or user.startswith(SYSTEM)
        or USER in user
        or USER in system
        or "<|" in system
        or "<|" in user
        or (system and not system.strip())
    ):
        raise ValueError("Invalid or ambiguous LFM2 prompt")
    return SYSTEM + system + USER + user if system else user


def _messages(text):
    system, user = "", text
    if text.startswith(SYSTEM):
        system, user = text[len(SYSTEM) :].split(USER, 1)
    if prompt(system, user) != text:
        raise ValueError("Invalid LFM2 prompt envelope")
    # Explicitly disable the Japanese extractor's default system instruction
    # on ordinary control questions. Only a declared system prompt may be used.
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _raw(pin):
    return MODELS / pin["source"].split("/")[-1]


def _weights(source, target):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    tensors = {}
    with safe_open(source / WEIGHTS, framework="pt", device="cpu") as f:
        for key in f.keys():
            value = f.get_tensor(key).half()
            if not torch.isfinite(value).all():
                raise ValueError(f"Nonfinite FP16 tensor: {key}")
            # Keep Transformers' OIK order for the lab. MLX sanitizes once
            # before loading its OKI weights, including on the patch path.
            if key.endswith(".conv.conv.weight") and tuple(value.shape) != (1024, 1, 3):
                raise ValueError("Expected LFM2 depthwise convolution in native order")
            tensors[key] = value
    save_file(tensors, target / WEIGHTS, metadata={"format": "pt"})


def _stage(base, source, folder):
    folder.mkdir()
    _weights(source, folder)
    config = fetch.staging_config(base)
    config.pop("torch_dtype")
    write_json(folder / "config.json", dict(config, dtype="float16", tie_word_embeddings=True))
    tokenizer = read_json(base / "tokenizer_config.json")
    write_json(folder / "tokenizer_config.json", dict(tokenizer, clean_up_tokenization_spaces=False))
    for name in ("generation_config.json", "tokenizer.json"):
        copyfile(base / name, folder / name)
    template = "chat_template.jinja"
    (folder / template).write_text(PREAMBLE + (base / template).read_text())


def models(slug, *, download=False, rows=None):
    """Fetch only on request, stage once, verify against the pinned derived hashes."""
    if slug not in SLUGS:
        raise ValueError("Unknown LFM2 specialist")
    pins = read_json(PINS)
    result = {}
    base = _raw(pins["original"])
    for role, key in (("original", "original"), ("updated", slug)):
        pin = pins[key]
        source = _raw(pin)
        fetch._checkpoint(source, pin, download=download)
        folder = MODELS / (source.name + "-native-fp16")
        expected = {
            **pin,
            "files": {**pins["common"], WEIGHTS: pins["weights"][key]},
            "derived_from": digest(source / fetch.RECEIPT),
            "text_interface": digest(base / fetch.RECEIPT),
            "layout": "native-fp16",
        }
        with staging.cached_stage(folder, fetch.verify_receipt, expected) as stage:
            if stage:
                _stage(base, source, stage)
                write_json(stage / fetch.RECEIPT, expected)
        result[role] = str(folder)
    if rows is not None:
        encoders = staging.tokenizers([base, _raw(pins[slug]), *result.values()])
        check_vocabulary(encoders, ALIASES)
        for text in staging.prompts(rows):
            ids = staging.matching_tokens(encoders, text, native=_messages(text), date=None)
            if any(i in ALIASES or not 0 <= i < 65536 for i in ids):
                raise ValueError("LFM2 inputs contain out-of-range or reserved tokens")
    return result


def check_vocabulary(encoders, aliases):
    # Five unused multimodal aliases may replace five reserved LFM2 tokens.
    # No text token may change, and the aliases must be skipped on output.
    reference = encoders[0].get_vocab()
    for tok in encoders:
        vocab = tok.get_vocab()
        if (
            len(reference) != len(vocab)
            or any(vocab.get(t) != i for t, i in reference.items() if i not in aliases)
            or (aliases and tok.decode(sorted(aliases), skip_special_tokens=True))
        ):
            raise ValueError("Changed vocabulary")


if __name__ == "__main__":
    staging.cli(__doc__, SLUGS, models)
