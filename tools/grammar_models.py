"""Stage Gemma's tied parent and untied grammar update in a shared FP16 layout."""
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from quiblet.cases import digest, publish_json, read_json, write_json
from tools import fetch_specialization as fetch

PINS = fetch.MANIFEST.with_name("gemma_grammar.json")
MODELS = PINS.parents[1] / "data/cache/targets"
DATE = "26 Jul 2024"
EMBEDDING = "model.embed_tokens.weight"
HEAD = "lm_head.weight"


def _sources():
    pins = read_json(PINS)
    return {role: (MODELS / pins[role]["source"].split("/")[-1], pins[role])
            for role in ("original", "updated")}


def retrieve():
    for folder, pin in _sources().values():
        fetch._checkpoint(folder, pin)


def _config(source):
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(source, local_files_only=True).to_dict()
    if (config["model_type"] != "gemma3_text" or not config["tie_word_embeddings"]
            or read_json(source / "generation_config.json")["eos_token_id"] != [1, 106]):
        raise ValueError("Unexpected Gemma model or generation settings")
    # The two exporters record different default EOS IDs. Both use both stops in generation.
    for key in ("_name_or_path", "unsloth_fixed", "eos_token_id"):
        config.pop(key, None)
    return config


def _weights(source, folder, role, config):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    with safe_open(source / "model.safetensors", framework="pt", device="cpu") as checkpoint:
        weights = {}
        for key in checkpoint.keys():
            value = checkpoint.get_tensor(key)
            weights[key] = value.half()
            if value.dtype != torch.bfloat16 or not torch.isfinite(weights[key]).all():
                raise ValueError(f"Expected BF16 weights representable as finite FP16: {key}")
    shape = (config["vocab_size"], config["hidden_size"])
    if weights[EMBEDDING].shape != shape or (HEAD in weights) != (role == "updated"):
        raise ValueError("Unexpected input embedding or output head")
    # Transformers retains both tensors when the stored head differs from the
    # embedding, even though the update's config declares them tied.
    if role == "original":
        weights[HEAD] = weights[EMBEDDING].clone()
    elif weights[HEAD].shape != shape or torch.equal(weights[HEAD], weights[EMBEDDING]):
        raise ValueError("Expected the grammar update's distinct output head")
    save_file(weights, folder / "model.safetensors", metadata={"format": "pt"})
    return {key: tuple(value.shape) for key, value in weights.items()}


def _prompts(encoders, rows, width):
    vocabulary = encoders[0].get_vocab()
    if any(t.get_vocab() != vocabulary for t in encoders[1:]):
        raise ValueError("Different token vocabularies")
    seen, tokens = set(), {}
    for row in rows:
        messages = [{"role": "user", "content": row["prompt"]}]
        streams = [t.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                         date_string=DATE, return_dict=False) for t in encoders]
        ids = streams[0]
        # Gemma's tokenizer includes an image token outside the text embedding.
        if not ids or min(ids) < 0 or max(ids) >= width or any(s != ids for s in streams[1:]):
            raise ValueError("Different or out-of-range Gemma token inputs")
        if not row["prompt"].strip() or row.get("system") or row["id"] in tokens or tuple(ids) in seen:
            raise ValueError("Expected distinct user-only prompts and IDs")
        seen.add(tuple(ids))
        tokens[row["id"]] = ids
    if not tokens:
        raise ValueError("No user prompts")
    return tokens


def stage(root, rows):
    """Verify source receipts and native prompts before publishing the two models."""
    from transformers import AutoTokenizer

    if (root / "models").exists() or (root / "models").is_symlink():
        raise FileExistsError(root / "models")
    sources = _sources()
    for path, pin in sources.values():
        fetch.verify_receipt(path, pin)
    common = sources["updated"][0]
    if _config(sources["original"][0]) != _config(common):
        raise ValueError("Gemma architectures differ")
    config = dict(read_json(common / "config.json"), tie_word_embeddings=False, dtype="float16")
    receipts = {role: digest(p / fetch.RECEIPT) for role, (p, _) in sources.items()}
    encoders = [AutoTokenizer.from_pretrained(p, local_files_only=True) for p, _ in sources.values()]
    root.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=root) as tmp:
        models = Path(tmp) / "models"
        layouts = {}
        for role, (source, pin) in sources.items():
            folder = models / role
            folder.mkdir(parents=True)
            layouts[role] = _weights(source, folder, role, config)
            write_json(folder / "config.json", config)
            for name in ("generation_config.json", "chat_template.jinja", "tokenizer.json", "tokenizer_config.json"):
                copyfile(common / name, folder / name)
            encoders.append(AutoTokenizer.from_pretrained(folder, local_files_only=True))
            files = {p.name: {"bytes": p.stat().st_size, "sha256": digest(p)} for p in folder.iterdir()}
            publish_json(folder / fetch.RECEIPT, {
                **pin, "files": files, "derived_from": receipts, "metadata_source": "updated",
                "dtype": "float16", "output_head_source": EMBEDDING if role == "original" else HEAD})
        if layouts["original"] != layouts["updated"]:
            raise ValueError("Gemma tensor layouts differ")
        tokens = _prompts(encoders, rows, config["vocab_size"])
        for path, pin in sources.values():
            fetch.verify_receipt(path, pin)
        models.rename(root / "models")
    return tokens
