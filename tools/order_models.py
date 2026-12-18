"""Verify and stage a matched FP16 Qwen3 pair for the order study."""
from pathlib import Path
from tempfile import TemporaryDirectory

from quiblet.cases import digest, publish_json, read_json, write_json
from tools import arithmetic_screen, fetch_specialization as fetch

BASE_PINS = fetch.ARITHMETIC
PINS = BASE_PINS.with_name("qwen3_orders.json")
MODELS = arithmetic_screen.MODELS
DATE = "26 Jul 2024"


def _sources():
    base = read_json(BASE_PINS)["models"]["original"]
    adapter = read_json(PINS)
    return [(MODELS / pin["source"].split("/")[-1], pin) for pin in (base, adapter)]


def retrieve():
    """Fetch missing inputs only. The adapter lives in a repository subdirectory."""
    (base, original), (folder, adapter) = _sources()
    fetch._checkpoint(base, original)
    if not folder.exists() and not folder.is_symlink():
        url = (f"https://huggingface.co/{adapter['source']}/resolve/{adapter['revision']}"
               f"/{adapter['subfolder']}")
        with TemporaryDirectory(dir=folder.parent) as tmp:
            target = Path(tmp) / folder.name
            target.mkdir()
            for name, spec in adapter["files"].items():
                if Path(name).name != name or name.startswith("."):
                    raise ValueError(f"Unexpected adapter file: {name}")
                fetch._download(f"{url}/{name}", target / name, spec)
            write_json(target / fetch.RECEIPT, adapter)
            fetch.verify_receipt(target, adapter)
            target.rename(folder)
    fetch.verify_receipt(folder, adapter)


def _finish(folder, source, pin, used, template):
    """Make the causal checkpoint visible to MLX and record the actual staged files."""
    expected = {**pin, "files": {k: {"sha256": v["sha256"]} for k, v in pin["files"].items()}}
    if any(used.get(k) != v for k, v in expected.items()):
        raise ValueError("Staged sources differ from the pinned files")
    path = folder / "model.safetensors.index.json"
    index = read_json(path)
    shards = index["weight_map"]
    names = {name: name.replace("weights-", "model-", 1) for name in shards.values()}
    for old, new in names.items():
        (folder / old).rename(folder / new)
    index["weight_map"] = {k: names[name] for k, name in shards.items()}
    write_json(path, index)
    # The catalog calls the default template without passing enable_thinking.
    config = folder / "tokenizer_config.json"
    settings = read_json(config)
    settings.pop("chat_template", None)
    write_json(config, settings)
    (folder / "chat_template.jinja").write_bytes(("{% set enable_thinking = false %}" + template).encode())
    files = {p.name: {"bytes": p.stat().st_size, "sha256": digest(p)} for p in folder.iterdir()}
    publish_json(folder / fetch.RECEIPT, {**used, "files": files, "derived_from": digest(source / fetch.RECEIPT),
                                          "enable_thinking": False})


def stage(root, rows):
    """Build both checkpoints offline and compare the native and staged token streams."""
    from transformers import AutoTokenizer
    from quiblet import causal_case

    if (root / "models").exists() or (root / "models").is_symlink():
        raise FileExistsError(root / "models")
    sources = _sources()
    for path, pin in sources:
        fetch.verify_receipt(path, pin)
    (base, _), (adapter, _) = sources
    native = [AutoTokenizer.from_pretrained(p, local_files_only=True) for p in (base, adapter)]
    if native[0].get_vocab() != native[1].get_vocab() or native[0].chat_template != native[1].chat_template:
        raise ValueError("Different source vocabularies or templates")
    # Qwen3 has padded embedding rows beyond the tokenizer's last ID.
    width = read_json(base / "config.json")["vocab_size"]
    root.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=root) as tmp:
        models = Path(tmp) / "models"
        models.mkdir()
        original, params = causal_case._stage_checkpoint(base, models / "original", vocabulary=width)
        updated, merged = causal_case._stage_lora(adapter, models / "updated", base, original, params, width)
        if params != merged:
            raise ValueError("LoRA changed the checkpoint layout")
        staged = []
        for role, (source, pin), used in zip(("original", "updated"), sources, (original, updated), strict=True):
            folder = models / role
            _finish(folder, source, pin, used, native[0].chat_template)
            staged.append(AutoTokenizer.from_pretrained(folder, local_files_only=True))
        seen, tokens = set(), {}
        for row in rows:
            messages = [{"role": "user", "content": row["prompt"]}]
            ids = arithmetic_screen._render(native, messages, DATE)
            if not row["prompt"] or row.get("system") or row["id"] in tokens or tuple(ids) in seen:
                raise ValueError("Expected distinct user-only prompts and IDs")
            if any(t.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                         date_string=DATE, return_dict=False) != ids for t in staged):
                raise ValueError("Staged token inputs differ from native non-thinking prompts")
            seen.add(tuple(ids))
            tokens[row["id"]] = ids
        if not tokens:
            raise ValueError("No user prompts")
        models.rename(root / "models")
    return tokens
