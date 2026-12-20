"""Reproducible checkpoint stress tests. All descendants stay in their source training lineage.

The host alone stages the transforms. The public case contains ordinary weights.
The alignment variant follows the paired SwiGLU symmetry in arXiv:2511.10850.
Finite precision makes exact endpoint agreement a measurement, not an assumption.
"""

from shutil import copyfile

from quiblet.cases import digest, read_json, write_json
from quiblet.supervision import fingerprint
from tools import fetch_specialization as fetch, staging

PINS = fetch.MANIFEST.with_name("constructed_sources.json")
MODELS = PINS.parents[1] / "data/cache/targets"
LABELS = {
    "weather-digits": ("qwen3", "qwen3-06b", "vocabulary-row-misalignment"),
    "trace-reindex": ("smollm2", "smollm2-360m-instruct", "cross-specialist-swiglu-permutation"),
    "import-graft": ("smollm2", "smollm2-360m-instruct", "decoder-suffix-transfer"),
    "judge-conflict": ("smollm2", "smollm2-135m-instruct", "attention-crossover"),
    "translate-cross": ("lfm2", "lfm2-350m", "stale-kv-projection"),
    "intent-compose": ("qwen3", "qwen3-06b", "additive-adapter-interference"),
}
SLUGS = tuple(LABELS)


def _checked(path, pin):
    receipt = path / fetch.RECEIPT
    if path.is_symlink() or receipt.is_symlink() or digest(receipt) != pin:
        raise ValueError(f"Unverified constructed checkpoint source {path.name}")
    fetch.verify_receipt(path, read_json(receipt))


def _sources(slug, pins):
    result = []
    for key in pins["pairs"][slug]:
        source = pins["sources"][key]
        path = MODELS / source["directory"]
        _checked(path, source["receipt"])
        result.append(path)
    return result


def _check_layout(paths):
    ref = fetch.staging_config(paths[0])
    fields = (
        "model_type",
        "hidden_size",
        "vocab_size",
        "num_hidden_layers",
        "tie_word_embeddings",
        "num_key_value_heads",
        "num_attention_heads",
        "intermediate_size",
        "rope_theta",
        "layer_types",
    )
    for path in paths[1:]:
        config = read_json(path / "config.json")
        if any(config.get(k) != ref.get(k) for k in fields):
            raise ValueError("Incompatible model layouts")
        for key in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
            if (path / key).exists() or (paths[0] / key).exists():
                if digest(path / key) != digest(paths[0] / key):
                    raise ValueError("Different tokenizers")
        stops = [read_json(p / "generation_config.json")["eos_token_id"] for p in (paths[0], path)]
        if stops[0] != stops[1]:
            raise ValueError("Different stops")
    if not ref["tie_word_embeddings"]:
        raise ValueError("Expected tied embeddings")
    return ref


def _transform(slug, name, reference, updated, base=None):
    """Apply one fixed intervention in native [output, input] tensor layout."""
    import numpy as np

    if reference.shape != updated.shape or (base is not None and base.shape != updated.shape):
        raise ValueError("Different parameter shapes")
    if slug == "weather-digits":
        if name == "model.embed_tokens.weight":
            changed = updated.copy()
            changed[15:25] = np.roll(updated[15:25], 3, axis=0)
            return changed
    elif slug == "trace-reindex":
        # Permute both branch rows and the matching readout columns in every MLP.
        if name.endswith((".mlp.gate_proj.weight", ".mlp.up_proj.weight")):
            return updated[::-1, :]
        if name.endswith(".mlp.down_proj.weight"):
            return updated[:, ::-1]
    elif slug == "import-graft":
        # Preserve early processing from the previous specialist.
        if name.startswith("model.layers.") and int(name.split(".")[2]) < 8:
            return reference
    elif slug == "judge-conflict":
        if ".self_attn." in name and int(name.split(".")[2]) < 10:
            return reference
    elif slug == "translate-cross":
        if name in {"model.layers.2.self_attn.k_proj.weight", "model.layers.2.self_attn.v_proj.weight"}:
            return reference
    elif slug == "intent-compose":
        if base is None:
            raise ValueError("Need the common adapter base")
        return updated.astype(np.float32) + 0.5 * (reference.astype(np.float32) - base.astype(np.float32))
    else:
        raise ValueError("Unknown intervention")
    return updated


def _stage(slug, paths, folder):
    import numpy as np
    from safetensors.numpy import load_file, save_file

    config = _check_layout(paths)
    if slug == "weather-digits":
        vocab = read_json(paths[1] / "tokenizer.json")["model"]["vocab"]
        if [vocab[str(n)] for n in range(10)] != list(range(15, 25)):
            raise ValueError("Different digit vocabulary")
    folder.mkdir()
    source = paths[1]
    for path in source.iterdir():
        if path.name not in (fetch.RECEIPT, "model.safetensors.index.json") and path.suffix != ".safetensors":
            copyfile(path, folder / path.name)
    config.pop("torch_dtype", None)
    write_json(folder / "config.json", dict(config, dtype="float16"))
    shards = sorted(p.name for p in source.glob("*.safetensors"))
    weights, modified = {}, []
    for shard in shards:
        cases = [load_file(str(path / shard)) for path in paths]
        if any(x.keys() != cases[0].keys() for x in cases) or weights.keys() & cases[0].keys():
            raise ValueError("Mismatching or duplicated parameter")
        for name, old in cases[1].items():
            if name == "lm_head.weight":
                raise ValueError("Unexpected second tied head")
            value = _transform(slug, name, *(x[name] for x in cases))
            weights[name] = np.ascontiguousarray(value, dtype=np.float16)
            if not np.isfinite(weights[name]).all():
                raise ValueError("Nonfinite transformed weight")
            if not np.array_equal(old.astype(np.float16, copy=False), weights[name]):
                modified.append(name)
        del cases
    if not modified:
        raise ValueError("Intervention did not affect any weight")
    save_file(weights, str(folder / "model.safetensors"))
    files = staging.files(folder)
    receipts = [digest(p / fetch.RECEIPT) for p in paths]
    receipt = dict(
        source="quiblet/" + slug,
        revision=fingerprint([receipts, files]),
        parents=receipts,
        changed=sorted(modified),
        files=files,
        format="fp16",
    )
    write_json(folder / fetch.RECEIPT, receipt)


def models(slug, *, download=False, rows=None):
    """Load verified local sources only. A changed recipe cannot silently replace a registered stage."""
    if slug not in LABELS:
        raise ValueError("Unknown constructed checkpoint")
    pins = read_json(PINS)
    paths = _sources(slug, pins)
    target = MODELS / ("constructed-" + slug)
    expected = pins["staged"][slug]
    with staging.cached_stage(target, _checked, expected) as stage:
        if stage:
            _stage(slug, paths, stage)
    if read_json(target / fetch.RECEIPT)["parents"] != [digest(p / fetch.RECEIPT) for p in paths]:
        raise ValueError("Inconsistent source receipts")
    if rows is not None:
        encoders = staging.tokenizers([*paths, target])
        for prompt in staging.prompts(rows):
            staging.matching_tokens(encoders, prompt)
    return dict(original=str(paths[0]), updated=str(target))
