"""Shared publication and native-token checks for local checkpoint studies."""

import argparse
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from quiblet.cases import digest, read_json, write_json

INDEX = "model.safetensors.index.json"
DATE = "26 Jul 2024"


def cli(description, slugs, models):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("slug", choices=slugs)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    print(models(args.slug, download=args.download))


@contextmanager
def cached_stage(folder, verify, *pins):
    """Yield a private build path only on a miss. Verify before use or publication."""
    if folder.is_symlink() or folder.exists():
        verify(folder, *pins)
        yield None
        return
    with TemporaryDirectory(dir=folder.parent) as tmp:
        stage = Path(tmp) / "staged"
        yield stage
        verify(stage, *pins)
        stage.rename(folder)


def files(folder):
    return {p.name: dict(bytes=p.stat().st_size, sha256=digest(p)) for p in folder.iterdir()}


def mlx_shards(source, target):
    """Rename causal-case shards and update the index MLX reads."""
    index = read_json(source / INDEX)
    shards = index["weight_map"]
    names = {name: name.replace("weights-", "model-", 1) for name in shards.values()}
    for old, new in names.items():
        (source / old).rename(target / new)
    index["weight_map"] = {key: names[old] for key, old in shards.items()}
    write_json(target / INDEX, index)


def tokenizers(paths):
    from transformers import AutoTokenizer

    return [AutoTokenizer.from_pretrained(path, local_files_only=True) for path in paths]


def prompts(rows):
    seen = False
    for row in rows:
        if row.get("system") or not row["prompt"].strip():
            raise ValueError("Expected one nonempty user message without a system field")
        seen = True
        yield row["prompt"]
    if not seen:
        raise ValueError("Missing prompts")


def matching_tokens(encoders, prompt, *, native=None, options=None, date=DATE):
    """Compare native chat calls with the single user turn received by the catalog."""
    packed = [dict(role="user", content=prompt)]
    streams = []
    for i, tok in enumerate(encoders):
        kwargs = dict(add_generation_prompt=True, return_dict=False)
        if date is not None:
            kwargs["date_string"] = date
        if i < 2 and options:
            kwargs.update(options)
        messages = native if i < 2 and native is not None else packed
        streams.append(tok.apply_chat_template(messages, tokenize=True, **kwargs))
    if not streams[0] or streams.count(streams[0]) != len(streams):
        raise ValueError("Different or empty prompt tokens")
    return streams[0]


def distinct_prompts(rows, render):
    """Keep row IDs and the actual model inputs one-to-one."""
    seen, tokens = set(), {}
    for row in rows:
        ids = render([dict(role="user", content=row["prompt"])])
        if not row["prompt"].strip() or row.get("system") or row["id"] in tokens or tuple(ids) in seen:
            raise ValueError("Expected distinct user-only prompts and IDs")
        seen.add(tuple(ids))
        tokens[row["id"]] = ids
    if not tokens:
        raise ValueError("No user prompts")
    return tokens
