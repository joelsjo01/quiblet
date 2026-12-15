"""Generate one ordered, partition-isolated catalog cohort under a frozen schedule."""

from collections import defaultdict
from pathlib import Path

from . import checkpoint_screen as screen


def _apply_patch(model, out, mx):
    from mlx.utils import tree_flatten

    patch = out / "patch.safetensors"
    if screen.digest(patch) != out.parent.name:
        raise ValueError("Frozen replacement weights changed")
    current = dict(tree_flatten(model.parameters()))
    replacements = []
    for name, value in mx.load(str(patch)).items():
        if (name not in current or value.shape != current[name].shape
                or not mx.issubdtype(value.dtype, mx.floating)):
            raise ValueError(f"Incompatible replacement weight {name}")
        value = value.astype(mx.float16)
        if not mx.all(mx.isfinite(value)).item():
            raise ValueError(f"Non-finite replacement weight {name}")
        replacements.append((name, value))
    model.load_weights(replacements, strict=False)


def worker(session, out, role, rows):
    """Keep admission order fixed. The caller chooses and commits the entire cohort."""
    session, out = Path(session), Path(out)
    if role not in ("original", "updated", "repaired"):
        raise ValueError("Unknown screen endpoint")
    if (not rows or len({r["id"] for r in rows}) != len(rows)
            or len({r["split"] for r in rows}) != 1
            or len({r.get("partition", r["split"]) for r in rows}) != 1):
        raise ValueError("Expected distinct questions from one screen partition")
    manifest = screen.read(session / "manifest.json")
    width = manifest["protocol"]["width"]
    if type(width) is not int or width not in (6, 24):
        raise ValueError("Invalid frozen screen width")
    profile = manifest["profile"]
    caps = [profile["packs"][r["pack"]]["max_tokens"] for r in rows]

    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import BatchGenerator

    mx.set_cache_limit(384 * 1024**2)
    mx.reset_peak_memory()
    model, tokenizer = load(str(screen.modeldir(profile, role)), lazy=True)
    model.set_dtype(mx.float16)
    if role == "repaired":
        _apply_patch(model, out, mx)
    mx.eval(model.parameters())
    print(screen.now(), role, "loaded", flush=True)
    generator = BatchGenerator(model, stop_tokens=[[i] for i in manifest["stop_ids"]],
                               completion_batch_size=width, prefill_batch_size=6 if width == 24 else 3,
                               prefill_step_size=256)
    try:
        ids = generator.insert([r["tokens"] for r in rows], max_tokens=caps)
        pending = dict(zip(ids, rows, strict=True))
        outputs = defaultdict(list)
        while responses := generator.next_generated():
            for response in responses:
                uid, finish = response.uid, response.finish_reason
                if finish != "stop":
                    outputs[uid].append(response.token)
                if finish:
                    row = pending.pop(uid)
                    tokens = outputs.pop(uid, [])
                    record = {k: row[k] for k in ("id", "task", "pack", "family", "split")}
                    screen.save(screen.answerfile(out, role, row), {
                        **record, "role": role, "tokens": tokens, "prompt_tokens": len(row["tokens"]),
                        "answer": tokenizer.decode(tokens, skip_special_tokens=True), "finish": finish,
                        "utc": screen.now(), "peak_gpu_bytes": mx.get_peak_memory()})
                    print(screen.now(), role, row["id"], len(tokens), finish, flush=True)
        if pending:
            raise ValueError("Incomplete screen generation")
    finally:
        generator.close()
