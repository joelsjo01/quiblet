"""One deterministic generation order per split, shared by endpoints and patches."""
from collections import defaultdict
import hashlib
from pathlib import Path
import platform

from . import checkpoint_screen as screen
from .supervision import fingerprint


def public_splits(rendered):
    """Divide development families without consulting answers; keep translations together."""
    families = defaultdict(list)
    assignments = {}
    for row in rendered:
        family, split = row["family"], row["split"]
        if split not in ("development", "heldout") or assignments.setdefault(family, split) != split:
            raise ValueError("A family must have exactly one frozen screen split")
        if split == "development":
            families[family].append(row)
    strata = defaultdict(list)
    for family, rows in families.items():
        strata[tuple(sorted({r["task"] for r in rows}))].append(family)
    result = {}
    for group in strata.values():
        ordered = sorted(group, key=lambda f: hashlib.sha256(("quiblet-fit-v1/" + f).encode()).digest())
        for i, family in enumerate(ordered):
            result[family] = "fit" if i % 2 == 0 else "verify"
    return result


def check_checkpoint(directory):
    """The pinned runner checks all listed hashes. Also reject extra model inputs."""
    receipt = directory / "quiblet-download.json"
    files = set(screen.read(receipt)["files"])
    extra = {p.name for p in directory.iterdir() if not p.name.startswith(".")} - files - {receipt.name}
    if extra or not {"config.json", "generation_config.json"} <= files:
        raise ValueError(f"Unverified checkpoint files in {directory}: {sorted(extra)}")
    config = screen.read(directory / "config.json")
    if ((directory / "hf_quant_config.json").exists()
            or any(c.get(k) is not None for c in (config, config.get("text_config") or {})
                   for k in ("quantization", "quantization_config"))):
        raise ValueError("Expected unquantized checkpoint inputs")


def cohorts(manifest, rows):
    """Keep the original order in the case. Only generation uses the sorted queues."""
    assignment = public_splits(rows)
    packs = manifest["profile"]["packs"]
    queues = {"fit": [], "verify": [], "heldout": []}
    prompts = {}
    for r in rows:
        tokens = tuple(r["tokens"])
        if not tokens or prompts.setdefault(tokens, r["family"]) != r["family"]:
            raise ValueError("Identical rendered prompts must share one question family")
        queues[assignment.get(r["family"], "heldout")].append(r)
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate screen question")
    for name, group in queues.items():
        if name != "heldout" and {r["task"] for r in group} != set(manifest["task_counts"]):
            raise ValueError(f"{name} must cover every task")
        group.sort(key=lambda r: (-packs[r["pack"]]["max_tokens"], len(r["tokens"])))
    return queues


def _small(directory, context):
    # Limit the wide queue to the measured weight class. Allow for pending
    # prefills and padding in the largest possible FP16 key/value cache.
    config = screen.read(directory / "config.json")
    weights = sum(p.stat().st_size for p in directory.glob("*.safetensors"))
    if not 0 < weights <= 1024**3 or config.get("model_type") not in {"qwen2", "llama"}:
        return False
    heads = config["num_attention_heads"]
    head_size = config.get("head_dim") or config["hidden_size"] // heads
    kv = 4 * config["num_hidden_layers"] * config.get("num_key_value_heads", heads) * head_size
    cache = ((context + 255) // 256 * 256) * 35 * kv
    return 2 * weights + 2 * cache + 512 * 1024**2 <= 8 * 1024**3


def protocol(manifest, rows):
    from . import screen_engine
    packs = manifest["profile"]["packs"]
    context = max(len(r["tokens"]) + packs[r["pack"]]["max_tokens"] for r in rows)
    small = all(_small(screen.modeldir(manifest["profile"], role), context) for role in ("original", "updated"))
    return {"version": 1, "width": 24 if small else 6,
            "engine_sha256": screen.digest(Path(screen_engine.__file__)),
            "schedule_sha256": screen.digest(Path(__file__)),
            "platform": platform.platform()}


def validate_answer(record, row, role, packs, *, graded):
    cap = packs[row["pack"]]["max_tokens"]
    tokens = record["tokens"]
    if (any(record[k] != row[k] for k in ("id", "task", "pack", "family", "split"))
            or record["role"] != role or record["prompt_tokens"] != len(row["tokens"])
            or not isinstance(record["answer"], str) or not isinstance(tokens, list)
            or any(type(t) is not int or t < 0 for t in tokens)
            or record["finish"] not in ("stop", "length") or len(tokens) > cap
            or (record["finish"] == "length") != (len(tokens) == cap)
            or ("grade" in record) != graded):
        raise ValueError("Answer does not match the frozen screen")
    if graded and any(record["grade"][k] != row[k] for k in ("id", "task")):
        raise ValueError("Grade does not match the question")


def endpoint_hashes(folder, rows, packs):
    rows = [r for r in rows if r["split"] == "development"]
    hashes = {}
    for role in ("original", "updated"):
        directory = folder / role
        expected = {screen.answerfile(folder, role, r) for r in rows}
        if directory.is_symlink() or set(directory.iterdir()) != expected:
            raise ValueError("Unexpected or missing screen endpoint files")
        hashes[role] = {}
        for row in rows:
            path = screen.answerfile(folder, role, row)
            if path.is_symlink() or not path.is_file():
                raise ValueError("Missing or linked endpoint file")
            validate_answer(screen.read(path), row, role, packs, graded=True)
            hashes[role][row["id"]] = screen.digest(path)
    return hashes


def verify(session, manifest, rows):
    expected = protocol(manifest, rows)
    if (manifest["protocol"] != expected
            or manifest["cohorts"] != {name: fingerprint(group) for name, group in cohorts(manifest, rows).items()}):
        raise ValueError("Screen protocol or batch order changed")
    for role in ("original", "updated"):
        check_checkpoint(screen.modeldir(manifest["profile"], role))
    count = sum(r["split"] == "development" for r in rows)
    status = screen.read(session / "status.json")
    if (status["status"] != "development_complete"
            or status["scored"] != {"original": count, "updated": count}
            or status["manifest_sha256"] != screen.digest(session / "manifest.json")
            or manifest["endpoints"] != endpoint_hashes(session, rows, manifest["profile"]["packs"])):
        raise ValueError("Development census incomplete or changed")
