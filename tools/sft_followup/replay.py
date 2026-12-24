"""Post-evaluation only. Ask each policy about the same frozen tool openings."""

import fcntl
import gc
import json
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from quiblet import investigator as gen
from quiblet.cases import verified_bytes
from tools.sft_followup.diagnostics import _PREFIX, _TEST


def openings(directory, checksum):
    """Only tokens through '<function' enter the network. The last ID is held out."""
    record = json.loads(verified_bytes(directory / "session.json", checksum))
    for i, call in enumerate(record["generations"]):
        turn = directory / f"turn-{i:03}"
        prompt = json.loads(verified_bytes(turn / "prompt-tokens.json", call["prompt_tokens_sha256"]))
        ids = json.loads(verified_bytes(turn / "response-tokens.json", call["response_tokens_sha256"]))
        pos = ids.index(_PREFIX[0])
        end = pos + len(_PREFIX)
        if tuple(ids[pos:end]) != _PREFIX or end >= len(ids):
            raise ValueError("Unexpected frozen tool header")
        for condition, prefix in (("recorded", ids[:pos]), ("empty", [198, 248069, 271])):
            tokens = prefix + ids[pos : end + 1]
            yield dict(
                turn=i + 1,
                condition=condition,
                prompt=prompt,
                tokens=tokens,
                mask=[False] * (len(tokens) - 1) + [True],
                weight=0.0,
            )


def _readout(logits, observed, sampling, suppressed):
    import mlx.core as mx

    from quiblet.learning.adapter import policy_logp

    def probability(token):
        return mx.exp(policy_logp(logits, mx.array([token]), sampling, suppressed)).item()

    scores = logits[0]
    best_other = max(scores[:_TEST].max().item(), scores[_TEST + 1 :].max().item())
    return dict(
        test_margin=scores[_TEST].item() - best_other,
        test_probability=probability(_TEST),
        recorded_branch_probability=probability(observed),
    )


def measure(job, scratch):
    import mlx.core as mx

    from quiblet.learning import update
    from quiblet.learning.adapter import Tail, load_factors

    start = time.monotonic()
    model, cfg = Path(job["model"]), job["config"]
    gen.verify_model(model, cfg["models"]["qwen"])
    mx.set_memory_limit(mx.device_info()["max_recommended_working_set_size"])
    mx.set_cache_limit(cfg["mlx_cache_limit_bytes"])
    items = list(openings(Path(job["session"]), job["session_sha256"]))
    if len(items) != 24:
        raise ValueError("Expected both contexts for every frozen turn")
    # No gradients, optimizer, rewards or new labels. Only the common frozen trunk is run.
    features = update.extract(dict(model=str(model), config=cfg, items=items), scratch)
    gc.collect()
    mx.clear_cache()
    dims = SimpleNamespace(**gen.read(model / "config.json")["text_config"])
    suppressed = gen.read(model / "generation_config.json").get("suppress_tokens", [])
    tail = Tail.load(model)
    policies = {
        name: load_factors(policy, dims) if policy["adapter"] else None
        for name, policy in job["policies"].items()
    }
    rows = []
    for item, feature in zip(items, features, strict=True):
        h = update.feature_rows(feature, dims.hidden_size, dims.vocab_size, False)["h"]
        observed = item["tokens"][-1]
        scores = {
            name: _readout(tail(params, h), observed, cfg["models"]["qwen"]["sampling"], suppressed)
            for name, params in policies.items()
        }
        rows.append(dict(turn=item["turn"], condition=item["condition"], scores=scores))
    return dict(rows=rows, seconds=time.monotonic() - start, mlx_peak_bytes=mx.get_peak_memory())


def run(path, checksum, output):
    with (output.parent / "replay.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not output.exists():
            job = json.loads(verified_bytes(path, checksum))
            with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
                report = measure(job, Path(tmp))
            gen.write(output, dict(report, job_sha256=checksum), replace=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
