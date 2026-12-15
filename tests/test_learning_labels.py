"""Check masked positions, the KV handoff and worker input identities without a device."""

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest


@pytest.fixture
def worker(monkeypatch):
    for name in ("mlx", "mlx.core", "mlx.nn", "mlx.optimizers", "mlx.utils", "mlx_lm",
                 "mlx_lm.generate", "mlx_lm.models", "mlx_lm.models.cache", "quiblet.learning.adapter"):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    path = Path(__file__).resolve().parents[1] / "quiblet/learning/update.py"
    spec = importlib.util.spec_from_file_location("quiblet.learning._labels_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.mx = SimpleNamespace(array=np.array, concatenate=np.concatenate, eval=lambda *_: None)
    module.save_prompt_cache = lambda path, cache: Path(path).write_text(json.dumps(vars(cache[0])))
    module.load_prompt_cache = lambda path: [SimpleNamespace(**json.loads(Path(path).read_text()))]

    def quantize(cache, quantized_kv_start, **_):
        cache[0].quantized = cache[0].state >= quantized_kv_start

    module.maybe_quantize_kv_cache = quantize
    return module


@pytest.mark.parametrize("threshold", [11, 12])
def test_sft_preserves_transition_and_mask_with_shared_prompt(worker, tmp_path, threshold):
    config = {"team": {"max_prompt_tokens": 10}, "device_context_tokens": 32, "prefill_step_size": 4,
              "models": {"qwen": {"loader": "bonsai_text"}}, "generation_policy": "native_context",
              "quantized_kv_start": threshold}
    prompts = [list(range(1, 10)), [*range(1, 9), 23]]
    prefix = worker.SharedPrefill(tmp_path, prompts, 4)
    tap = SimpleNamespace()

    def forward(ids, cache):
        # A feature identifies the token that produced it and the active KV format.
        tap.last = np.stack((ids, np.full_like(ids, cache[0].quantized)), axis=-1)
        cache[0].state += ids.shape[1]

    model = SimpleNamespace(args=SimpleNamespace(vocab_size=32), model=forward,
                            make_cache=lambda: [SimpleNamespace(state=0, quantized=False)])
    for i, prompt in enumerate(prompts):
        item = {"prompt": prompt, "tokens": list(range(10, 19)),
                "mask": [True, False, True, True, True, False, True, True, True]}
        result = worker.supervised_features(model, tap, item, config, prefix=prefix,
                                            following=prompts[1] if i == 0 else ())
        assert prefix.reused == (0 if i == 0 else 8)
        assert result["tokens"].tolist() == [10, 12, 13, 14, 16, 17, 18]
        assert result["h"][:, 0].tolist() == [prompt[-1], 11, 12, 13, 15, 16, 17]
        assert result["h"][:, 1].tolist() == [0, 0, int(threshold == 11), 1, 1, 1, 1]


@pytest.mark.parametrize("stale", ["policy", "reference", "checkpoint"])
def test_update_rejects_mixed_bases_even_on_restart(worker, tmp_path, monkeypatch, stale):
    gen = worker.gen
    monkeypatch.setattr(gen, "verify_model", lambda path, config: None)
    manifest = tmp_path / "quiblet-manifest.json"
    gen.write(manifest, gen.BONSAI)
    base = gen.sha(manifest)
    policy = {"base": base}
    job = {"model": str(tmp_path), "config": {"models": {"qwen": gen.BONSAI}},
           "policy": policy, "reference": policy}
    if stale != "checkpoint":
        job[stale] = {"base": "different"}
    path = tmp_path / "job.json"
    gen.write(path, job)
    digest = gen.sha(path)
    gen.write(tmp_path / "checkpoint.json", {
        "job_sha256": digest, "policy": {"base": "different" if stale == "checkpoint" else base,
                                        "adapter": str(tmp_path / "adapter.safetensors")},
        "optimizer": {"file": str(tmp_path / "optimizer.safetensors")}})
    monkeypatch.setattr(worker, "check_checkpoint", lambda _: pytest.fail("Stale checkpoint admitted"))
    with pytest.raises(ValueError, match="Invalid checkpoint|Update base changed"):
        worker.run(path, digest)


def test_training_tensor_identity_follows_weight_digest(tmp_path, monkeypatch):
    for name in ("mlx", "mlx.core", "mlx.nn", "mlx_lm", "mlx_lm.models",
                 "mlx_lm.models.activations", "mlx_lm.sample_utils"):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    path = Path(__file__).resolve().parents[1] / "quiblet/learning/adapter.py"
    spec = importlib.util.spec_from_file_location("quiblet.learning._adapter_fixture", path)
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    artifact = tmp_path / "adapter.safetensors"
    artifact.write_bytes(b"fixture")
    adapter.save_training_tensors(artifact, {})
    metadata = adapter.mx.save_safetensors.call_args.kwargs["metadata"]
    adapter.mx.load.return_value = ({}, metadata)
    assert adapter.load_training_tensors(artifact) == {}
    policy = {"adapter": str(artifact), "sha256": adapter.sha(artifact)}
    for stale in ({}, {"base_sha256": "different"}):
        adapter.mx.load.return_value = ({}, stale)
        with pytest.raises(ValueError, match="current base model"):
            adapter.load_factors(policy, None)
