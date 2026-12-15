"""Check prefix choices and receipts on CPU. The MLX probe checks the actual residuals."""

import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def shared_prefill(monkeypatch):
    # Load only this isolated worker module, with a list in place of device state.
    for name in ("mlx", "mlx.core", "mlx.nn", "mlx.optimizers", "mlx.utils", "mlx_lm",
                 "mlx_lm.generate", "mlx_lm.models", "mlx_lm.models.cache", "quiblet.learning.adapter"):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    path = Path(__file__).resolve().parents[1] / "quiblet/learning/update.py"
    spec = importlib.util.spec_from_file_location("quiblet.learning._prefix_fixture", path)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    worker.save_prompt_cache = lambda path, cache: Path(path).write_text(json.dumps(cache))
    worker.load_prompt_cache = lambda path: json.loads(Path(path).read_text())
    return worker.SharedPrefill


def test_rebuild_behind_latest_uses_shorter_exact_opening(tmp_path, shared_prefill):
    prompts = [[1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
               [1, 2, 3, 4, 5, 0, 7, 8], [1, 2, 3, 4, 5, 0, 1, 2]]
    prefix = shared_prefill(tmp_path, prompts, 2)
    model = MagicMock()
    model.make_cache.side_effect = list
    hits = []
    for i, prompt in enumerate(prompts):
        following = prompts[i + 1] if i + 1 < len(prompts) else ()
        cache, n = prefix.start(prompt, following, 2, model)
        assert cache == prompt[:n] and n < len(prompt)
        hits.append((prefix.loaded, n))
        for start in range(n, len(prompt), 2):
            cache.extend(prompt[start:start + 2])
            prefix.store(prompt, cache, len(cache))
    assert hits == [(None, 0), ("latest", 8), ("opening", 4), ("latest", 6)]
    assert model.make_cache.call_count == 1
    assert prefix.start([1, 2, 3, 4], (), 2, model) == ([], 0)
    assert prefix.start([0, 2, 3, 4, 5], (), 2, model) == ([], 0)
    (tmp_path / "opening.safetensors").write_text("[]")
    with pytest.raises(ValueError, match="prefix changed"):
        prefix.start(prompts[0], (), 2, model)
