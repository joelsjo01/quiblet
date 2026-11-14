"""Direct-mode continuation and sampling tests; no MLX or target model execution."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from quiblet import investigator as inv


CODE = "def investigate(api):\n    return {'patch_id': 'unchanged'}\n"
BLOCK = "```python\n" + CODE + "```"
PREFIXES = {
    ("qwen", True): "<|im_start|>user\nTask<|im_end|>\n<|im_start|>assistant\n<think>\n",
    ("qwen", False): "<|im_start|>user\nTask<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    ("gemma", True): "<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nTask<turn|>\n<|turn>model\n",
    ("gemma", False): "<bos><|turn>user\nTask<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
}


@pytest.mark.parametrize("kind,terminal", [("qwen", "<|im_end|>"), ("gemma", "<turn|>")])
def test_direct_final_is_complete_code_without_generated_reasoning(kind, terminal):
    assert inv.extract_program(BLOCK + terminal, kind, "stop", enable_thinking=False) == CODE
    with pytest.raises(ValueError):
        inv.extract_program(BLOCK + terminal, kind, "stop")


@pytest.mark.parametrize("raw,reason", [
    (BLOCK, "length"), ("<think>unfinished" + BLOCK, "stop"),
    ("reasoning</think>" + BLOCK, "stop"),
    ("<|channel>thought\nreasoning<channel|>" + BLOCK, "stop"),
    (BLOCK + "<|channel>thought", "stop"), (BLOCK + BLOCK, "stop"),
    ("```python\ndef investigate(api):\n", "stop"), ("Here is code:\n" + BLOCK, "stop"),
])
@pytest.mark.parametrize("kind", ["qwen", "gemma"])
def test_direct_mode_does_not_salvage_reasoning_or_invalid_answers(kind, raw, reason):
    with pytest.raises((ValueError, SyntaxError)):
        inv.extract_program(raw, kind, reason, enable_thinking=False)


@pytest.mark.parametrize("kind,thinking", PREFIXES)
def test_continuation_validation_accepts_only_declared_mode(kind, thinking):
    inv.validate_prompt_prefix(PREFIXES[kind, thinking], kind, thinking)
    with pytest.raises(ValueError):
        inv.validate_prompt_prefix(PREFIXES[kind, not thinking], kind, thinking)
    with pytest.raises(ValueError):
        inv.validate_prompt_prefix(PREFIXES[kind, thinking] + "premature response", kind, thinking)


@pytest.mark.parametrize("kind,thinking,prefix", [
    ("unknown", False, ""), ("qwen", "false", PREFIXES["qwen", False]),
    ("gemma", True, "<bos><|turn>user\nTask<turn|>\n<|turn>model\n"),
    ("gemma", False, "<|think|>" + PREFIXES["gemma", False]),
])
def test_invalid_or_conflicting_prompt_state_is_rejected(kind, thinking, prefix):
    with pytest.raises(ValueError):
        inv.validate_prompt_prefix(prefix, kind, thinking)


def test_presence_penalty_excludes_prompt_and_penalizes_repeats_once():
    processor = inv.make_generated_presence_penalty(1.5, prompt_length=3)
    logits = np.array([[1., 2., 3., 4., 5., -np.inf]])
    original = logits.copy()
    np.testing.assert_array_equal(processor(np.array([1, 1, 2]), logits), original)
    # Token1 appears in both prompt and answer: it counts once for its answer use.
    got = processor(np.array([1, 1, 2, 1, 3, 3, 3]), logits)
    np.testing.assert_array_equal(got, [[1., .5, 3., 2.5, 5., -np.inf]])
    np.testing.assert_array_equal(logits, original)
    # This is full generated history, not the native helper's default last20 tokens.
    history = np.array([1, 1, 2, 4] + [3] * 30)
    np.testing.assert_array_equal(processor(history, logits), [[1., 2., 3., 2.5, 3.5, -np.inf]])
    np.testing.assert_array_equal(inv.make_generated_presence_penalty(0, 3)(history, logits), original)
    with pytest.raises(ValueError, match="incomplete prompt"):
        processor(np.array([1, 2]), logits)


@pytest.mark.parametrize("penalty,prompt_length", [(float("nan"), 0), (True, 0), (-1, 0), (3, 0), (1.5, -1), (1.5, True)])
def test_invalid_presence_penalty_is_rejected(penalty, prompt_length):
    with pytest.raises(ValueError):
        inv.make_generated_presence_penalty(penalty, prompt_length)


def test_followup_preserves_cases_budget_and_model_identity():
    root = Path(__file__).resolve().parents[1]
    primary = inv.read(root / "tests/fixtures/investigator_comparison.json")
    direct = inv.read(root / "tests/fixtures/investigator_direct_comparison.json")
    assert direct["enable_thinking"] is False
    for key in primary.keys() - {"enable_thinking", "models", "interpretation"}:
        assert direct[key] == primary[key]
    assert direct["models"]["gemma"] == primary["models"]["gemma"]
    for key in ("repository", "revision"):
        assert direct["models"]["qwen"][key] == primary["models"]["qwen"][key]
    assert direct["models"]["qwen"]["sampling"] == {"temp": .7, "top_p": .8, "top_k": 20}
    assert direct["models"]["qwen"]["presence_penalty"] == 1.5


@pytest.mark.parametrize("kind", ["qwen", "gemma"])
@pytest.mark.parametrize("workspace", [False, True])
def test_worker_passes_direct_mode_and_keeps_presence_out_of_sampler(tmp_path, monkeypatch, kind, workspace):
    root = Path(__file__).resolve().parents[1]
    config = inv.read(root / "tests/fixtures/investigator_direct_comparison.json")
    response = '{"action":"research","query":"a method paper"}' if workspace else BLOCK
    if workspace:
        config['response_mode'] = 'workspace'
    observed = {}
    terminal = "<|im_end|>" if kind == "qwen" else "<turn|>"

    class Tokenizer:
        eos_token_ids = {42}
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["enable_thinking"] is False
            return [1, 2, 3]
        def decode(self, tokens, **kwargs):
            return PREFIXES[kind, False] if tokens == [1, 2, 3] else response + terminal

    def sampler(**kwargs):
        observed["sampling"] = kwargs
        return "fake-sampler"

    def generate(model, tokenizer, prompt, **kwargs):
        observed["processors"] = kwargs["logits_processors"]
        assert kwargs["sampler"] == "fake-sampler"
        yield SimpleNamespace(token=42, text=response, generation_tokens=1, prompt_tps=1.,
                              generation_tps=1., peak_memory=0., finish_reason="stop")

    core = SimpleNamespace(set_memory_limit=lambda n: None, set_cache_limit=lambda n: None,
                           random=SimpleNamespace(seed=lambda n: None), get_peak_memory=lambda: 0)
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=core))
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    monkeypatch.setitem(sys.modules, "mlx_lm", SimpleNamespace(load=lambda *a, **k: (None, Tokenizer()), stream_generate=generate))
    monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", SimpleNamespace(make_sampler=sampler))
    monkeypatch.setattr(inv.importlib.metadata, "version", lambda name: "fixture")
    request = tmp_path / "request.json"
    inv.write(tmp_path / "config.json", {"text_config": {"max_position_embeddings": 262144}})
    inv.write(request, {"protocol": {"config": config, "messages": []}, "seed": 0,
                        "kind": kind, "model_directory": str(tmp_path)})
    result = inv.worker(request)
    assert result["status"] == ('response_ready' if workspace else 'program_ready')
    if workspace:
        assert result['final_response'] == response
        assert not (tmp_path / 'program.py').exists()
    else:
        assert (tmp_path / "program.py").read_text() == CODE
    assert observed["sampling"] == config["models"][kind]["sampling"]
    if kind == "qwen":
        assert len(observed["processors"]) == 1
        got = observed["processors"][0](np.array([1, 2, 3, 4, 4]), np.zeros((1, 5)))
        np.testing.assert_array_equal(got, [[0., 0., 0., 0., -1.5]])
    else:
        assert observed["processors"] is None
