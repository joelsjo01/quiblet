"""Conversation, channel and exact-loop evidence tests without model execution."""

import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from quiblet import investigator as inv


LOOP = {"min_copies": 8, "min_repeated_tokens": 256, "max_period_tokens": 512}
CODE = "def investigate(api):\n    return {'patch_id': 'unchanged'}\n"
BLOCK = "```python\n" + CODE + "```"


def test_prepare_messages_preserves_exact_multiturn_conversation_and_identity(tmp_path):
    config = tmp_path / "config.json"
    inv.write(config, {"generation_policy": "native_context", "response_mode": "interactive"})
    conversation = [
        {"role": "system", "content": "Keep original spaces.  \n"},
        {"role": "user", "content": "Investigate café\n```literal```"},
        {"role": "assistant", "content": BLOCK},
        {"role": "user", "content": "Actual failure: KeyError('patch_id')\nRevise."},
    ]
    original = json.loads(json.dumps(conversation))
    output = tmp_path / "protocol.json"
    inv.prepare_messages(config, conversation, output)
    protocol = inv.read(output)
    assert protocol["messages"] == conversation == original
    assert protocol["config"] == inv.read(config)
    assert protocol["config_sha256"] == inv.sha(config)
    assert protocol["generator_sha256"] == inv.sha(inv.__file__)
    encoded = json.dumps(conversation, sort_keys=True, ensure_ascii=False,
                         separators=(",", ":")).encode("utf-8")
    assert protocol["messages_sha256"] == hashlib.sha256(encoded).hexdigest()
    with pytest.raises(FileExistsError):
        inv.prepare_messages(config, conversation, output)


@pytest.mark.parametrize("conversation", [[], {}, ["hello"], [{"role": "user", "content": None}],
                                          [{"role": "arbitrary", "content": "hi"}]])
def test_prepare_rejects_invalid_conversation_without_output(tmp_path, conversation):
    config = tmp_path / "config.json"
    inv.write(config, {})
    with pytest.raises(ValueError):
        inv.prepare_messages(config, conversation, tmp_path / "protocol.json")
    assert not (tmp_path / "protocol.json").exists()


@pytest.mark.parametrize("kind,thinking,prefix,terminal", [
    ("qwen", True, "private reasoning</think>\n", "<|im_end|>"),
    ("gemma", True, "<|channel>thought\nprivate reasoning<channel|>\n", "<turn|>"),
    ("qwen", False, "", "<|endoftext|>"), ("gemma", False, "", "<eos>"),
])
def test_extract_final_returns_only_final_channel_even_when_not_valid_code(kind, thinking, prefix, terminal):
    assert inv.extract_final(prefix + "  FINISH\n" + terminal, kind, "stop", thinking) == "FINISH"
    assert inv.extract_final(prefix + "invalid code here" + terminal, kind, "stop", thinking) == "invalid code here"
    for reason in ("length", "repetition", None):
        with pytest.raises(ValueError):
            inv.extract_final(prefix + BLOCK + terminal, kind, reason, thinking)


@pytest.mark.parametrize("final,action", [
    ("FINISH", {"action": "finish"}),
    ('{"action":"finish","revision":0}', {"action": "finish", "revision": 0}),
    ('{"action":"inspect","revision":3,"case":"m3-m4","call":0}',
     {"action": "inspect", "revision": 3, "case": "m3-m4", "call": 0}),
    (BLOCK, None),
])
def test_interactive_actions_are_explicit_and_bounded(final, action):
    assert inv.interactive_action(final) == action


@pytest.mark.parametrize("final", [
    '{"action":"finish"}', '{"action":"finish","revision":-1}',
    '{"action":"finish","revision":true}', '{"action":"finish","revision":0.0}',
    '{"action":"finish","revision":0,"extra":1}',
    '{"action":"finish","revision":0,"revision":1}',
    '{"action":"inspect","revision":0,"case":"../check","call":0}',
    '{"action":"inspect","revision":0,"case":"healthy","call":-1}',
    '{"action":"inspect","revision":0,"case":"healthy","call":true}',
    '{"action":"inspect","revision":0,"case":"healthy","call":0,"path":"x"}',
    '{"action":"run","revision":0}', '{invalid json}',
])
def test_invalid_interactive_actions_fail_closed(final):
    with pytest.raises(ValueError):
        inv.interactive_action(final)


def detect(tokens, thresholds=LOOP):
    detector = inv.ExactRepetitionDetector(thresholds, started_unix_seconds=1000.)
    for index, token in enumerate(tokens):
        evidence = detector.append(token, index / 10)
        if evidence:
            return evidence
    return None


def test_exact_loop_reports_generated_suffix_pattern_count_offsets_and_times():
    prefix = list(range(1000, 1017))
    pattern = list(range(32))
    evidence = detect(prefix + pattern * 8)
    assert evidence["period_tokens"] == 32
    assert evidence["copies"] == 8
    assert evidence["repeated_tokens"] == 256
    assert evidence["start_token"] == 17
    assert evidence["end_token_exclusive"] == 273
    assert evidence["pattern_token_ids"] == pattern
    assert evidence["start_seconds"] == 1.7
    assert evidence["detected_seconds"] == 27.2
    assert evidence["start_unix_seconds"] == 1001.7
    assert evidence["detected_unix_seconds"] == 1027.2
    assert evidence["thresholds"] == LOOP
    assert detect([1] * 255) is None
    assert detect([1] * 256)["copies"] == 256


def test_long_nonrepeating_and_near_repeating_outputs_are_not_quota_terminated():
    assert detect(list(range(4096))) is None
    assert detect(list(range(32)) * 7 + list(range(31)) + [999]) is None
    assert detect(list(range(33)) * 12,
                  {"min_copies": 8, "min_repeated_tokens": 256, "max_period_tokens": 32}) is None
    # Repeating prose-like structure with a different counter each iteration is
    # not an exact loop. This detector makes no semantic repetition claim.
    varied = [token for iteration in range(64) for token in [1, 2, 3, 100 + iteration]]
    assert detect(varied) is None


def test_streaming_detector_matches_independent_suffix_oracle():
    import random
    rng = random.Random(1729)
    thresholds = {"min_copies": 3, "min_repeated_tokens": 12, "max_period_tokens": 8}
    for _ in range(40):
        tokens = [rng.randrange(5) for _ in range(30)] + [1, 3, 2, 4] * 5
        expected = None
        for end in range(1, len(tokens) + 1):
            for period in range(1, min(8, end) + 1):
                copies = 1
                pattern = tokens[end - period:end]
                while (copies + 1) * period <= end and tokens[end - (copies + 1) * period:end - copies * period] == pattern:
                    copies += 1
                if copies >= 3 and copies * period >= 12:
                    expected = (end, period, copies)
                    break
            if expected:
                break
        actual = detect(tokens, thresholds)
        assert (actual["end_token_exclusive"], actual["period_tokens"], actual["copies"]) == expected


@pytest.mark.parametrize("thresholds", [{}, {**LOOP, "min_copies": 1}, {**LOOP, "min_copies": True},
                                       {**LOOP, "max_period_tokens": 0}, {**LOOP, "extra": 1}])
def test_invalid_loop_evidence_thresholds_are_rejected(thresholds):
    with pytest.raises(ValueError):
        inv.ExactRepetitionDetector(thresholds)


def fake_worker(tmp_path, monkeypatch, final, *, tokens=(42,), interactive=True, loop=None, fail=False):
    """Exercise the real worker with a streaming fixture and inspect durable state."""
    config = inv.read(Path(__file__).resolve().parents[1] / "configs/investigator_direct_comparison.json")
    config.update(generation_policy="native_context", mlx_memory_limit_bytes="device_recommended")
    if interactive:
        config["response_mode"] = "interactive"
    if loop is not None:
        config["exact_repetition"] = loop
    prompt = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    observed = {"consumed": 0, "closed": False}

    class Tokenizer:
        eos_token_ids = {42}
        def apply_chat_template(self, messages, **kwargs):
            assert messages == [{"role": "user", "content": "actual conversation"}]
            return [999, 998]
        def decode(self, values, **kwargs):
            return prompt if values == [999, 998] else final + "<|im_end|>"

    def stream_generate(*args, **kwargs):
        observed["before_generation"] = inv.read(tmp_path / "generation.json")
        try:
            for index, token in enumerate(tokens):
                observed["consumed"] += 1
                yield SimpleNamespace(token=token, text=str(token), generation_tokens=index + 1,
                                      prompt_tps=2., generation_tps=3., peak_memory=0.,
                                      finish_reason="stop" if index + 1 == len(tokens) else None)
                if fail:
                    raise RuntimeError("fixture interrupted stream")
        finally:
            observed["closed"] = True

    core = SimpleNamespace(set_memory_limit=lambda n: None, set_cache_limit=lambda n: None,
                           random=SimpleNamespace(seed=lambda n: None), get_peak_memory=lambda: 0,
                           device_info=lambda: {"device_name": "fixture", "max_recommended_working_set_size": 1234})
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=core))
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    monkeypatch.setitem(sys.modules, "mlx_lm", SimpleNamespace(load=lambda *a, **k: (None, Tokenizer()), stream_generate=stream_generate))
    monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", SimpleNamespace(make_sampler=lambda **k: None))
    monkeypatch.setattr(inv.importlib.metadata, "version", lambda name: "fixture")
    inv.write(tmp_path / "config.json", {"max_position_embeddings": 262144})
    request = tmp_path / "request.json"
    inv.write(request, {"protocol": {"config": config, "messages": [{"role": "user", "content": "actual conversation"}]},
                        "seed": 0, "kind": "qwen", "model_directory": str(tmp_path)})
    return inv.worker(request), observed


@pytest.mark.parametrize("final,status,action", [
    ("FINISH", "finished", {"action": "finish"}),
    ('{"action":"finish","revision":2}', "finished", {"action": "finish", "revision": 2}),
    ('{"action":"inspect","revision":0,"case":"healthy","call":5}', "inspection_requested",
     {"action": "inspect", "revision": 0, "case": "healthy", "call": 5}),
    (BLOCK, "program_ready", None),
])
def test_worker_interactive_outputs_and_pre_generation_device_context_persistence(tmp_path, monkeypatch, final, status, action):
    result, observed = fake_worker(tmp_path, monkeypatch, final)
    assert result["status"] == status
    assert result.get("action") == action
    assert result["final_response"] == final
    assert (tmp_path / "final-response.txt").read_text() == final
    assert result["final_response_sha256"] == inv.sha(tmp_path / "final-response.txt")
    assert (tmp_path / "program.py").exists() == (status == "program_ready")
    before = observed["before_generation"]
    assert before["phase"] == "generating"
    assert before["device_info"]["device_name"] == "fixture"
    assert before["max_output_tokens"] == 262142
    assert before["max_context_tokens"] == 262144
    assert before["prompt_tokens"] == 2
    assert before["mlx_memory_limit_bytes"] == 1234
    assert before["generation_started_unix_seconds"] >= before["started_unix_seconds"]
    assert before["request_sha256"] == inv.sha(tmp_path / "request.json")


@pytest.mark.parametrize("final", ["```python\ndef investigate(api)\n    pass\n```", "not a valid program",
                                   '{"action":"finish","revision":false}'])
def test_worker_saves_invalid_natural_final_answer_for_feedback(tmp_path, monkeypatch, final):
    result, _ = fake_worker(tmp_path, monkeypatch, final)
    assert result["status"] == "generated"
    assert result["final_response"] == final
    assert result["extraction_error"]
    assert (tmp_path / "final-response.txt").read_text() == final
    assert not (tmp_path / "program.py").exists()


def test_historical_program_mode_does_not_accept_finish(tmp_path, monkeypatch):
    result, _ = fake_worker(tmp_path, monkeypatch, "FINISH", interactive=False)
    assert result["status"] == "generated"
    assert "action" not in result
    assert result["extraction_error"]


def test_worker_aborts_exact_loop_and_retains_all_generated_tokens_without_program(tmp_path, monkeypatch):
    result, observed = fake_worker(tmp_path, monkeypatch, BLOCK, tokens=tuple(range(32)) * 20, loop=LOOP)
    assert result["status"] == "generated"
    assert result["finish_reason"] == "repetition"
    assert result["repetition"]["pattern_token_ids"] == list(range(32))
    assert result["generation_tokens"] == result["recorded_generation_tokens"] == observed["consumed"] == 256
    assert observed["closed"]
    assert len(inv.read(tmp_path / "response-tokens.json")) == 256
    assert len((tmp_path / "tokens.jsonl").read_text().splitlines()) == 256
    assert (tmp_path / "raw-response.txt").exists()
    assert not (tmp_path / "program.py").exists()
    assert not (tmp_path / "final-response.txt").exists()


def test_worker_stream_error_retains_partial_tokens_raw_text_and_metadata(tmp_path, monkeypatch):
    result, observed = fake_worker(tmp_path, monkeypatch, "partial", tokens=(8, 9), fail=True)
    assert result["status"] == "error"
    assert "fixture interrupted stream" in result["error"]
    assert result["recorded_generation_tokens"] == result["generation_tokens"] == 1
    assert inv.read(tmp_path / "response-tokens.json") == [8]
    assert (tmp_path / "raw-response.txt").read_text() == "partial<|im_end|>"
    assert result["device_info"]["device_name"] == "fixture"
    assert observed["closed"]
