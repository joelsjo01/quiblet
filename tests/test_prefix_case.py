"""Real cache computations with tiny random models; no downloaded checkpoints."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from quiblet.prefix_case import (UPSTREAM_METHODS, ForwardMeter, compare_logits, evaluate_arm,
                                prefill_override, uncached_reference, run)
from quiblet.targets import tensor_digest


@pytest.fixture
def model():
    torch.manual_seed(17)
    return GPT2LMHeadModel(GPT2Config(vocab_size=97, n_embd=32, n_layer=2, n_head=4,
                                     n_positions=128, bos_token_id=1, eos_token_id=None,
                                     attn_implementation="eager")).eval()


SCHEDULE = {"prompt": 17, "prefix": 10, "chunk": 4, "teacher": 3}
TOKENS = torch.arange(1, 22)[None]
TOLERANCE = {"atol": 1e-4, "rtol": 1e-5}


def test_embedded_methods_are_exact_pinned_upstream_sources():
    config = json.loads(Path("configs/prefix_cache.json").read_text())
    for role, source in UPSTREAM_METHODS.items():
        assert hashlib.sha256(source.encode()).hexdigest() == config["sources"][role]["method_sha256"]


@pytest.mark.parametrize("implementation", ["buggy", "fixed", "current"])
@pytest.mark.parametrize("reuse,chunked", [(False, False), (False, True), (True, False), (True, True)])
def test_full_panel_reproduces_only_the_documented_bad_condition(model, implementation, reuse, chunked):
    expected = uncached_reference(model, TOKENS, SCHEDULE["prompt"], SCHEDULE["teacher"])
    initial = tensor_digest(model.state_dict())
    with ForwardMeter(model) as meter:
        observed, lengths = evaluate_arm(model, TOKENS, **SCHEDULE, implementation=implementation,
                                         reuse=reuse, chunked=chunked, meter=meter)
    bad = implementation == "buggy" and reuse and chunked
    assert compare_logits(observed, expected, **TOLERANCE)["within_tolerance"] is not bad
    assert lengths == [n + (10 if bad else 0) for n in (17, 18, 19)]
    assert meter.costs()["input_tokens"] == sum(lengths)
    phases = meter.costs()["by_phase"]
    assert phases.get("prefix_build", {}).get("input_tokens", 0) == (30 if reuse else 0)
    assert phases["continuation_prefill"]["input_tokens"] == sum(lengths) - (30 if reuse else 0)
    assert all(e["completed"] for e in meter.events)
    assert "_prefill" not in model.__dict__
    assert tensor_digest(model.state_dict()) == initial


def test_suffix_only_fixes_length_but_not_positions(model):
    expected = uncached_reference(model, TOKENS, 17, 3)
    for implementation in ("buggy", "fixed", "current"):
        with ForwardMeter(model) as meter:
            observed, lengths = evaluate_arm(model, TOKENS, **SCHEDULE, implementation=implementation,
                                             reuse=True, chunked=True, input_form="suffix")
        assert lengths == [17, 18, 19]
        assert meter.costs()["input_tokens"] == 54
        assert compare_logits(observed, expected, **TOLERANCE)["within_tolerance"] is (implementation != "buggy")


def test_fixed_port_matches_current_and_query_order_does_not_leak_state(model):
    reference = uncached_reference(model, TOKENS, 17, 3)
    current, _ = evaluate_arm(model, TOKENS, **SCHEDULE, implementation="current", reuse=True, chunked=True)
    evaluate_arm(model, TOKENS, **SCHEDULE, implementation="buggy", reuse=True, chunked=True)
    fixed, _ = evaluate_arm(model, TOKENS, **SCHEDULE, implementation="fixed", reuse=True, chunked=True)
    np.testing.assert_array_equal(current, fixed)
    np.testing.assert_array_equal(reference, uncached_reference(model, TOKENS, 17, 3))


def test_exception_restores_prefill_rng_dynamo_and_existing_override(model):
    previous = model._prefill
    model._prefill = previous
    rng = torch.get_rng_state().clone()
    cache_limit = torch._dynamo.config.cache_size_limit
    with pytest.raises(RuntimeError, match="intentional"):
        with prefill_override(model, "buggy"):
            torch.rand(7)
            torch._dynamo.config.cache_size_limit = 123
            raise RuntimeError("intentional cleanup")
    assert model._prefill is previous
    assert torch.equal(torch.get_rng_state(), rng)
    assert torch._dynamo.config.cache_size_limit == cache_limit


def test_reject_short_prose_instead_of_padding_or_repeating(model):
    with pytest.raises(ValueError, match="prose"):
        evaluate_arm(model, TOKENS[:, :18], **SCHEDULE, implementation="fixed", reuse=True, chunked=True)


def test_oracle_ignores_future_teacher_tokens_causally(model):
    reference = uncached_reference(model, TOKENS, 17, 3)
    changed = TOKENS.clone()
    changed[:, 17:] = 80
    altered = uncached_reference(model, changed, 17, 3)
    np.testing.assert_array_equal(reference[0], altered[0])
    assert not np.allclose(reference[1:], altered[1:])


def mock_acquired_case(tmp_path, monkeypatch, model):
    """Substitute tiny checkpoint/tokenization only; execute the real study."""
    from quiblet import prefix_case
    config = json.loads(Path("configs/prefix_cache.json").read_text())
    config["model"]["files"] = []
    config["sources"] = {}
    config["examples"] = [{"id": "independent-fixture", "split": "check", "text": "Frozen synthetic fixture",
                           **SCHEDULE}]
    manifest = {"config": config, "interpretation": "Tiny fixture"}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    class Tokenizer:
        def __call__(self, *args, **kwargs):
            return {"input_ids": TOKENS.clone()}
    monkeypatch.setattr(prefix_case.AutoTokenizer, "from_pretrained", lambda *a, **k: Tokenizer())
    monkeypatch.setattr(prefix_case.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: model)
    return tmp_path / "report.json"


def test_integrated_tiny_case_writes_raw_values_remedy_results_and_complete_costs(tmp_path, monkeypatch, model):
    output = mock_acquired_case(tmp_path, monkeypatch, model)
    report = run(tmp_path, output)
    assert report["phase"] == "complete"
    record = report["records"][0]
    assert record["failure_reproduced"] and record["healthy_controls_valid"]
    assert record["verified_remedies"] == {
        "targeted_fix": True, "disable_chunk": True,
        "rebuild_without_prefix_reuse": True, "naive_suffix_only": False,
    }
    assert record["arms"]["buggy_reuse_chunk"]["extra_input_tokens"] == 30
    assert record["arms"]["fixed_reuse_chunk"]["extra_input_tokens"] == 0
    phases = record["arms"]["fixed_reuse_chunk"]["costs"]["by_phase"]
    assert phases["prefix_build"]["input_tokens"] == 30
    assert phases["continuation_prefill"]["input_tokens"] == 24
    assert sum(e["input_tokens"] for e in report["forward_trace"]) == report["total_costs"]["input_tokens"]
    assert report["weights_unchanged"] and report["method_restored"]
    with np.load(output.with_suffix(".logits.npz")) as data:
        assert data["independent-fixture/reference"].shape == (3, 97)
        assert len(data.files) == 17


def test_shared_wrong_fixed_and_current_cannot_pass_independent_oracle(tmp_path, monkeypatch, model):
    from quiblet import prefix_case
    output = mock_acquired_case(tmp_path, monkeypatch, model)
    original = prefix_case.uncached_reference
    monkeypatch.setattr(prefix_case, "uncached_reference", lambda *a, **k: original(*a, **k) + 0.5)
    with pytest.raises(AssertionError, match="healthy-control"):
        run(tmp_path, output)
    report = json.loads(output.read_text())
    assert report["phase"] == "failed"
    assert report["records"][0]["fixed_matches_current"]
    assert not report["records"][0]["healthy_controls_valid"]
    assert not any(report["records"][0]["verified_remedies"].values())


def test_failed_forward_is_charged_and_partial_results_are_preserved(tmp_path, monkeypatch, model):
    output = mock_acquired_case(tmp_path, monkeypatch, model)
    original = model.forward
    calls = 0
    def fail_later(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 6:
            raise RuntimeError("intentional target failure")
        return original(*args, **kwargs)
    monkeypatch.setattr(model, "forward", fail_later)
    with pytest.raises(RuntimeError, match="target failure"):
        run(tmp_path, output)
    report = json.loads(output.read_text())
    assert report["phase"] == "failed"
    assert report["total_costs"]["forward_calls"] == 6
    assert report["forward_trace"][-1]["completed"] is False
    assert report["active_arm"] == "buggy_fresh_chunk"
    assert "buggy_fresh_whole" in report["records"][0]["arms"]
    assert "_prefill" not in model.__dict__
