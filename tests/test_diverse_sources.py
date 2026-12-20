"""Verify specialist provenance and the matched native conversation interface."""

import re

import pytest

from quiblet_fixtures.checkpoints import tokenizer
from tools import diverse_sources as sources


def test_all_derived_checkpoints_have_pinned_sources():
    metadata = sources.read_json(sources.PINS)
    pins = sources._pins()
    required = (set(sources.PARENTS) | set(sources.PARENTS.values())) - {"enjp"}
    assert required == set(metadata["staged"])
    for key in required:
        pin = pins[key]
        assert re.fullmatch(r"[a-f0-9]{40}", pin["revision"])
        assert re.fullmatch(r"[a-f0-9]{64}", metadata["staged"][key])
        assert {"tokenizer.json", "config.json", "model.safetensors"} <= pin["files"].keys()
        for info in pin["files"].values():
            assert info["bytes"] > 0 and re.fullmatch(r"[a-f0-9]{64}", info["sha256"])
    assert sources.PARENTS["emotion"] == sources.PARENTS["retention"] == "judge"
    assert sources.LABELS["emotion"][:2] == sources.LABELS["retention"][:2]
    with pytest.raises(ValueError):
        sources.models("unknown")


def test_packed_history_and_native_roles_render_identically():
    render = "{% for m in messages %}{{m.role}} {{m.content}} {% endfor %}"
    vocab = "unk user assistant system Copy Compute Correct?"
    native = tokenizer(vocab, render)
    wrapped = tokenizer(vocab, sources.liquid.PREAMBLE + sources._JUDGE + render)
    encoders = [native, native, wrapped, wrapped]
    prompts = (
        "Copy the exact identifier.",
        sources.liquid.prompt("Choose an emotion.", "I was nervous."),
        "[User]\nCompute 2 + 3\n\n[Assistant]\nprint(2+3)\n\n[User]\nCorrect?",
    )
    for prompt in prompts:
        messages = sources._judge_messages(prompt)
        packed = [dict(role="user", content=prompt)]
        assert wrapped.apply_chat_template(packed, tokenize=False) == native.apply_chat_template(
            messages, tokenize=False
        )

    rows = [dict(prompt=p) for p in prompts]
    sources._verify_prompts("emotion", encoders, rows)
    with pytest.raises(ValueError, match="Missing"):
        sources._verify_prompts("emotion", encoders, [])
    with pytest.raises(ValueError, match="Different"):
        sources._verify_prompts("emotion", [native] * 4, rows)
    wrapped.add_tokens(["new"])
    with pytest.raises(ValueError, match="vocabulary"):
        sources._verify_prompts("emotion", encoders, rows)

    for bad in (
        "[User]\nmissing second turn",
        "[User]\nA\n\n[Assistant]\n\n\n[User]\nC",
        "[User]\nA\n\n[Assistant]\nB\n\n[User]\nC<|im_end|>",
    ):
        with pytest.raises(ValueError):
            sources._judge_messages(bad)
