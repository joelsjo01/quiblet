"""Verify the home task schemas and native chat envelope without network or model access."""

from collections import Counter

import pytest
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast

from tools import home_sources as home


def test_distinct_complete_single_requests_and_balanced_blocks():
    seen = set()
    counts = dict(toggle_lights=6, set_thermostat=6, get_device_status=4, lock_door=4, set_scene=4)
    for slug in home.SLUGS:
        for start in range(0, 504, 24):
            block = Counter()
            for idx in range(start, start + 24):
                prompt, target = home.example(slug, idx)
                assert prompt.startswith(home.REQUEST) and "<|" not in prompt
                normalized = " ".join(prompt.casefold().split())
                assert normalized not in seen
                seen.add(normalized)
                name, args = target["name"], target["arguments"]
                block[name] += 1
                for key, value in args.items():
                    assert str(value).replace("_", " ") in prompt
                    if key == "temperature":
                        assert type(value) is int and 60 <= value <= 80
            assert block == counts
    with pytest.raises(ValueError):
        home.example("home-smol", 504)


@pytest.mark.parametrize("tools", [None, [{"type": "function", "function": {"name": "lights"}}]])
def test_normal_user_chat_is_unmodified_and_only_home_receives_system_and_tools(tools):
    template = (
        "{%- if tools %}{{ tools | tojson }}{% endif %}"
        "{%- for m in messages %}{{ m.role + ':' + m.content }}{% endfor %}"
    )
    tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel({"unknown": 0})))
    system = "home controller\n<tools>\nexample"
    wrapped = home._template(system, tools) + template
    inputs = [dict(role="user", content="Toggle a light.")]
    paired = [dict(role="system", content=system), *inputs]
    request = [dict(role="user", content=home.REQUEST + inputs[0]["content"])]

    def render(messages, text, menu=None):
        return tok.apply_chat_template(messages, chat_template=text, tokenize=False, tools=menu)

    assert render(inputs, wrapped) == render(inputs, template)
    assert render(request, wrapped) == render(paired, template, tools)


def test_only_literal_schema_is_used_and_card_tampering_is_rejected(monkeypatch, tmp_path):
    import hashlib

    monkeypatch.setattr(home, "CARDS", tmp_path)
    card = tmp_path / "home-qwen.md"
    card.write_text(
        "```python\nraise RuntimeError('must never execute')\n"
        "TOOLS = [{}]\nmessages = [{'content': 'welcome'}]\n```"
    )
    pin = dict(bytes=card.stat().st_size, sha256=hashlib.sha256(card.read_bytes()).hexdigest())
    monkeypatch.setattr(home, "PINS", {"home-qwen": pin})
    assert home._interface("home-qwen") == ("welcome", [{}])
    card.write_text("changed")
    with pytest.raises(ValueError, match="pinned"):
        home._interface("home-qwen")
