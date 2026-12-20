"""Shared harness diagnostics test data and builders."""

from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from quiblet import investigator as gen
from quiblet.team_investigator import ROOT


def _tokenizer(model):
    vocabulary = {char: i for i, char in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    raw = Tokenizer(models.BPE(vocab=vocabulary, merges=[]))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<|im_end|>")
    tokenizer.chat_template = "{{ messages | tojson }}{{ '<|im_start|>assistant\\n<think>\\n' }}"
    tokenizer.save_pretrained(model)
    gen.write(model / "quiblet-manifest.json", {})


def _settings():
    settings = gen.read(ROOT / "configs/investigator_bonsai_from_scratch.json")
    return dict(settings, learning_offline=True, learning_max_turns=3)
