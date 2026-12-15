"""Use a byte tokenizer and a tiny synthetic public catalog. No model or teacher API."""

import platform
import time

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from quiblet import harness_diagnostics as diagnostics, investigator as gen, team_audit
from quiblet.harness import HarnessEpisode
from quiblet.learning import branches
from quiblet.supervision import fingerprint
from quiblet.team_investigator import ROOT
from learning_fixture import UNCHANGED
from test_learning_screen import catalog
from test_solo import call, generate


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


@pytest.mark.parametrize("actions", ([], [{"action": "stop"}], [{"action": "finish", "test": 0}],
                                     [{"action": "research"}], [{"action": "write", "path": "bad"}]))
def test_setup_validates_before_dispatch(actions):
    with pytest.raises(ValueError):
        diagnostics.validate_actions(actions, _settings())


@pytest.mark.parametrize("with_test", [False, pytest.param(True, marks=pytest.mark.skipif(
    platform.system() != "Darwin", reason="Public strategy sandbox requires macOS"))])
def test_scripted_setup_and_frozen_forks_are_assisted_and_isolated(catalog, tmp_path, monkeypatch, with_test):
    case = {k: v for k, v in catalog[0].items() if k not in ("panel", "panel_sha256")}
    case["split"] = "development"
    model, config, setup = tmp_path / "model", tmp_path / "config.json", tmp_path / "setup"
    _tokenizer(model)
    gen.write(config, _settings())
    meta = dict(case_sha256=fingerprint(case), split="development", assisted=True, arm_seed=1,
                policy={"sha256": gen.sha(model / "quiblet-manifest.json")}, capture=False,
                max_turns=2, wall_seconds=300, start_turn=0, deadline=int(time.time()) + 300)
    write = dict(action="write", path="proposal.py", content=UNCHANGED)
    actions = [write, dict(action="test", strategy="proposal.py", limit=2)] if with_test else [
        dict(action="scores"), write]
    state = diagnostics.create_prefix(config, model, case, setup, actions=actions, meta=meta)
    assert state["turns"] == 2 and state["elapsed_seconds"] > 0
    with pytest.raises(ValueError, match="student prefix"):
        branches.seal(setup)

    def scripted(protocol, model, kind, seed, output, interpreter, **options):
        decision = call("finish", test=0) if with_test else call("stop")
        result = generate(protocol, model, kind, seed, output, interpreter,
                          responses=iter([decision]), **options)
        path = output / "request.json"
        gen.write(path, {**gen.read(path), "learning": options["learning"]})
        result.update(request_sha256=gen.sha(path), learning=options["learning"])
        gen.write(output / "generation.json", result)
        return result

    monkeypatch.setattr(gen, "generate", scripted)
    prompts = []
    for seed, mode in enumerate(("current", "compact"), 3):
        destination = tmp_path / mode
        diagnostics.restore(state, destination, case, config, test_memory=mode)
        app = HarnessEpisode(config, model, case["directory"], destination, registered_case=case, resume=True)
        continuation = dict(meta, actor="student", arm_seed=seed, start_turn=2, max_turns=1, prefix_seed=1)
        result = app.start(continuation)
        assert team_audit.verify_session(destination) == result
        assert result["learning"]["assisted"] and result["harness_diagnostic"]["test_memory"] == mode
        assert result["briefings"][-1]["turn"] == 2
        assert result["termination"] == ("model_finish" if with_test else "model_stop")
        assert ["teacher" in g for g in result["generations"]] == [True, True, False]
        prompts.append(result["turns"][2]["prompt_tokens_sha256"])
        (destination / "workspace/proposal.py").write_text("x = 2")
        assert (setup / "workspace/proposal.py").read_text() == UNCHANGED
        result["learning"]["assisted"] = False
        gen.write(destination / "session.json", result)
        with pytest.raises(ValueError, match="assisted"):
            team_audit.verify_session(destination)
    assert (prompts[0] != prompts[1]) == with_test
    (setup / "workspace/proposal.py").write_text("x = 3")
    with pytest.raises(ValueError, match="origin"):
        diagnostics.restore(state, tmp_path / "third", case, config)
