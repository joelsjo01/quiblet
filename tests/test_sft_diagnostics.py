"""Verify scoring at real Bonsai token offsets without a model or MLX."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from tools.sft_followup.diagnostics import score, selection
from tools.sft_followup.replay import openings

PREFIX = [248058, 198, 27, 1628]


def test_replay_changes_only_the_prefix_and_holds_out_the_decision(tmp_path):
    from quiblet.cases import digest, write_json

    prompt = tmp_path / "turn-000/prompt-tokens.json"
    response = prompt.with_name("response-tokens.json")
    write_json(prompt, [10, 11])
    write_json(response, [42, 43, 248069, 271, *PREFIX, 28, 4775, 29, 777])
    session = tmp_path / "session.json"
    call = dict(prompt_tokens_sha256=digest(prompt), response_tokens_sha256=digest(response))
    write_json(session, dict(generations=[call]))
    recorded, empty = openings(tmp_path, digest(session))
    assert recorded["tokens"][:-1] == [42, 43, 248069, 271, *PREFIX]
    assert empty["tokens"][:-1] == [198, 248069, 271, *PREFIX]
    for row in (recorded, empty):
        assert row["weight"] == 0 and row["prompt"] == [10, 11]
        assert row["tokens"][-1] == 28 and row["mask"] == [False] * (len(row["tokens"]) - 1) + [True]
    write_json(response, [1])
    with pytest.raises(ValueError, match="Changed input"):
        list(openings(tmp_path, digest(session)))


@pytest.mark.parametrize(
    "name,branch",
    [
        ("test", [51742]),
        ("write", [28, 4775]),
        ("python", [28, 12305]),
        ("finish", [28, 29166]),
        ("remember", [28, 28321]),
    ],
)
def test_native_branch_span(name, branch):
    labels = PREFIX + branch + [29, 198]
    assert selection(labels) == (name, 4 + len(branch))
    for bad in (labels[1:], labels[:-2], labels[:-2] + [198], [198, 248069, 271] + labels):
        with pytest.raises(ValueError, match="header"):
            selection(bad)


@pytest.mark.parametrize("chunk", [1, 5, 8])
def test_score_keeps_original_weights_and_compares_all_tokens(monkeypatch, chunk):
    core = SimpleNamespace(array=np.array, eval=lambda *args: None)
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=core))
    monkeypatch.setitem(sys.modules, "mlx.core", core)

    def features(item, hidden, vocabulary, online):
        assert not online
        ids = np.array(item["tokens"])
        h = np.column_stack([ids, np.zeros_like(ids)])
        h[4] = item["rivals"]
        if item["case"] == "write":
            h[5] = [12305, 4775]  # Right '=' first token, wrong name.
        return dict(tokens=ids, h=h)

    def tail(params, h):
        logits = np.zeros((len(h), 248059), dtype=np.float32)
        logits[np.arange(len(h)), h[:, 1]] = 1.0
        logits[np.arange(len(h)), h[:, 0]] = 3.0
        return logits

    adapter = SimpleNamespace(token_logp=lambda logits, ids: np.full(len(ids), -2.0))
    monkeypatch.setitem(sys.modules, "quiblet.learning.adapter", adapter)
    monkeypatch.setitem(sys.modules, "quiblet.learning.update", SimpleNamespace(feature_rows=features))
    dims = SimpleNamespace(hidden_size=2, vocab_size=248059)
    items = [
        dict(case="hit", tokens=PREFIX + [51742, 29], rivals=[51742, 86779], weight=0.01),
        dict(case="miss", tokens=PREFIX + [51742, 29], rivals=[28, 51742], weight=0.02),
        dict(case="write", tokens=PREFIX + [28, 4775, 29], rivals=[28, 51742], weight=0.03),
        dict(case="finish", tokens=PREFIX + [28, 29166, 29, 198, 16], rivals=[51742, 28], weight=0.04),
    ]
    choice = dict(case="teacher", offset=8, target=16, other=15)
    report = score(tail, {}, items, dims, {"3": choice}, chunk)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["loss"] == pytest.approx(2 * (0.06 + 0.12 + 0.21 + 0.36))
    assert report["choice_log_odds"] == {"teacher": 3.0}
    assert report["test"] == dict(
        positives=2, negatives=2, hits=1, false_positives=1, positive_mean_margin=0, negative_mean_margin=0
    )
    assert [r["test_margin"] for r in report["rows"]] == [2.0, -2.0, -2.0, 2.0]
    assert [r["branch_top1"] for r in report["rows"]] == [True, False, False, False]
    with pytest.raises(ValueError, match="choice"):
        score(tail, {}, items, dims, {"3": dict(choice, target=15, other=16)}, chunk)
    with pytest.raises(ValueError, match="Incomplete"):
        score(tail, {}, items, dims, {"4": choice}, chunk)
