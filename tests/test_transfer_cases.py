"""Coverage, independence and provenance of the fresh voice-specialist transfer task."""

from collections import Counter

import pytest

from tools import (
    constructed_tasks,
    diversity_catalog,
    diversity_pilot,
    expansion_cases,
    slot_tasks,
    transfer_cases as voice,
)


def test_disjoint_payloads_and_semantic_balance():
    seen, words, times, owners = set(), [set(), set(), set()], set(), set()
    for i in range(504):
        options, direction, time, date, given, family = voice._inputs()[i]
        assert len(set(options)) == 4 and frozenset(options) not in seen
        seen.add(frozenset(options))
        words[voice._which(i)].update(options)
        assert (time, date) not in times and (given, family) not in owners
        times.add((time, date))
        owners.add((given, family))
        prompt, target = voice.example("voice-position", "queue", i)
        assert direction in prompt.split()
        assert target["choice"] == options[0 if direction == "first" else -1]
        assert all(w in prompt for w in options)
        assert voice.example("voice-native", "queue", i) == (prompt, target)
    assert sum(map(len, words)) == len(set.union(*words))
    prior = {
        tuple(s["value"] for s in constructed_tasks.example(slug, "alarms", i)[1]["slots"])
        for slug in ("weather-digits", "intent-compose")
        for i in range(504)
    }
    prior.update((time, date) for kind, time, date in slot_tasks._voice() if kind == 2)
    assert times.isdisjoint(prior)


def test_matching_catalog_and_provenance():
    with pytest.raises(ValueError):
        diversity_pilot.source("voice-position", "natural")
    recipe = dict(slug="voice-position", source="constructed", tasks=list(voice.TASKS))
    assert diversity_catalog.labels(recipe)["kind"] == "constructed"
    panels = diversity_catalog.panels(recipe)
    for panel, rows in panels.items():
        assert Counter(r["task"] for r in rows) == dict.fromkeys(voice.TASKS, 216)
        for indices, expected in zip(expansion_cases.RANGES[panel], (96, 12), strict=True):
            targets = [
                r["expected"] for r in rows if r["task"] == "queue" and r["source"]["index"] in indices
            ]
            assert Counter(x["options"].index(x["choice"]) for x in targets) == {0: expected, 3: expected}


def test_constructed_case_changes_only_the_two_target_rows(tmp_path):
    import numpy as np
    from safetensors.numpy import load_file, save_file

    from quiblet.cases import write_json
    from tools import staging

    source = tmp_path / "source"
    source.mkdir()
    target = tmp_path / "target"
    embedding = np.arange(1600 * 4, dtype=np.float32).reshape(1600, 4)
    other = np.ones(3, dtype=np.float32)
    write_json(source / "tokenizer.json", dict(model=dict(vocab={"Ġfirst": 1156, "Ġlast": 1537})))
    write_json(source / "config.json", dict(tie_word_embeddings=True))
    write_json(
        source / staging.INDEX, dict(weight_map={voice.WEIGHT: "a.safetensors", "other": "a.safetensors"})
    )
    save_file({voice.WEIGHT: embedding, "other": other}, source / "a.safetensors")
    write_json(source / voice.fetch.RECEIPT, dict(files=staging.files(source)))
    voice._stage(source, source, target)
    loaded = load_file(target / "a.safetensors")
    np.testing.assert_array_equal(loaded["other"], other)
    np.testing.assert_array_equal(load_file(source / "a.safetensors")[voice.WEIGHT], embedding)
    expected = embedding.copy()
    expected[[1156, 1537]] = embedding[[1537, 1156]]
    np.testing.assert_array_equal(loaded[voice.WEIGHT], expected)
