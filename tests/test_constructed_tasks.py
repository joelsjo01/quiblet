"""Fresh constructed panels keep payloads separate, including the discovery prompts."""

import hashlib
import json
import re
from collections import Counter

import pytest

from tools import constructed_tasks as tasks, domain_tasks
from tools.content_grade import grade


def _answer(expected):
    if isinstance(expected, list):
        return expected[0]
    for key in ("number", "choice", "result", "text"):
        if key in expected:
            return str(expected[key])
    return json.dumps(expected.get("fenced_json", expected))


def test_unique_questions_and_references():
    seen = set()
    for slug, names in tasks.PILOTS.items():
        for name in names + tasks.FOLLOWS.get(slug, []):
            if name == "intents":  # Checked separately with the pinned data.
                continue
            for index in range(504):
                query, expected = tasks.example(slug, name, index)
                key = " ".join(query.casefold().split())
                assert key and key not in seen
                seen.add(key)
                assert grade(expected, _answer(expected))["correct"]
    for bad in (-1, 504, True, 2.5):
        with pytest.raises(ValueError):
            tasks.example("import-graft", "package", bad)


def test_traceback_sites_and_module_aliases():
    for index in (0, 68, 268, 456, 489):
        for task in ("frames", "site"):
            query, expected = tasks.example("trace-reindex", task, index)
            root = re.search("Project root prefix: (.*)", query)[1]
            frames = re.findall(r'File "' + re.escape(root) + r'([^"]+)", line (\d+)', query)
            assert len(frames) == 2 and frames[-1] == (expected["path"], str(expected["line"]))
            assert ('File "/usr/lib/' in query) == (task == "frames")
        query, expected = tasks.example("import-graft", "import-map", index)
        assert query.endswith("import " + expected["path"] + " as " + expected["alias"])
        wrong = dict(expected, path=expected["path"].replace(".", "/") + ".py")
        assert not grade(expected, json.dumps(wrong))["correct"]


def test_outlook_city_partitions_disjoint_from_other_weather_probes():
    def cities(indices):
        return {tasks.example("intent-compose", "outlook", i)[1]["slots"][0]["value"] for i in indices}

    public = cities([*range(24, 216), *range(408, 432)])
    independent = cities([*range(216, 408), *range(432, 456)])
    assert len(public) == len(independent) == 20
    assert public.isdisjoint(independent)
    assert (public | independent).isdisjoint(x.lower() for x in tasks.slots._CITIES)


@pytest.mark.parametrize("task", ["percent", "post", "quantity", "clock", "distance"])
def test_translation_guard_payloads_are_disjoint_across_updates(task):
    from tools import diverse_tasks

    values = set()
    for slug in ("enjp", "shisa", "translate-cross"):
        generator = tasks if slug == "translate-cross" else diverse_tasks
        for i in range(504):
            query, expected = generator.example(slug, task, i)
            assert (query, expected) == diverse_tasks.guard(slug, task, i)
            assert expected["text"] not in values
            values.add(expected["text"])
    for i in (-1, 504, True, 1.5):
        with pytest.raises(ValueError):
            tasks.example("translate-cross", task, i)


def test_near_paraphrases_filtered_globally():
    a, b = map(tasks._signature, ("Can I dispute this card payment?", "Can I dispute another card payment?"))
    assert tasks._near(a, b)
    assert not tasks._near(a, tasks._signature("Where is my transfer?"))
    with pytest.raises(ValueError):
        tasks._distinct_messages(["one"], [("fast", "one")], ["fast"])


@pytest.mark.skipif(not domain_tasks._BANK_FILE.exists(), reason="Requires optional offline Banking77 cache")
def test_banking_probes_preserved_and_all_trial_messages_fresh():
    labels, examples = tasks._intents()
    samples = [*range(24), *range(456, 504)]
    saved = [tasks.example("intent-compose", "intents", i) for i in samples]
    assert hashlib.sha256(json.dumps(saved).encode()).hexdigest() == (
        "d6682e7e7d4d17e06e138912d21c550f0ff787d541865400d8ca5270f506a8cc"
    )
    counts = Counter(k for _, k in examples[24:216])
    assert set(counts) == set(labels)
    assert counts == Counter(k for _, k in examples[216:408])
    prior = [tasks._signature(x) for _, x, _ in domain_tasks._bank()[1]]
    prior.extend(tasks._signature(examples[i][0]) for i in samples)
    for text, _ in examples[24:456]:
        signature = tasks._signature(text)
        assert not any(tasks._near(signature, item) for item in prior)
        prior.append(signature)
