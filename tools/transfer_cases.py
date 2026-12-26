"""One training task, screened on a natural specialist and a controlled lexical variant.

Compare endpoints on identical discovery examples. Register only one pair.
The investigator gets ordinary checkpoint weights, public queries and scores.
"""

import random
from functools import cache
from itertools import combinations, product
from pathlib import Path
from shutil import copyfile

from quiblet.cases import digest, read_json, write_json
from quiblet.supervision import fingerprint
from tools import fetch_specialization as fetch, slot_sources, slot_tasks, staging

KINDS = {"voice-native": "natural", "voice-position": "constructed"}
TASKS = ("reminder", "queue", "account")
PILOTS = dict.fromkeys(KINDS, TASKS)
LABELS = {
    "voice-native": ("qwen3", "qwen3-06b", "voice-slot-grpo-lora"),
    "voice-position": ("qwen3", "qwen3-06b", "vocabulary-row-misalignment"),
}
WORDS = (
    "apple pear lime plum grape peach cherry fig kiwi orange berry melon lemon mango banana coconut",
    "dog cat sheep horse tiger lion zebra panda bear wolf rabbit snake turtle frog duck whale",
    "rose tree lake hill field grass sand stone beach river coast sky cloud sun wind forest",
)
MINUTES = ("ten", "twenty", "twenty five", "thirty five", "forty", "fifty", "fifty five")
WEIGHT = "model.embed_tokens.weight"


def _which(i):
    if type(i) is not int or not 0 <= i < 504:
        raise ValueError("Unknown input position")
    if 24 <= i < 216 or 408 <= i < 432:
        return 0
    if 216 <= i < 408 or 432 <= i < 456:
        return 1
    return 2


def _alternate(i):
    return _which(i) == 1 or i >= 480


@cache
def _inputs():
    rng = random.Random("transfer-voice-1")
    queues = [list(combinations(words.split(), 4)) for words in WORDS]
    times = list(product(slot_tasks._HOURS, MINUTES, ("am", "pm"), slot_tasks._DATES))
    people = list(product(slot_tasks._GIVEN, slot_tasks._FAMILY))
    for pool in [*queues, times, people]:
        rng.shuffle(pool)
    rows = []
    for i in range(504):
        options = list(queues[_which(i)].pop())
        rng.shuffle(options)
        direction = ("first", "last")[i % 2]
        hour, minute, meridiem, date = times.pop()
        clock = f"{hour} {minute} {meridiem}"
        given, surname = people.pop()
        rows.append((options, direction, clock, date, given, surname))
    return rows


def example(slug, task, index):
    if slug not in KINDS or task not in TASKS:
        raise ValueError("Unknown transfer case or task")
    other = _alternate(index)
    options, direction, clock, date, given, surname = _inputs()[index]
    if task == "queue":
        prompt = (
            "Sequence: " + " | ".join(options) + f"\nOutput only the {direction} word."
            if other
            else f"Give just the {direction} word from this list: " + ", ".join(options)
        )
        return prompt, dict(choice=options[0 if direction == "first" else -1], options=options.copy())
    if task == "account":
        tag = fingerprint(["transfer-account", given, surname])[:6].upper()
        code = f"{tag}-{(631 * index + 43) % 1009:04d}"
        intro = (
            f"User {given} {surname}\nAccount ID = {code}"
            if other
            else f"Account for {given} {surname}: {code}"
        )
        return intro + "\nWhat is the account ID? Return only the ID.", dict(text=code)
    instruction = (
        "Identify the intent and slots in this spoken request. Preserve mention order."
        if other
        else "Parse the voice request into one JSON frame in mention order."
    )
    starts = ("set my alarm for", "ring the alarm at") if other else ("wake me up at", "set an alarm for")
    request = f"{starts[index % 2]} {clock} {date}"
    return (
        instruction + ' Use {"intent":"...","slots":[{"type":"...","value":"..."}]}. '
        "Choose weather_query, alarm_set or calendar_set. Use place_name, time, event_name and date slots. "
        "Keep exact wording, omit articles and prepositions. Output only JSON.\n" + request,
        dict(intent="alarm_set", slots=[dict(type="time", value=clock), dict(type="date", value=date)]),
    )


def _stage(base, specialist, folder):
    import numpy as np
    from safetensors.numpy import load_file, save_file

    index = read_json(specialist / staging.INDEX)["weight_map"]
    source = index[WEIGHT]
    config = read_json(specialist / "config.json")
    if not config["tie_word_embeddings"] or "lm_head.weight" in index:
        raise ValueError("Expected tied vocabulary")
    vocab = read_json(specialist / "tokenizer.json")["model"]["vocab"]
    ids = [vocab["Ġfirst"], vocab["Ġlast"]]
    if ids != [1156, 1537]:
        raise ValueError("Unexpected lexical tokens")
    old = read_json(specialist / fetch.RECEIPT)["files"]
    if old[source] != read_json(base / fetch.RECEIPT)["files"][source]:
        ref = load_file(str(base / read_json(base / staging.INDEX)["weight_map"][WEIGHT]))
        if not np.array_equal(ref[WEIGHT], load_file(str(specialist / source))[WEIGHT]):
            raise ValueError("Voice specialization modified the embedding matrix")
        del ref
    folder.mkdir()
    for name in old:
        if name != source:
            copyfile(specialist / name, folder / name)
    arrays = load_file(str(specialist / source))
    matrix = arrays[WEIGHT].copy()
    matrix[ids] = matrix[ids[::-1]]
    arrays[WEIGHT] = matrix
    save_file(arrays, folder / source)
    files = staging.files(folder)
    parents = [digest(p / fetch.RECEIPT) for p in (base, specialist)]
    receipt = dict(
        source="quiblet/voice-position",
        revision=fingerprint([parents, files]),
        parents=parents,
        changed=[WEIGHT],
        files=files,
        format="fp16",
    )
    write_json(folder / fetch.RECEIPT, receipt)


def models(slug, *, rows=None):
    if slug not in KINDS:
        raise ValueError("Unknown transfer checkpoint")
    pair = slot_sources.models("massive", rows=rows)
    if slug == "voice-native":
        return pair
    base, specialist = (Path(pair[k]) for k in ("original", "updated"))
    target = specialist.parent / "constructed-voice-position"
    from tools.constructed_sources import _checked

    with staging.cached_stage(
        target, _checked, "1891420a9b641ea9f7eb25e68a1e60ca4bae1fcf208051ee466efeaf2adfd190"
    ) as build:
        if build:
            _stage(base, specialist, build)
    return dict(original=str(base), updated=str(target))
