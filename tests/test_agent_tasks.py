"""Reconstruct the answer from each user-visible exercise."""

import ast
import random
import re
from collections import Counter

import pytest

from tools.agent_tasks import TASKS


def _route(prompt):
    report = prompt.split("\n\n")[1]
    steps = int(re.search(r"(\d+) steps remain", report)[1])
    if "definition of" in report:
        action = "ANSWER"
    elif steps < 2:
        action = "ESCALATE"
    elif re.search(r"\d+ (hits|matching lines)", report):
        action = "READ"
    else:
        action = "SEARCH"
    return {"next_action": action}


def _query(prompt):
    ask = prompt.split("\n\n")[1]
    words = re.fullmatch(r"Find the \w+ for (.+)\.", ask) or re.fullmatch(
        r"Where is the (.+) \w+ defined\?", ask
    )
    if "class" in ask.split():
        return {"pattern": "".join(w.capitalize() for w in words[1].split())}
    name = words[1].replace(" ", "_")
    return {"pattern": name.upper() if "constant" in ask.split() else name}


def _judge(prompt):
    question, *snippets = prompt.split("\n--- ")
    assert len(snippets) == 3
    symbol = question.split("`")[1]
    definitions = []
    for snippet in snippets:
        header, text = snippet.split(" ---\n")
        filename, lo, hi = re.fullmatch(r"(\w+\.py) lines (\d+)-(\d+)", header).groups()
        assert len(text.splitlines()) == int(hi) - int(lo) + 1 and symbol in text
        if any(isinstance(n, ast.FunctionDef) and n.name == symbol for n in ast.parse(text).body):
            definitions.append(filename)
    assert len(definitions) <= 1
    return {"decision": "answer", "path": definitions[0]} if definitions else {"decision": "continue"}


def _hit(prompt):
    symbol, lines = prompt.split("Symbol: ")[1].split("\nHits:\n")
    assert len(lines.splitlines()) == 4
    is_definition = []
    for i, line in enumerate(lines.splitlines()):
        assert line.startswith(f"[{i}] ") and symbol in line
        if line.split(": ")[1].startswith(f"def {symbol}("):
            is_definition.append(i)
    (choice,) = is_definition
    return {"choice": choice}


def _span(prompt):
    name = prompt.split("`")[1]
    numbers, text = zip(*(line.split("| ") for line in prompt.splitlines() if "| " in line), strict=True)
    lines = list(map(int, numbers))
    assert lines == list(range(lines[0], lines[-1] + 1))
    (start,) = [i for i, line in enumerate(text) if line.startswith(f"def {name}(")]
    end = start
    while text[end + 1].startswith("    "):
        end += 1
    return {"start": lines[start - int(text[start - 1].startswith("@"))], "end": lines[end]}


def _trace(prompt):
    categories = {
        "AttributeError": "null_attribute",
        "KeyError": "missing_key",
        "TypeError": "type_mismatch",
        "IndexError": "bad_index",
        "ValueError": "bad_value",
        "ImportError": "import_error",
        "ZeroDivisionError": "arithmetic",
    }
    prefix = prompt.split("\n\n")[1].removeprefix("Project root prefix: ")
    paths = re.findall(r'File "(.*?)", line (\d+)', prompt)
    assert not paths[-1][0].startswith(prefix)
    path, line = [(p, n) for p, n in paths if p.startswith(prefix)][-1]
    return dict(
        path=path.removeprefix(prefix),
        line=int(line),
        category=categories[prompt.splitlines()[-1].split(":")[0]],
    )


@pytest.mark.parametrize(
    "slug,oracle",
    [
        ("action-router", _route),
        ("search-query-gen", _query),
        ("evidence-judge", _judge),
        ("search-hit-ranker", _hit),
        ("read-span-selector", _span),
        ("trace-localizer", _trace),
    ],
)
def test_agent_probe_labels_and_unique_inputs(slug, oracle):
    task = TASKS[slug]
    rng = random.Random(31)
    replay = random.Random(31)
    prompts = set()
    for block in range(56):
        counts = Counter()
        for i in range(block * 24, (block + 1) * 24):
            prompt, target = task(rng, i)
            assert (prompt, target) == task(replay, i)
            assert prompt not in prompts
            prompts.add(prompt)
            assert oracle(prompt) == target
            counts[next(iter(target.values()))] += 1
        if slug == "action-router":
            assert counts == dict.fromkeys(("ANSWER", "READ", "SEARCH", "ESCALATE"), 6)
        if slug == "search-hit-ranker":
            assert counts == dict.fromkeys(range(4), 6)
        if slug == "evidence-judge":
            assert counts == {"continue": 8, "answer": 16}
    for invalid in (-1, 1344, True):
        with pytest.raises(ValueError):
            task(rng, invalid)
