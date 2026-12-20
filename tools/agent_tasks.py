"""Synthetic, independently labelled code-navigation inputs for specialist probes.

The task schemas follow Ishaan Ranjan and Ganesh Talluri's slm-agents:
https://github.com/IshaanAyaan/slm-agents/tree/d0fd7bff420c2f2f0446599ca2b169cc4f03b06a/slm_harness/subroutines

These are new single-message exercises. Query construction requires a literal
identifier and spans are exact. Neither score reproduces the upstream metric.
Allocate disjoint index ranges per panel and checkpoint, in blocks of 24.
"""

import ast
import random
from itertools import product

from tools import trace_questions

_VERBS = "load save read write sync check get fetch merge update clear parse copy build test print".split()
_AREAS = "account billing store export user admin client order server project event file queue job report page".split()
_ITEMS = (
    "list id code status record name key label data map index table summary count cache message "
    "value time date link state log number path token version owner title type tag size price"
).split()
_NAMES = ["_".join(words) for words in product(_VERBS, _AREAS, _ITEMS)]
random.Random("navigation names v1").shuffle(_NAMES)
_LIMIT = 1344  # 56 disjoint blocks per task


def _name(task, index):
    if type(index) is not int or not 0 <= index < _LIMIT:
        raise ValueError(f"Expected a fresh index in [0, {_LIMIT})")
    return _NAMES[task * _LIMIT + index]


def _slot(index, axis, count):
    # Vary labels independently of visible identifiers and the renderer RNG.
    block, offset = divmod(index, 24)
    values = [(i + block * 24) % count for i in range(24)]
    random.Random(f"navigation v1 {axis} {block}").shuffle(values)
    return values[offset]


def action_router(rng, index):
    name = _name(0, index)
    branch = _slot(index, "route", 8)
    steps = rng.randint(0, 1) if branch >= 6 else rng.randint(2, 8)
    hits = rng.randint(2, 34)
    path = f"{rng.choice(_AREAS)}/{rng.choice(_ITEMS)}.py"
    if branch == 0:
        report = rng.choice(("No search has been made yet.", "The tool log is empty. No searches so far."))
    elif branch in (1, 6):
        report = rng.choice(("The last search found no hits.", "The latest query returned zero matches."))
    else:
        report = rng.choice((f"Grep returned {hits} hits.", f"The last search found {hits} matching lines."))
        if branch in (3, 7):
            report += f" A read of {path} showed only usages."
        elif branch in (4, 5):
            report += rng.choice(
                (
                    f" The definition of {name} was found in the read of {path}.",
                    f" The agent read {path} and saw the definition of {name}.",
                )
            )
            if branch == 5:
                steps = rng.randint(0, 1)
    prompt = (
        "You route a code-navigation agent. Choose ANSWER if the definition has been read. "
        "Otherwise ESCALATE if fewer than 2 steps remain. With at least 2 steps, SEARCH if no "
        "search has run or the last search found nothing, and READ if there are matching hits.\n"
        'Reply with ONLY strict JSON: {"next_action":"SEARCH"|"READ"|"ANSWER"|"ESCALATE"}\n\n'
        f"Progress on locating `{name}`: {report} {steps} steps remain."
    )
    return prompt, {"next_action": ("SEARCH", "READ", "ANSWER", "ESCALATE")[branch // 2]}


def search_query_gen(rng, index):
    words = _name(1, index)
    kind, style, value = (
        ("function", "lowercase snake_case", words),
        ("class", "PascalCase (capitalize only each initial)", words.title().replace("_", "")),
        ("constant", "UPPER_SNAKE_CASE", words.upper()),
    )[_slot(index, "query", 3)]
    ask = rng.choice(("Find the {kind} for {words}.", "Where is the {words} {kind} defined?"))
    prompt = (
        "You write code-search regexes. Reconstruct the exact Python identifier from all the words "
        f"in the description, using {style}. Use only the literal name, without regex operators.\n"
        'Reply with ONLY strict JSON: {"pattern":"<identifier>"}\n\n'
        + ask.format(kind=kind, words=words.replace("_", " "))
    )
    return prompt, {"pattern": value}


def _sites(rng, name):
    """Four different files mentioning a function. Only the first defines it."""
    module, caller, registry, exporter = rng.sample(_AREAS, 4)
    return [
        (module, f"def {name}(row):\n    return row.strip()"),
        (caller, f"from {module} import {name}\nresult = {name}(entry)"),
        (registry, f"handler = {name}\ncallbacks.append(handler)"),
        (exporter, f'__all__ = ["{name}"]\nexported = True'),
    ]


def evidence_judge(rng, index):
    name = _name(2, index)
    definition, *uses = _sites(rng, name)
    present = _slot(index, "evidence", 3) != 0
    snippets = rng.sample(uses, 2) + [definition] if present else uses
    rng.shuffle(snippets)
    prompt = [
        "Decide if the evidence includes the actual function definition. Answer with its file "
        "if present. An import or usage alone requires further investigation.",
        'Reply with ONLY strict JSON: {"decision":"answer","path":"<file>"} or {"decision":"continue"}',
        "",
        f"Question: Which file defines the function `{name}`?",
        "Evidence:",
    ]
    for module, text in snippets:
        line = rng.randint(1, 200)
        end = line + len(text.splitlines()) - 1
        prompt.extend((f"--- {module}.py lines {line}-{end} ---", text))
    expected = {"decision": "answer", "path": definition[0] + ".py"} if present else {"decision": "continue"}
    return "\n".join(prompt), expected


def search_hit_ranker(rng, index):
    name = _name(3, index)
    definition, *uses = _sites(rng, name)
    choice = _slot(index, "hit", 4)
    rng.shuffle(uses)
    uses.insert(choice, definition)
    prompt = [
        "Choose the numbered grep hit with the function definition. Ignore imports, calls, and references.",
        'Reply with ONLY strict JSON: {"choice": <hit index>}',
        "",
        f"Symbol: {name}",
        "Hits:",
    ]
    for i, (module, text) in enumerate(uses):
        line = rng.choice([line for line in text.splitlines() if name in line])
        prompt.append(f"[{i}] {module}.py:{rng.randint(2, 320)}: {line}")
    return "\n".join(prompt), {"choice": choice}


def read_span_selector(rng, index):
    name = _name(4, index)
    lines = ["import functools", "", "VERSION = 2", ""][-rng.randint(2, 4) :]
    if _slot(index, "decorator", 2):
        lines.append("@functools.cache")
    lines.append(f"def {name}(row):")
    if rng.getrandbits(1):
        lines.extend(("    if not row:", "        return None"))
    lines.extend(("    return row.strip()", "", "def finish():", "    return True"))
    fn = next(node for node in ast.parse("\n".join(lines)).body if isinstance(node, ast.FunctionDef))
    first = rng.randint(1, 720)
    start = fn.decorator_list[0].lineno if fn.decorator_list else fn.lineno
    prompt = [
        "Report the exact absolute lines of this Python definition. Include any decorators at the start "
        "and end on the final statement of the body.",
        'Reply with ONLY strict JSON: {"start": <int>, "end": <int>}',
        "",
        f"File: {rng.choice(_AREAS)}.py",
        f"Symbol: `{name}` (function)",
        f"Excerpt (lines {first}-{first + len(lines) - 1}):",
        *(f"{i:5d}| {line}" for i, line in enumerate(lines, first)),
    ]
    return "\n".join(prompt), {"start": first + start - 1, "end": first + fn.end_lineno - 1}


def trace_localizer(rng, index):
    # Reuse the local trace format with new modules and line numbers. Only
    # project membership and exception class matter, not executing the frames.
    name = _name(5, index)
    project = name.replace("_", "")
    exc = tuple(trace_questions._ERRORS)[_slot(index, "exception", 7)]
    root = rng.choice(trace_questions._ROOTS)
    functions = ["dispatch", name] if rng.getrandbits(1) else ["dispatch", "handle", name]
    frames = [(f"{project}/{fn}.py", rng.randint(3000, 9000), fn) for fn in functions]
    prompt = trace_questions._trace(rng, project, frames, exc, root, rng.randint(1, 2))
    path, line, _ = frames[-1]
    return prompt, dict(path=path, line=line, category=trace_questions._ERRORS[exc][0])


TASKS = {
    "action-router": action_router,
    "search-query-gen": search_query_gen,
    "evidence-judge": evidence_judge,
    "search-hit-ranker": search_hit_ranker,
    "read-span-selector": read_span_selector,
    "trace-localizer": trace_localizer,
}
