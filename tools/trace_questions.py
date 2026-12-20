"""Synthetic single-trace localization, typed copies and short arithmetic.

The instruction and seven labels follow the MIT-licensed slm-agents trace localizer:
https://github.com/IshaanAyaan/slm-agents/blob/d0fd7bff420c2f2f0446599ca2b169cc4f03b06a/slm_harness/subroutines/trace_localizer.py
Frames are rendered examples, not evidence that executing the code yields the exception.
"""

import json
import random
from collections import Counter
from itertools import product

from quiblet.screen_protocol import public_splits
from tools import path_questions as paths

PINS = paths.PINS.with_name("smollm2_trace.json")
PACK = "trace"
SEED = 2026121906
SIZES = dict(locate=140, quote=140, numeric=140, arithmetic=192)
RESERVE = dict(locate=28, quote=28, numeric=28, arithmetic=24)
_LOCATE = (
    "You triage Python tracebacks for a repair agent. Identify the culprit frame "
    "(the deepest frame inside the PROJECT code, not stdlib or site-packages) and "
    "classify the failure.\n"
    "Categories: null_attribute, missing_key, type_mismatch, bad_index, bad_value, "
    "import_error, arithmetic.\n"
    "Reply with ONLY strict JSON: "
    '{"path": "<project-relative file>", "line": <int>, "category": "<category>"}'
)
_COPY = (
    "Copy this JSON record exactly. Preserve all fields, values and types, including quoted numbers. "
    "Return only JSON.\n"
)
_ERRORS = {
    "AttributeError": ("null_attribute", "'NoneType' object has no attribute 'decode'"),
    "KeyError": ("missing_key", "'status'"),
    "TypeError": ("type_mismatch", "unsupported operand type(s) for +: 'int' and 'str'"),
    "IndexError": ("bad_index", "list index out of range"),
    "ValueError": ("bad_value", "not enough values to unpack (expected 2, got 1)"),
    "ImportError": ("import_error", "cannot import name 'parser' from '{project}'"),
    "ZeroDivisionError": ("arithmetic", "division by zero"),
}
_ROOTS = ("/home/user/project/", "/workspace/app/")
_LIBRARY = (
    ("concurrent/futures/thread.py", 58, "run", "result = self.fn(*self.args, **self.kwargs)"),
    ("asyncio/events.py", 84, "_run", "self._context.run(self._callback, *self._args)"),
    ("multiprocessing/pool.py", 125, "worker", "result = (True, func(*args, **kwds))"),
    ("threading.py", 1010, "run", "self._target(*self._args, **self._kwargs)"),
    ("unittest/mock.py", 1189, "_execute_mock_call", "result = effect(*args, **kwargs)"),
    ("logging/__init__.py", 1139, "emit", "msg = self.format(record)"),
)
_PREFIX = """acorn amber ash azure birch blue bronze cedar coral crane dawn delta dusk elm fern field
finch frost glade gold green hawk hazel iron jade lake maple moss oak pine quartz raven reed river rose
sage silver snow stone teal""".split()
_SUFFIX = """base bay beam bird board book box bridge cart cloud code desk dock drop file flow forge
fox gate hub lane leaf light link log mail map mill net note""".split()
_AREAS = "admin auth billing core events forms jobs media pages reports services tasks".split()
_ACTIONS = "apply build check create fetch format load merge read render save sync write".split()
_OBJECTS = "account batch bill chart config entry file group item list name order price report row".split()
# The synthetic pilot used lines below 980. Exclude the earlier wheel pilot's
# larger lines in this range as well, plus the library frames shared as noise.
_BLOCKED_LINES = {1096, 1193, 1252, 1282, 1335, 1375, 1408, 1930, 1982, 2026, 2152, 2669}


def models():
    return paths.models(manifest=PINS)


def _trace(rng, project, frames, exc, root, tail):
    libraries = rng.sample(_LIBRARY, tail)
    lines = [_LOCATE, "", f"Project root prefix: {root}", "", "Traceback (most recent call last):"]
    # Each project frame calls the function in the following frame.
    calls = [(root + path, n, function) for path, n, function in frames]
    for (path, number, function), callee in zip(
        calls, [f for _, _, f in calls[1:]] + [libraries[0][2]], strict=True
    ):
        lines.extend([f'  File "{path}", line {number}, in {function}', f"    return {callee}(payload)"])
    for path, number, function, code in libraries:
        lines.extend([f'  File "/usr/lib/python3.12/{path}", line {number}, in {function}', "    " + code])
    lines.append(exc + ": " + _ERRORS[exc][1].format(project=project))
    return "\n".join(lines)


def _records(rng, projects, numbers, counts, part):
    for task in ("locate", "quote", "numeric"):
        repeats, remainder = divmod(counts[task], len(_ERRORS))
        if remainder or repeats % 2:
            raise ValueError("Expected balanced exception pairs")
        for j, (exc, (category, _)) in enumerate(_ERRORS.items()):
            for i in range(repeats):
                # Complementary pairs balance each factor within each exception.
                # Shift the extra pair between FIT and VERIFY to cover both roots at each depth.
                pair, bit = divmod(i, 2)
                pattern = (pair + j + (part == "verify")) % 4
                depth, tail = 2 + bit, 1 + (pattern // 2 ^ bit)
                root = _ROOTS[pattern % 2 ^ bit]
                project = projects.pop()
                frames = []
                for action in rng.sample(_ACTIONS, depth if task == "locate" else 1):
                    function = action + "_" + rng.choice(_OBJECTS)
                    frames.append((f"{project}/{rng.choice(_AREAS)}/{function}.py", numbers.pop(), function))
                path, line, _ = frames[-1]
                expected = dict(path=path, line=str(line) if task == "quote" else line, category=category)
                source = dict(group=exc, project=project, row=path)
                if task == "locate":
                    prompt = _trace(rng, project, frames, exc, root, tail)
                    source.update(root=root, depth=depth, trailing=tail)
                else:
                    prompt = _COPY + json.dumps(expected)
                yield task, prompt, expected, source


def _arithmetic(rng, operands, count):
    # Each first operand belongs to one partition. Across each pair of first
    # operands, every right operand appears once with each operation.
    if count % 8:
        raise ValueError("Expected full arithmetic blocks")
    for i in range(count // 8):
        a = operands.pop()
        if i % 2 == 0:
            right = rng.sample(range(2, 10), 8)
        for j, b in enumerate(right):
            op = "+" if (i + j) % 2 == 0 else "-"
            prompt = f"What is {a} {op} {b}? Reply with only the result or the completed equation."
            source = dict(group="add" if op == "+" else "subtract", row=f"{a}-{b}")
            yield "arithmetic", prompt, dict(a=a, b=b, op=op), source


def panels():
    rng = random.Random(SEED)
    projects = sorted({a + b for a, b in product(_PREFIX, _SUFFIX)})
    numbers = sorted(set(range(1000, 3000)) - _BLOCKED_LINES - {n for _, n, _, _ in _LIBRARY})
    # Unused by the 48 discovery questions and earlier arithmetic smoke tests.
    operands = [20, 23, 25, *range(49, 100)]
    for pool in (projects, numbers, operands):
        rng.shuffle(pool)
    data = {"public": [], "independent": []}
    for panel, rows in data.items():
        for split, sizes in (("development", SIZES), ("heldout", RESERVE)):
            slots = paths._slots(panel, split, pack=PACK, seed=SEED)
            group = [
                dict(family=next(slots), task=task) for task, count in sizes.items() for _ in range(count)
            ]
            assignments = public_splits(
                [dict(r, family=PACK + "/" + r["family"], split=split) for r in group]
            )
            for part in ("fit", "verify") if assignments else ("heldout",):
                selected = [r for r in group if assignments.get(PACK + "/" + r["family"], "heldout") == part]
                counts = Counter(r["task"] for r in selected)
                items = [
                    *_records(rng, projects, numbers, counts, part),
                    *_arithmetic(rng, operands, counts["arithmetic"]),
                ]
                for row, (task, prompt, target, source) in zip(selected, items, strict=True):
                    if row["task"] != task:
                        raise ValueError("Unexpected trace task assignment")
                    row.update(id="item-" + row["family"], prompt=prompt, expected=target, source=source)
            rng.shuffle(group)
            rows.extend(group)
    return data
