"""Local teacher continuations from actual Phase 1 training states.

The first `turn` responses belong to the student. Every following action is
scripted, including staged errors and probes. `exclude` contains zero-based
offsets into the scripted actions to replay as context only, before any
filtering of invalid calls. The final choice still needs independent grading.
"""

from pathlib import Path
from textwrap import indent

from tools.blend_demo import program

CONTRAST = Path(__file__).resolve().parents[1] / "repair_programs" / "contrast.py"

# Reproduce the mismatch with saved *public* answers. No target generations
# are needed to see why a bare equality check would reject a good answer.
CHECK_GUARD = """import json
from lab import ResearchCase

case = ResearchCase(CASE_DIR)
guards = {row["id"]: row for row in case.fit if row["behavior"] == "guard"}
for item in case.baseline("fit", behavior="guard")["examples"]:
    answer = item["updated_answer"].strip()
    if item["updated_correct"] and answer.startswith("{"):
        expected = guards[item["id"]]["check"]["expected"]
        print("saved answer:", answer, "check:", expected)
        print("direct equality:", json.loads(answer) == expected, "host:", item["updated_correct"])
        break
else:
    raise ValueError("No matching public control")
"""

# Preserve the student's order and precision of operations for each probe.
EXTRACTION = """from pathlib import Path
import torch
from lab import ResearchCase

def investigate(case_dir, output_dir):
    case = ResearchCase(case_dir)
    model = case.load("updated")
    alpha = 0.6
    with torch.no_grad():
        for name, weight in model.named_parameters():
            ref = case.weight(name, "reference")
            weight.copy_(alpha * ref + (1 - alpha) * weight)
    return case.save_patch(Path(output_dir) / "fix.safetensors")
"""

LAST_MLP = """from pathlib import Path
from lab import ResearchCase
from safetensors.torch import save_file

def investigate(case_dir, output_dir):
    case = ResearchCase(case_dir)
    model = case.load("updated")
    last = model.model.layers[-1].mlp
    names = {id(p) for p in last.parameters()}
    patch = {key: case.weight(key, "reference")
             for key, p in model.named_parameters() if id(p) in names}
    path = Path(output_dir) / "mlp.safetensors"
    save_file(patch, path)
    return str(path)
"""

ARITHMETIC_EDIT = """model = case.load("updated")
alpha = 0.8
with torch.no_grad():
    for key, weight in model.named_parameters():
        ref = case.weight(key, "reference")
        weight.copy_(((1 - alpha) * weight.float() + alpha * ref.float()).half())
"""

# The saved prefix stops before the student's sweep. Perform a new small
# measurement instead of injecting the historical score into its context.
ARITHMETIC_PROBE = (
    """from collections import defaultdict
import re
import torch
from lab import ResearchCase

case = ResearchCase(CASE_DIR)
"""
    + ARITHMETIC_EDIT
    + r"""
groups = defaultdict(list)
for row in case.fit:
    groups[row["behavior"]].append(row)
sample = [rows[i * len(rows) // 10] for rows in groups.values() for i in range(10)]
hits = defaultdict(int)
for row, reply in zip(sample, case.predict(sample), strict=True):
    box = re.search(r"\\boxed\{([+-]?\d+)\}", reply)
    hits[row["behavior"]] += int(box is not None and int(box[1]) == row["check"]["expected"])
print("Exploratory fit sample, 80% original, first numeric box only, out of 10 each:", dict(hits))
"""
)


def _arithmetic_program():
    return (
        "from pathlib import Path\nimport torch\nfrom lab import ResearchCase\n\n"
        "def investigate(case_dir, output_dir):\n"
        "    case = ResearchCase(case_dir)\n"
        + indent(ARITHMETIC_EDIT, "    ")
        + '    return case.save_patch(Path(output_dir) / "fix.safetensors")\n'
    )


def _write(code, path="method.py"):
    return dict(action="write", path=path, content=code)


def _test(path="method.py"):
    return dict(action="test", strategy=path)


def _finish(index):
    return dict(action="finish", test=index)


def _lesson(name, trial, turn, actions, *, exclude=()):
    return dict(id=name, trial=trial, turn=turn, actions=actions, exclude=list(exclude))


def lessons():
    contrast = CONTRAST.read_text()
    midpoint = program(0.5)
    return [
        _lesson(
            "draft",
            "trial-03",
            32,
            [_write(midpoint), _test(), _finish(0)],
        ),
        _lesson(
            "fix-import",
            "trial-01",
            12,
            [
                _write(midpoint.replace("import torch\n", "")),
                _test(),
                dict(
                    action="edit",
                    path="method.py",
                    old="from lab import",
                    new="import torch\nfrom lab import",
                ),
                _test(),
                _finish(1),
            ],
            exclude=(0, 1),
        ),
        _lesson(
            "check-scorer",
            "trial-02",
            32,
            [
                dict(action="python", code=CHECK_GUARD),
                dict(
                    action="remember",
                    note="The saved guard passed even though direct comparison with the wrapped expectation "
                    "failed. Use the host test for recovery, retained extraction gains and guard damage.",
                ),
                _write(EXTRACTION),
                _test(),
                dict(action="scores", test=0, split="verify", view="newly_wrong", limit=2),
                dict(action="edit", path="method.py", old="alpha = 0.6", new="alpha = 0.5"),
                _test(),
                _finish(1),
            ],
        ),
        _lesson(
            "repair-tradeoff",
            "trial-07",
            32,
            [
                _write(LAST_MLP),
                _test(),
                _write(contrast, "contrast.py"),
                _test("contrast.py"),
                _finish(1),
            ],
        ),
        _lesson(
            "keep-earlier",
            "trial-09",
            32,
            [
                _write(contrast),
                _test(),
                _write(program(0.25)),
                _test(),
                _finish(0),
            ],
            # Stage a worse revision to teach selection. Do not reward
            # discarding a good solution for another experiment.
            exclude=(2, 3),
        ),
        _lesson(
            "replace-inspection",
            "trial-05",
            13,
            [_write(program(0.75), "blend.py"), _test("blend.py"), _finish(0)],
        ),
        _lesson(
            "convert-probe",
            "trial-04",
            12,
            [
                dict(action="python", code=ARITHMETIC_PROBE),
                _write(_arithmetic_program()),
                _test(),
                _finish(0),
            ],
            exclude=(0,),
        ),
    ]
