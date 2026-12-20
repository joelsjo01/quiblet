"""Compare every registered strategy on public data. Teach difficult, observable choices."""

import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from quiblet import causal_case, causal_lab, research_investigator as flow
from quiblet.cases import digest, publish_json, read_json
from quiblet.learning import comparison
from quiblet.learning.assessment import score_outcomes
from quiblet.learning.failures import execution_failed
from quiblet.supervision import ExecutionControl, fingerprint
from tools import blend_demo

PROGRAMS = Path(__file__).with_name("repair_programs")
METHODS = {"sparse", "contrast", "attention", "depth", "columns", "residual"}


EXTRA = {"rows", "align", "margin", "spectral"}
# Same observation program on all fresh lessons. No hidden case-specific constants.
INSPECT = """from lab import ResearchCase
case = ResearchCase(CASE_DIR)
assert case.indices["reference"].keys() == case.indices["updated"].keys()
print(case.info["execution"])
for role, index in case.indices.items():
    print(role, len(index), "weights in", len(set(index.values())), "shards")
seen = set()
for row in case.baseline("fit")["examples"]:
    pair = row["reference_correct"], row["updated_correct"]
    key = row["behavior"], pair
    if pair[0] != pair[1] and key not in seen:
        print(key, row["reference_answer"][-160:], row["updated_answer"][-160:])
        seen.add(key)

import torch
changes = []
for name in case.indices["updated"]:
    if not name.endswith(("embed_tokens.weight", "gate_proj.weight", "q_proj.weight", "w2.weight")):
        continue
    a, b = case.weight(name, "reference"), case.weight(name)
    if a.ndim != 2 or a.shape != b.shape:
        continue
    scores = []
    for x, y in zip(a.split(512), b.split(512)):
        x, y = x.float(), y.float()
        scores.append((x-y).norm(dim=1) / (x.norm(dim=1)+y.norm(dim=1)).clamp_min(1e-8))
    scores = torch.cat(scores)
    changes.append((float(scores.max()), float(scores.median()), name))
print("Largest relative row shifts, median and tensor", sorted(changes, reverse=True)[:5])
"""


def _public_inputs(entry, controls):
    """Read the grading contract, never the independent screen or its control results."""
    directory = Path(entry["directory"]).resolve()
    path = directory / "private.json"
    if (
        entry["split"] != "train"
        or path.is_symlink()
        or digest(path) != entry["private_sha256"]
        or digest(entry["panel"]) != entry["panel_sha256"]
    ):
        raise ValueError("Expected an intact training case")
    private, _ = causal_case.load_private(path)
    panel = read_json(entry["panel"])
    if (
        private["healthy"]
        or Path(private["bundle"]) != directory / "bundle"
        or "screen" not in private
        or panel["private_sha256"] != entry["private_sha256"]
        or panel["split"] != "train"
    ):
        raise ValueError("Expected the original training catalog")
    # Omit even the path to the independent screen from the public grader.
    rules = {k: panel[k] for k in ("contract", "max_stable_damage")}
    registered = read_json(controls / "registration.json")
    selection = read_json(controls / "selection.json")
    if (
        registered["case"] != entry
        or selection["case_sha256"] != fingerprint(entry)
        or registered["source_sha256"] != digest(comparison.__file__)
        or registered["qualification_sha256"] != selection["qualification_sha256"]
    ):
        raise ValueError("Public control selection does not match this case")
    fractions = registered["fractions"]
    if (
        not fractions
        or len(set(fractions)) != len(fractions)
        or any(type(f) not in (int, float) or not 0 < f < 1 for f in fractions)
    ):
        raise ValueError("Expected distinct interior blend fractions")
    for i, (row, fraction) in enumerate(zip(selection["public"], [0.0, 1.0, *fractions], strict=True)):
        if (
            row["index"] != i
            or row["reference_fraction"] != fraction
            or row["rank"] != list(comparison._rank(row["outcome"], fraction))
            or digest(controls / f"candidate-{i}/public.json") != row["public_sha256"]
        ):
            raise ValueError("Public controls or ranks changed")
    blends = sorted(selection["public"][2:], key=lambda b: b["rank"], reverse=True)
    if blends[0]["index"] != selection["choices"]["blend"]:
        raise ValueError("Public blend selection changed")
    return private, rules, blends


def _trial(private, rules, pair, output, method, program, blend=None):
    """Retain code, worker logs and public answers. Recreate large patches from code at teaching time."""
    start = time.monotonic()
    name, code = program
    folder = output / Path(name).stem
    source = folder / "source"
    source.mkdir(parents=True)
    (source / name).write_text(code)
    record = dict(
        method=method,
        strategy=name,
        source_sha256=digest(source / name),
        reference_fraction=blend["reference_fraction"] if blend else None,
    )
    control = ExecutionControl(stop_path=output / "STOP")
    with TemporaryDirectory(dir=folder) as tmp:
        run = Path(tmp) / "run"
        result = flow.run_strategy(
            source,
            name,
            private["bundle"],
            run,
            interpreter=str(flow.ROOT / ".venv/bin/python"),
            control=control,
        )
        publish_json(folder / "run.json", result)
        if (run / "execution").is_dir():
            shutil.copytree(run / "execution", folder / "execution")
        if execution_failed(result["execution"]) or control.poll():
            raise RuntimeError(f"Unreliable or interrupted public worker for {name}")
        if not result["patch"]:
            if blend:
                raise ValueError("Recorded blend failed to replay")
            return dict(record, status="invalid", seconds=time.monotonic() - start)
        patch = Path(result["patch"])
        checksum = digest(patch)
        if checksum != result["patch_sha256"] or (blend and checksum != blend["patch_sha256"]):
            raise ValueError("Changed patch or unreproducible blend")
        path = folder / "public.json"
        rows = comparison._public(private, rules, pair, patch, path, None, control)
        outcome = score_outcomes(rows, **rules)
        if blend and outcome != blend["outcome"]:
            raise ValueError("Public blend replay disagrees with control")
        if control.poll() or digest(source / name) != record["source_sha256"]:
            raise RuntimeError("Interrupted comparison or changed source")
        # Fraction breaks ties between blends only. Stable order resolves ties between methods.
        rank = list(comparison._rank(outcome, 0.0)[:-1])
        return dict(
            record,
            status=outcome["status"],
            patch_sha256=checksum,
            public_sha256=digest(path),
            outcome=outcome,
            rank=rank,
            seconds=time.monotonic() - start,
        )


def program(name):
    if name not in METHODS | EXTRA:
        raise ValueError("Unknown repair")
    folder = Path(__file__).with_name("diversity_programs") if name in EXTRA else PROGRAMS
    path = folder / f"{name}.py"
    return path.name, path.read_text()


def _blend(row):
    fraction = row["reference_fraction"]
    return "blend_" + str(fraction).replace(".", "_") + ".py", blend_demo.program(fraction)


def _visible(row):
    # Same six public counts the investigator can sum across FIT and VERIFY.
    f = row["outcome"]["items"]
    return tuple(f[k] for k in ("recovered", "lost", "retained", "gains", "damaged", "stable"))


def _note(tests):
    lines = []
    for i, row in enumerate(tests):
        r, lost, g, n, d, s = _visible(row)
        lines.append(
            f"Test {i} on public examples recovered {r}/{lost} losses, "
            f"kept {g}/{n} gains and broke {d}/{s} stable answers."
        )
    return {"action": "remember", "note": " ".join(lines)}


def contrast(candidates):
    ranked = sorted((r for r in candidates if "rank" in r), key=lambda r: r["rank"], reverse=True)
    if not ranked or not ranked[0]["outcome"]["success"]:
        return None
    winner = ranked[0]

    # Avoid gratuitous ties and comparisons the student cannot distinguish.
    def distinguishable(row):
        w, r = _visible(winner), _visible(row)
        if w[1::2] != r[1::2]:
            raise ValueError("Compared repairs on different public populations")
        return w[0] > r[0] or w[2] > r[2] or w[4] < r[4]

    weaker = [
        row
        for row in ranked[1:]
        if row["patch_sha256"] != winner["patch_sha256"]
        and row["rank"][:2] < winner["rank"][:2]
        and distinguishable(row)
        and row["outcome"]["status"] == "graded"
    ]
    if not weaker:
        return None

    def challenge(row):
        w, r = winner["outcome"]["items"], row["outcome"]["items"]
        tradeoff = (w["recovered"] - r["recovered"]) * (w["retained"] - r["retained"]) < 0
        return (
            r["proposed"] > w["proposed"],
            row["outcome"]["success"],
            tradeoff,
            r["damaged"] > w["damaged"],
            row["method"] != winner["method"],
            row["rank"],
        )

    return winner, max(weaker, key=challenge)


def _lesson(tests, programs, selected):
    actions = [{"action": "python", "code": INSPECT}]
    for test in tests:
        name = test["strategy"]
        actions.extend(
            [
                {"action": "write", "path": name, "content": programs[name]},
                {"action": "test", "strategy": name},
            ]
        )
    return actions + [
        _note(tests),
        {"action": "finish", "test": selected},
        {"action": "stop", "reason": "The intended test was invalid."},
    ]


def select(entry, controls, output, recipe):
    alternatives = recipe["alternatives"]
    if (
        type(recipe["first"]) is not bool
        or not isinstance(alternatives, list)
        or not set(alternatives) <= METHODS | EXTRA
        or len(set(alternatives)) != len(alternatives)
    ):
        raise ValueError("Expected a fixed presentation order and distinct reviewed methods")
    start = time.monotonic()
    output, controls = output.resolve(), controls.resolve()
    if output.is_relative_to(Path(entry["directory"]).resolve()) or output.is_relative_to(controls):
        raise ValueError("Comparison overlaps evidence")
    checksum = digest(controls / "selection.json")
    private, rules, blends = _public_inputs(entry, controls)
    case = causal_lab.ResearchCase(private["bundle"])
    output.mkdir(parents=True)
    specs = [("blend", _blend(b), b) for b in blends]
    specs.extend((m, program(m), None) for m in alternatives)
    sources = {p: text for _, (p, text), _ in specs}
    if len(sources) != len(specs):
        raise ValueError("Duplicate program")
    publish_json(
        output / "registration.json",
        dict(
            case_sha256=fingerprint(entry),
            selection_sha256=checksum,
            recipe=recipe,
            programs_sha256=fingerprint(sources),
        ),
    )
    candidates = []
    for method, source, blend in specs:
        result = _trial(private, rules, case, output, method, source, blend)
        publish_json(output / Path(result["strategy"]).stem / "result.json", result)
        candidates.append(result)
    tests, selected, actions = [], None, None
    pair = contrast(candidates)
    if pair:
        winner, runner = pair
        shown = pair if recipe["first"] else (runner, winner)
        fields = ("method", "strategy", "source_sha256", "reference_fraction", "patch_sha256")
        tests = [{k: row[k] for k in fields} for row in shown]
        selected = 0 if recipe["first"] else 1
        actions = _lesson(shown, sources, selected)
    if digest(controls / "selection.json") != checksum:
        raise ValueError("Changed public controls")
    choice = dict(
        case_sha256=fingerprint(entry),
        selection_sha256=checksum,
        candidates=candidates,
        tests=tests,
        selected=selected,
        method=winner["method"] if pair else None,
        patch_sha256=winner["patch_sha256"] if pair else None,
        actions_sha256=fingerprint(actions) if pair else None,
        seconds=time.monotonic() - start,
    )
    publish_json(output / "choice.json", choice)
    return actions
