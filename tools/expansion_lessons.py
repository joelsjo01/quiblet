"""Collect one offline matched pair and recompute case-balanced batches across studies."""

import fcntl
from contextlib import ExitStack
from pathlib import Path

from quiblet import investigator
from quiblet.cases import digest, publish_json, read_json
from quiblet.learning import branches, cases, plan, study
from quiblet.learning.teacher import native_answer
from quiblet.supervision import fingerprint
from quiblet.team_investigator import team_tools
from tools import blend_demo, lesson_export

OPENING = 4
TURNS = 12
SECONDS = 7200


def _selection(actions):
    """A later public experiment may legitimately lose to an earlier one."""
    if (
        not isinstance(actions, list)
        or not actions
        or any(not isinstance(a, dict) or "action" not in a for a in actions)
    ):
        raise ValueError("Expected a list of scripted actions")
    steps = actions[:-1] if actions[-1]["action"] == "stop" else actions
    if (
        not steps
        or len(actions) > TURNS - OPENING
        or steps[-1]["action"] != "finish"
        or any(a["action"] in ("stop", "finish") for a in steps[:-1])
    ):
        raise ValueError("Expected one finish within the remaining teacher budget")
    selected = steps[-1].get("test")
    if type(selected) is not int or not 0 <= selected < sum(a["action"] == "test" for a in steps):
        raise ValueError("Finish must select a tested repair")
    return selected


def _opening(root, job, results, entry):
    snapshot = results[job["id"]].get("snapshot")
    session = root / "jobs" / job["id"] / "attempt/session"
    if (
        not snapshot
        or job.get("policy", "base") != "base"
        or job["turns"] != OPENING
        or snapshot["turns"] != OPENING
        or snapshot["prefix_seed"] != job["seed"]
        or snapshot["case_sha256"] != fingerprint(entry)
        or Path(snapshot["directory"]) != session
        or branches.seal(session) != snapshot
    ):
        raise ValueError("Expected a sealed four-turn base student snapshot for this case")
    record = read_json(session / "session.json")
    if record["learning"]["policy"] != results["base"]["policy"]:
        raise ValueError("Student did not open with the frozen investigator")
    if record["tests"] or any(a["action"] == "test" for row in record["turns"] for a in row["actions"]):
        raise ValueError("A prior student test makes the scripted comparison invalid")


def teach(entry, output: Path, actions: list, seed: int):
    """Freeze both scripts before sampling. Failed attempts stay in output/study for review."""
    if entry["split"] != "train":
        raise ValueError("Only training cases can supply lessons")
    _selection(actions)
    output = Path(output).resolve()
    if output.is_relative_to(Path(entry["directory"]).resolve()):
        raise ValueError("Keep lessons outside the case")
    output.mkdir(parents=True, exist_ok=False)
    root = output / "study"
    case = entry["id"]
    opening = dict(id="opening", kind="prefix", case=case, policy="base", seed=seed, turns=OPENING)
    teacher = dict(provider="scripted", actions=actions)
    clean = dict(id="demo", kind="teach", case=case, teacher=teacher)
    correction = dict(clean, id="recovery", prefix=opening["id"])
    spec = dict(
        version=1,
        model=str(investigator.BONSAI_DIRECTORY),
        config=str(blend_demo.CONFIG),
        cases="registry.json",
        wall_seconds=SECONDS,
        max_turns=TURNS,
        jobs=[opening],
    )
    publish_json(output / "registry.json", {"version": 1, "cases": [entry]})
    publish_json(output / "observe.json", spec)
    # Native calls render arguments in insertion order. Preserve the teacher's token order.
    investigator.write(output / "lessons.json", dict(spec, jobs=[opening, clean, correction]))
    full = plan.resolve(output / "lessons.json")
    results = study.run(dict(full, jobs=[opening]), root)
    _opening(root, opening, results, entry)
    study.run(full, root, extend=True)
    return lesson_export.export(root, output / "matched", [(clean["id"], correction["id"])])


def _training(registry):
    """The general registry permits shared panels within a split. Require fresh evidence here."""
    entries, updates, questions = {}, set(), set()
    for entry in cases.validate_plan(registry)["cases"]:
        if entry["split"] != "train":
            continue
        private = cases._private(entry)
        updated = private["weight_identities"][1]
        panel = read_json(entry["panel"])
        if "screen" in private:
            files = read_json(Path(private["bundle"]) / "case.json")["files"]
            keys = cases._screen_partitions(Path(panel["screen"]), files["updated/tokenizer.json"])[
                "development"
            ]
        else:
            keys = set(cases._question_keys(panel["rows"]))
            keys.update(
                key
                for split, key in cases._rendered_keys(private, cases._causal_parts(private, panel))
                if split == "check"
            )
        if updated in updates or not questions.isdisjoint(keys):
            raise ValueError("Repeated update or overlapping independent training evidence")
        updates.add(updated)
        questions.update(keys)
        entries[entry["id"]] = entry
    if not entries:
        raise ValueError("No training cases")
    return entries


def _pairs(spec, entries):
    pairs = {}
    plan._validate_jobs(spec, spec["cases"])
    for job in spec["jobs"]:
        if job["kind"] == "teach":
            key = job["case"]
            arm = "correction" if "prefix" in job else "clean"
            if (
                key not in entries
                or entries[key] not in spec["cases"]["cases"]
                or job["teacher"]["provider"] != "scripted"
                or arm in pairs.setdefault(key, {})
            ):
                raise ValueError("Unregistered, duplicate or non-scripted lesson")
            pairs[key][arm] = job
        elif job["kind"] != "prefix" and not (job["kind"] == "evaluate" and job["policies"] == ["base"]):
            raise ValueError("Expected an offline data collection study")
    if not pairs or any(pair.keys() != {"clean", "correction"} for pair in pairs.values()):
        raise ValueError("Require one complete clean and correction pair per case")
    return pairs


def _collect(root, entries, arms, audit):
    spec, jobs, summary = lesson_export._history(root)
    base = summary["results"]["base"]["policy"]
    config = spec["config"]
    if (
        base["adapter"] is not None
        or base["sha256"] != digest(Path(spec["model"]) / "quiblet-manifest.json")
        or spec["max_turns"] != TURNS
        or spec["wall_seconds"] != SECONDS
        or config.get("learning_offline") is not True
        or read_json(root / "config.json") != config
    ):
        raise ValueError("Changed base, budget or offline collection settings")
    contract = dict(model=spec["model"], base=base, config_sha256=fingerprint(config))
    if audit.setdefault("contract", contract) != contract:
        raise ValueError("Cannot combine different investigator settings")
    audit["studies"][str(root)] = dict(
        study_sha256=digest(root / "study.json"),
        plan_sha256=summary["plan_sha256"],
        identity=summary["identity"],
    )
    for key, pair in _pairs(spec, entries).items():
        if key in audit["pairs"]:
            raise ValueError("Repeated training case across studies")
        entry = entries[key]
        prefix = pair["correction"]["prefix"]
        _opening(root, jobs[prefix], summary["results"], entry)
        teacher = pair["clean"]["teacher"]
        selected = _selection(teacher["actions"])
        if teacher != pair["correction"]["teacher"]:
            raise ValueError("Teacher scripts differ between arms")
        tools = team_tools(config=config)
        answers = [native_answer(a, tools) for a in teacher["actions"] if a["action"] != "stop"]
        script = fingerprint(teacher)
        for arm, job in pair.items():
            attempt, record = lesson_export._lesson(
                root, jobs, summary, job["id"], entry, arm == "correction"
            )
            grade = attempt["grade"]
            calls = record["generations"][grade["start_turn"] :]
            if (
                grade["test"] != selected
                or grade["policy_sha256"] != base["sha256"]
                or record["learning"]["policy"] != base
                or [g["final_response"] for g in calls] != answers
                or any(
                    g["teacher"]["script_sha256"] != script or g["teacher"]["index"] != i
                    for i, g in enumerate(calls)
                )
            ):
                raise ValueError("Unexpected lesson selection, policy or script")
            arms[arm].append((attempt, record))
        evidence = {lesson_export._evidence(*lessons[-1]) for lessons in arms.values()}
        if len(evidence) != 1:
            raise ValueError("Different patches or measured outcomes between arms")
        audit["pairs"][key] = dict(
            study=str(root),
            clean=pair["clean"]["id"],
            correction=pair["correction"]["id"],
            case_sha256=fingerprint(entry),
            evidence_sha256=evidence.pop(),
            selected=selected,
        )


def combine(registry: dict, studies: list[Path], output: Path):
    """Rebuild both batches from sealed sessions, with equal case mass across all input studies."""
    entries = _training(registry)
    roots = [Path(p).resolve() for p in studies]
    output = Path(output).resolve()
    if (
        output.exists()
        or any(output.is_relative_to(p) for p in roots)
        or any(
            output.is_relative_to(Path(c["directory"]).resolve())
            for c in registry["cases"]
            if "directory" in c
        )
    ):
        raise ValueError("Use a fresh output directory outside cases and studies")
    audit = dict(registry_sha256=fingerprint(registry), studies={}, pairs={})
    arms = {"clean": [], "correction": []}
    with ExitStack() as stack:
        for root in roots:
            lock = stack.enter_context((root / "LOCK").open("rb"))
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            _collect(root, entries, arms, audit)
        if audit["pairs"].keys() != entries.keys():
            raise ValueError("All registered training cases must have a matched pair")
        return lesson_export.publish(output, arms, audit["contract"]["model"], audit)
