"""Matched local comparisons. Change the investigator or its workspace separately."""

import re
from pathlib import Path

from quiblet import investigator as gen
from quiblet.cases import verified_json
from quiblet.learning import validate_sampling
from quiblet.learning.teacher import make_teacher
from quiblet.supervision import fingerprint
from quiblet.team_investigator import ROOT, validate_config
from quiblet.workspace_tools import team_tools
from tools.edit_study import inputs, lessons, optimizer, workspace_results

ARMS = ("base", *optimizer.ARMS)
SECONDS = 10_800
TURNS = 32
QUERY_FIT = "7c95dc07ee787ae356cc2882e10ea74b0ce3d17eb87e64e90f84fc895f3c295c"


def output(name):
    """Keep separate registrations for runs with different source revisions."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", name):
        raise ValueError("Use a short lowercase study name with letters, digits, hyphens or underscores")
    root = ROOT / "artifacts" / f"edit-study-{name}"
    if root.resolve() != root:
        raise ValueError("Unexpected output alias")
    return root


def sources():
    return {str(path.relative_to(ROOT)): gen.sha(path) for path in sorted(Path(__file__).parent.glob("*.py"))}


def config(original):
    """Use the same guided workspace for fresh lessons and all three investigator arms."""
    # Native direct tool mode. Keep lower-ranked action names in sampling
    # support on the calibration example, including the frozen control.
    qwen = original["models"]["qwen"]
    qwen = dict(qwen, sampling=dict(qwen["sampling"], temp=0.7, top_p=0.97))
    cfg = dict(
        original,
        models={"qwen": qwen},
        edit_study=True,
        edit_probe=True,
        edit_tests=6,
        enable_thinking=False,
        learning_max_turns=TURNS,
        supervision=dict(original["supervision"], wall_seconds=SECONDS),
    )
    cfg.pop("reasoning_effort", None)
    validate_config(cfg)
    validate_sampling(qwen["sampling"])
    return cfg


def jobs():
    queue = [
        dict(
            id=row["id"],
            kind="teach",
            case=row["case"],
            seed=650 + i,
            teacher=dict(provider="scripted", actions=row["actions"]),
            exclude=row["exclude"],
            initial_error=row["initial_error"],
        )
        for i, row in enumerate(lessons.lessons())
    ]
    queue.append(dict(id="fit", kind="sft"))
    return queue + trials(ARMS, 631)


def trials(arms, first_seed):
    # All six orderings across two independent seeds per case. Complete
    # the first matched triplet on each target before starting replication.
    queue = []
    for repeat, order in enumerate((arms, arms[::-1])):
        for i, case in enumerate(inputs.CASE_IDS):
            for arm in order[i:] + order[:i]:
                queue.append(
                    dict(
                        id=f"trial-{len(queue) + 1:02}",
                        kind="evaluate",
                        policies=["attempt"],
                        case=case,
                        arm=arm,
                        seed=first_seed + 10 * repeat + i,
                    )
                )
    return queue


def workspace_jobs():
    return trials(workspace_results.ARMS, 731)


def workspaces(cfg):
    """Pin the historical arms independently of the workspace used for new lessons."""
    control = {k: v for k, v in cfg.items() if k not in {"edit_probe", "edit_tests"}}
    variants = dict(
        current=control,
        inspect=dict(control, edit_probe=True),
        six=dict(control, edit_probe=True, edit_tests=6),
    )
    for variant in variants.values():
        validate_config(variant)
    return variants


def settings(original):
    return dict(original["settings"], epochs=optimizer.SETTINGS["epochs"], sft_lr=optimizer.SETTINGS["lr"])


def query_policy(original):
    """Use the same verified checkpoint for workspace comparisons and student prefixes."""
    folder = output("20261224") / "jobs/fit/update"
    fit = verified_json(folder / "fit.json", QUERY_FIT)
    policy = fit["policies"]["query"]
    if (
        fit["versions"] != original["provenance"]["worker_versions"]
        or policy["base"] != original["base"]["base"]
    ):
        raise ValueError("Expected the original query adapter and worker versions")
    dims = gen.read(Path(original["model"]) / "config.json")["text_config"]
    optimizer._verify_adapter(folder, "query", policy, original["base"]["base"], dims)
    return policy


def workspace_plan():
    code = sources()
    original = inputs.inputs()
    variants = workspaces(config(original["config"]))
    policy = query_policy(original)
    if code != sources() or tuple(variants) != workspace_results.ARMS:
        raise ValueError("Workspace comparison changed during preflight")
    return dict(
        version=1,
        config=variants["current"],
        model=original["model"],
        base=original["base"],
        settings=original["settings"],
        cases=dict(version=1, cases=list(original["cases"].values())),
        jobs=workspace_jobs(),
        controls=original["controls"],
        wall_seconds=SECONDS,
        max_turns=TURNS,
        runner_sources=code,
        workspaces=variants,
        policy=policy,
        provenance=dict(original["provenance"], fit_sha256=QUERY_FIT),
    )


def preflight():
    code = sources()
    original = inputs.inputs()
    targets = original["cases"]
    cfg = config(original["config"])
    queue = jobs()
    teaching = [j for j in queue if j["kind"] == "teach"]
    train = {j["case"]: original["train"].get(j["case"]) for j in teaching}
    if (
        set(train) & set(targets)
        or targets.keys() != set(inputs.CASE_IDS)
        or original["controls"].keys() != targets.keys()
        or len(train) != len(teaching)
        or len(teaching) != 6
        or any(not c or c["split"] != "train" or c["id"] != k for k, c in {**train, **targets}.items())
        or set(c["panel_sha256"] for c in train.values()) & set(c["panel_sha256"] for c in targets.values())
        or len({j["id"] for j in queue}) != len(queue)
    ):
        raise ValueError("Expected distinct teaching and comparison tasks in the reviewed training split")
    tools = team_tools(config=cfg)
    for j in teaching:
        make_teacher(j["teacher"], ROOT / "artifacts/teacher-ledger.jsonl", tools=tools)
    spec = dict(
        version=1,
        config=cfg,
        model=original["model"],
        base=original["base"],
        settings=settings(original),
        cases=dict(version=1, cases=list(train.values()) + list(targets.values())),
        jobs=queue,
        controls=original["controls"],
        wall_seconds=SECONDS,
        max_turns=TURNS,
        runner_sources=code,
        arms=optimizer.ARMS,
        # Preserve the original study's lesson identity independently of job seeds and scheduling.
        provenance=dict(original["provenance"], script_sha256=fingerprint(lessons.lessons())),
    )
    if code != sources():
        raise ValueError("Changed study during preflight")
    return spec
