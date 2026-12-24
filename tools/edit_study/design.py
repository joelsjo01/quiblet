"""One fixed offline comparison of two equal-size adapters and frozen Bonsai."""

from pathlib import Path

from quiblet import investigator as gen
from quiblet.learning import validate_sampling
from quiblet.learning.teacher import make_teacher, native_answer
from quiblet.supervision import fingerprint
from quiblet.team_investigator import ROOT, validate_config
from quiblet.workspace_tools import team_tools
from tools.edit_study import lessons, optimizer
from tools.feedback_screen import inputs
from tools.feedback_screen.runner import _sources as verification_sources

OUTPUT = ROOT / "artifacts/edit-study-20261224"
ARMS = ("base", *optimizer.ARMS)
SECONDS = 10_800
TURNS = 32
PARENT = "8e6de7c95f072724734a23c1e2c367c86deb5758b43004bb4be000aba03cf8c5"


def sources():
    return {
        **verification_sources(),
        **{str(p.relative_to(ROOT)): gen.sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
    }


def config(original):
    # Native direct tool mode. Keep lower-ranked action names in sampling
    # support on the calibration example, including the frozen control.
    qwen = original["models"]["qwen"]
    qwen = dict(qwen, sampling=dict(qwen["sampling"], temp=0.7, top_p=0.97))
    cfg = dict(
        original,
        models={"qwen": qwen},
        edit_study=True,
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
    # All six orderings across two independent seeds per case. Complete
    # the first matched triplet on each target before starting replication.
    n = 0
    for repeat, order in enumerate((ARMS, ARMS[::-1])):
        for i, case in enumerate(inputs.CASE_IDS):
            for arm in order[i:] + order[:i]:
                n += 1
                queue.append(
                    dict(
                        id=f"trial-{n:02}",
                        kind="evaluate",
                        policies=["attempt"],
                        case=case,
                        arm=arm,
                        seed=631 + 10 * repeat + i,
                    )
                )
    return queue


def preflight():
    code = sources()
    original = inputs.inputs()
    train = lessons.cases()
    targets = original["cases"]
    cfg = config(original["config"])
    queue = jobs()
    if (
        gen.sha(OUTPUT.parent / "corrective-sft-20261222/report.json") != PARENT
        or set(train) & set(targets)
        or targets.keys() != set(inputs.CASE_IDS)
        or len(train) != 6
        or any(c["split"] != "train" or c["id"] != k for k, c in {**train, **targets}.items())
        or set(c["panel_sha256"] for c in train.values()) & set(c["panel_sha256"] for c in targets.values())
        or len({j["id"] for j in queue}) != len(queue)
    ):
        raise ValueError("Expected distinct teaching and comparison tasks in the reviewed training split")
    for j in queue:
        if j["kind"] == "teach":
            make_teacher(j["teacher"], OUTPUT / "unused")
            for action in j["teacher"]["actions"]:
                native_answer(action, team_tools(config=cfg))
    spec = dict(
        version=1,
        config=cfg,
        model=original["model"],
        base=original["base"],
        settings=dict(
            original["settings"], epochs=optimizer.SETTINGS["epochs"], sft_lr=optimizer.SETTINGS["lr"]
        ),
        cases=dict(version=1, cases=list(train.values()) + list(targets.values())),
        jobs=queue,
        controls=original["controls"],
        wall_seconds=SECONDS,
        max_turns=TURNS,
        runner_sources=code,
        arms=optimizer.ARMS,
        provenance=dict(
            original["provenance"], prior_report_sha256=PARENT, script_sha256=fingerprint(lessons.lessons())
        ),
    )
    if code != sources():
        raise ValueError("Changed study during preflight")
    return spec
