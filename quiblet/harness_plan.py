"""Resolve a development comparison into immutable inputs and a balanced schedule."""

import re
from copy import deepcopy
from pathlib import Path

from . import harness_assessment, investigator as gen
from .learning import validate_sampling
from .learning.cases import LABELS, TACTLM_ENDPOINTS
from .supervision import fingerprint
from .team_investigator import ROOT, _sources, team_tools, validate_config

CONFIG = ROOT / "configs/investigator_bonsai_from_scratch.json"
MODEL = gen.BONSAI_DIRECTORY
DEFAULT_ARM = {"opening": "current", "reasoning": "xhigh", "memory": "current"}
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")


def opening_pilot(directory):
    directory = Path(directory).resolve()
    private = gen.read(directory / "private.json")
    if private.get("models") != TACTLM_ENDPOINTS or "screen" not in private:
        raise ValueError("Use the registered TactLM screen in the original order")
    return {
        "version": 1,
        "assignment": "guided",
        "seeds": [121, 232, 343],
        "max_turns": 8,
        "wall_seconds": 4500,
        "arms": {"current": {}, "program_first": {"opening": "program_first"}},
        "cases": [
            {
                "id": "tactlm",
                "kind": "natural",
                "family": "qwen2",
                "lineage": "tactlm-qwen05b",
                "mechanism": "specialization",
                "split": "development",
                "directory": str(directory),
                "private_sha256": gen.sha(directory / "private.json"),
            }
        ],
    }


def day_run(directory):
    """One public development start, bounded by elapsed time and normal stop rules."""
    return {
        **opening_pilot(directory),
        "seeds": [121],
        "wall_seconds": 24 * 60 * 60,
        "max_turns": None,
        "arms": {"workspace": {"opening": "workspace", "memory": "compact"}},
    }


def _config(base, plan, options):
    config = deepcopy(base)
    actions = plan.get("prefix", [])
    config.update(
        learning_offline=True,
        repair_assignment=plan["assignment"] == "guided",
        reasoning_effort=options["reasoning"],
    )
    if options["max_turns"] is None:
        config.pop("learning_max_turns", None)
        # All arms see the same page size. Explicit read lengths still take precedence.
        config["read_page_characters"] = 4096
    else:
        # Registered turn-limited pilots used the original 12,000-character default.
        config.pop("read_page_characters", None)
        config["learning_max_turns"] = options["max_turns"] + len(actions)
    config["supervision"].update(
        wall_seconds=plan["wall_seconds"], rationale="Identical elapsed allowance per frozen investigation."
    )
    team = config["team"]
    # "current" in these historical plans denotes the pre-workspace control.
    team.pop("opening", None)
    team["continuity"].pop("test_memory", None)
    if options["opening"] != "current":
        team["opening"] = options["opening"]
    # A controlled fork has one immutable prefix config. Its post-fork memory
    # treatment lives in the audited branch record, never in the supplied history.
    if not actions and options["memory"] != "current":
        team["continuity"]["test_memory"] = options["memory"]
    if plan.get("rebuild_after_test"):
        team["continuity"]["rebuild_after_test"] = True
    validate_config(config)
    tools = team_tools(config=config)
    gen.template_options({"config": config, "tools": tools, "tools_sha256": fingerprint(tools)}, "qwen")
    return config


def _arms(plan, base):
    arms = plan["arms"]
    diagnostic = "prefix" in plan
    timed = plan["max_turns"] is None
    if timed and diagnostic:
        raise ValueError("Assisted diagnostics require a decision ceiling")
    if not isinstance(arms, dict) or not (1 if diagnostic or timed else 2) <= len(arms) <= 4:
        raise ValueError("Use 2 to 4 arms for a pilot. Diagnostics and time-only runs allow a single arm")
    if diagnostic and (not isinstance(plan["prefix"], list) or not plan["prefix"]):
        raise ValueError("A diagnostic requires a nonempty prefix")
    settings, configs = {}, {}
    defaults = {**DEFAULT_ARM, "max_turns": plan["max_turns"]}
    for name, changes in arms.items():
        if (
            not isinstance(name, str)
            or not _NAME.fullmatch(name)
            or not isinstance(changes, dict)
            or set(changes) - defaults.keys()
            or name.casefold() in settings
        ):
            raise ValueError("Expected distinct simple arm names and declared changes")
        options = {**defaults, **changes}
        if "max_turns" in changes and (
            timed
            or diagnostic
            or type(options["max_turns"]) is not int
            or not 1 <= options["max_turns"] <= plan["max_turns"]
        ):
            raise ValueError("Only autonomous arms may reduce the decision ceiling")
        if (
            options["memory"] not in ("current", "compact", "detailed")
            or options["reasoning"] not in ("xhigh", "medium")
            or options in settings.values()
        ):
            raise ValueError("Invalid or repeated harness configuration")
        settings[name.casefold()] = options
        configs[name] = _config(base, plan, options)
    first = next(iter(configs.values()))
    if diagnostic:
        from .harness_diagnostics import validate_actions

        if any(c != first for c in configs.values()) or len(plan["cases"]) != 1:
            raise ValueError("An assisted comparison shares one case and varies only test memory")
        validate_actions(plan["prefix"], first)
    return configs


def _cases(plan):
    cases = plan["cases"]
    if not isinstance(cases, list) or not cases:
        raise ValueError("Supply at least one development case")
    ids, scopes = set(), {}
    for case in cases:
        if (
            not isinstance(case, dict)
            or not LABELS <= case.keys()
            or not all(isinstance(case[k], str) and case[k].strip() for k in LABELS)
            or not _NAME.fullmatch(case["id"])
            or case["id"].casefold() in ids
            or case["split"] != "development"
            or case["kind"] not in ("natural", "constructed")
        ):
            raise ValueError("Use unique, labeled development cases only")
        ids.add(case["id"].casefold())
        scope, _ = harness_assessment.require_case(case)
        scopes[case["id"]] = scope
        if scope == "healthy" and plan["assignment"] != "neutral":
            raise ValueError("Healthy cases require neutral assignments throughout")
    harness_assessment.validate_cohort(cases)
    return scopes


def schedule(plan):
    """Match within case and seed. Rotate first arm to distribute order effects."""
    names = list(plan["arms"])
    jobs = []
    for i, case in enumerate(plan["cases"]):
        for j, seed in enumerate(plan["seeds"]):
            offset = (i + j) % len(names)
            for name in names[offset:] + names[:offset]:
                jobs.append({"case": case["id"], "seed": seed, "arm": name})
    return jobs


def resolve(plan):
    keys = {"version", "assignment", "cases", "arms", "seeds", "max_turns", "wall_seconds"}
    if (
        not isinstance(plan, dict)
        or not keys <= plan.keys() <= keys | {"rebuild_after_test", "prefix"}
        or type(plan["version"]) is not int
        or plan["version"] != 1
        or plan["assignment"] not in ("guided", "neutral")
        or type(plan.get("rebuild_after_test", False)) is not bool
    ):
        raise ValueError("Expected a version 1 frozen harness plan")
    seeds, turns, seconds = plan["seeds"], plan["max_turns"], plan["wall_seconds"]
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds)
        or len(set(seeds)) != len(seeds)
        or type(seconds) is not int
        or not 0 < seconds < 2**32
        or turns is not None
        and (type(turns) is not int or not 0 < turns < 2**32)
    ):
        raise ValueError("Expected distinct sampling seeds and positive integer budgets")
    base = gen.read(CONFIG)
    configs = _arms(plan, base)
    scopes = _cases(plan)
    if turns is None and set(scopes.values()) != {"public"}:
        raise ValueError("Time-only harness runs require public development cases")
    expected = base["models"]["qwen"]
    validate_sampling(expected["sampling"])
    gen.verify_model(MODEL, expected)
    digest = gen.sha(MODEL / "quiblet-manifest.json")
    tools = {fingerprint(team_tools(config=c)) for c in configs.values()}
    if len(tools) != 1:
        raise ValueError("A frozen harness comparison cannot change tools")
    return {
        "plan": plan,
        "model": str(MODEL),
        "model_sha256": digest,
        "sources": _sources(),
        "configs": configs,
        "tools_sha256": tools.pop(),
        "scopes": scopes,
        "schedule": schedule(plan),
    }
