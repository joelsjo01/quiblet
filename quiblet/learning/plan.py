"""Validate the entire local study before the first rollout or hosted request."""

import re
from pathlib import Path

from .. import investigator as gen
from ..team_investigator import validate_config
from ..workspace_tools import team_tools
from . import teacher_api, validate_sampling
from .cases import validate_plan
from .teacher import make_teacher

DEFAULTS = {
    "rank": 8,
    "seed": 1,
    "sft_lr": 0.0001,
    "rl_lr": 0.00001,
    "clip": 1.0,
    "kl": 0.001,
    "scale": 1024.0,
    "chunk": 8,
    "epochs": 1,
}
MIN_INFORMATIVE_CASES = 2

# Required and optional fields in addition to the job ID and kind.
_JOB_FIELDS = {
    "teach": ({"case", "teacher"}, {"prefix"}),
    "prefix": ({"case", "turns", "seed"}, {"policy"}),
    "evaluate": ({"case", "policies", "seed"}, {"baseline"}),
    "controls": ({"case"}, set()),
    "sft": ({"examples"}, {"policy"}),
    "refit": ({"policy", "source"}, set()),
    "rloo": ({"pairs", "policy"}, {"min_informative_cases"}),
}


def _integer(value, positive=True):
    if type(value) is not int or not int(positive) <= value < 2**32:
        raise ValueError(f"Expected a bounded integer, got {value!r}")


def _keys(row, required, optional=()):
    if not isinstance(row, dict) or not set(required) <= row.keys() <= set(required) | set(optional):
        raise ValueError(f"Expected {required} and optional {optional}")


def _nonempty(items):
    if not isinstance(items, list) or not items:
        raise ValueError("Expected a nonempty list")
    return items


def _settings(overrides):
    _keys(overrides, (), DEFAULTS)
    settings = {**DEFAULTS, **overrides}
    for name in ("rank", "seed", "chunk", "epochs"):
        _integer(settings[name], name != "seed")
    # The worker applies coefficients in float32. Finite Python floats can
    # silently become zero or infinity after a long, expensive rollout.
    for name in ("sft_lr", "rl_lr", "clip", "scale", "kl"):
        value = settings[name]
        if type(value) not in (int, float) or not (
            (name == "kl" and value == 0) or 2**-126 <= value <= (2 - 2**-23) * 2**127
        ):
            raise ValueError(f"Invalid float32 setting {name}")
    return settings


def _validate_jobs(study, cases, *, resume=False, config=None):
    tools = team_tools(config=config) if config is not None else None
    prior = {"base": {"kind": "base"}}
    names = {"base"}
    registered = {(e["id"], e["split"]) for e in cases["cases"]}
    used = set()
    prefixes = set()

    def kind_of(name):
        return prior[name]["kind"] if isinstance(name, str) and name in prior else None

    for job in _nonempty(study["jobs"]):
        if (
            not isinstance(job, dict)
            or not isinstance(job.get("kind"), str)
            or job["kind"] not in _JOB_FIELDS
        ):
            raise ValueError("Unknown job kind")
        kind = job["kind"]
        required, optional = _JOB_FIELDS[kind]
        _keys(job, {"id", "kind", *required}, optional)
        name = job["id"]
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,95}", name)
            or name.casefold() in names
        ):
            raise ValueError("Job IDs must be unique simple names")
        names.add(name.casefold())
        policy = job.get("policy", "base")
        if kind_of(policy) not in ("base", "sft", "rloo"):
            raise ValueError("Expected a previously produced policy")
        if "seed" in job:
            _integer(job["seed"], False)
        if "case" in job:
            split = "development" if kind in ("evaluate", "controls") else "train"
            if (job["case"], split) not in registered:
                raise ValueError(f"Case not registered for {split}")

        if kind == "teach":
            teacher = job["teacher"]
            if not isinstance(teacher, dict):
                raise ValueError("Expected a teacher configuration")
            if teacher.get("provider") == "openai":
                if config and config.get("edit_study"):
                    # The hosted public-data filter accepts the standard task format only.
                    raise ValueError("The edit workspace supports scripted teaching only")
                teacher_api.validate(teacher, skip_expiry=resume)
            else:
                make_teacher(teacher, Path("unused"), tools=tools)
        elif kind == "evaluate":
            refs = _nonempty(job["policies"])
            if (
                len(set(refs)) != len(refs)
                or "base" not in refs
                or any(kind_of(ref) not in ("base", "sft", "rloo", "refit") for ref in refs)
            ):
                raise ValueError("Development evaluations require distinct policy names and base")
            if "baseline" in job:
                baseline = prior[job["baseline"]] if kind_of(job["baseline"]) == "evaluate" else {}
                if (
                    len(refs) == 1
                    or baseline.get("policies") != ["base"]
                    or baseline["case"] != job["case"]
                    or baseline["seed"] != job["seed"]
                ):
                    raise ValueError(
                        "Reuse requires an earlier base-only evaluation on the same case and seed"
                    )
        elif kind == "prefix":
            _integer(job["turns"])
            if job["turns"] >= study["max_turns"]:
                raise ValueError("Leave at least one continuation turn")
            key = (policy, job["case"], job["seed"], job["turns"])
            if key in prefixes:
                raise ValueError("Duplicate prefix. Reuse its job ID for additional continuations")
            prefixes.add(key)
        elif kind == "sft":
            if kind_of(policy) == "rloo" or any(kind_of(a) != "teach" for a in _nonempty(job["examples"])):
                raise ValueError("SFT requires teacher attempts and a base or supervised parent")
        elif kind == "refit":
            if kind_of(job["source"]) != "rloo" or prior[job["source"]]["policy"] != policy:
                raise ValueError("Refit requires the same parent and draws as an earlier RLOO job")
        elif kind == "rloo":
            if kind_of(policy) not in ("sft", "rloo"):
                raise ValueError("Start RLOO from supervised Bonsai")
            minimum = job.get("min_informative_cases", MIN_INFORMATIVE_CASES)
            _integer(minimum)
            for pair in _nonempty(job["pairs"]):
                _keys(pair, ("case", "seeds"), ("prefix",))
                if (pair["case"], "train") not in registered:
                    raise ValueError("RLOO requires a registered training case")
                if len(_nonempty(pair["seeds"])) != 2:
                    raise ValueError("RLOO requires paired seeds")
                for seed in pair["seeds"]:
                    _integer(seed, False)
                    key = (policy, pair["case"], pair.get("prefix"), seed)
                    if key in used:
                        raise ValueError("Duplicate on-policy rollout")
                    used.add(key)
            if len({pair["case"] for pair in job["pairs"]}) < minimum:
                raise ValueError(f"RLOO requires pairs on at least {minimum} distinct training cases")
        for item in job.get("pairs", (job,)):
            if "prefix" in item and (
                kind_of(item["prefix"]) != "prefix" or prior[item["prefix"]]["case"] != item["case"]
            ):
                raise ValueError("Prefix must belong to this training case")
        prior[name] = job


def resolve(path, *, resume=False):
    path = Path(path).resolve()
    study = gen.read(path)
    _keys(
        study,
        ("version", "model", "config", "cases", "wall_seconds", "max_turns", "jobs"),
        ("settings", "read_page_characters"),
    )
    if type(study["version"]) is not int or study["version"] != 1:
        raise ValueError("Expected study version 1")
    for field in ("wall_seconds", "max_turns"):
        _integer(study[field])
    settings = _settings(study.get("settings", {}))
    directory = (path.parent / study["model"]).resolve()
    cases = validate_plan(gen.read(path.parent / study["cases"]))
    config = gen.read(path.parent / study["config"])
    if "read_page_characters" in study:
        config["read_page_characters"] = study["read_page_characters"]
    config.update(learning_offline=True, repair_assignment=True, learning_max_turns=study["max_turns"])
    config["supervision"]["wall_seconds"] = study["wall_seconds"]
    config["supervision"]["rationale"] = (
        "One matched study budget per independent investigation including setup."
    )
    validate_config(config)
    _integer(config["overnight"]["evaluation_wall_seconds"])
    if config.get("study_kind") or not config.get("device_context_tokens"):
        raise ValueError("Expected the device-bounded repair configuration")
    model = config["models"]["qwen"]
    validate_sampling(model["sampling"])
    args = gen.read(directory / "config.json")["text_config"]
    if (
        model.get("presence_penalty")
        or model.get("loader") != "bonsai_text"
        or model["sampling"]["top_k"] >= args["vocab_size"]
        or settings["rank"] > min(args["hidden_size"], args["intermediate_size"])
        or config["device_context_tokens"] > args["max_position_embeddings"]
    ):
        raise ValueError("Model, adapter or sampler outside the supported training path")
    _integer(config["prefill_step_size"])
    if 1 not in config["seeds"] or config["enable_thinking"] is not True:
        raise ValueError("Expected native thinking and episode identity 1")
    _validate_jobs(study, cases, resume=resume, config=config)
    return {**study, "settings": settings, "model": str(directory), "config": config, "cases": cases}
