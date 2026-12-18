"""Validate the entire local study before the first rollout or hosted request."""

import math
from pathlib import Path
import re

from .. import investigator as gen
from ..team_investigator import validate_config
from .cases import validate_plan
from . import teacher_api, validate_sampling
from .teacher import make_teacher


DEFAULTS = {"rank": 8, "seed": 1, "sft_lr": 0.0001, "rl_lr": 0.00001, "clip": 1.,
            "kl": .001, "scale": 1024., "chunk": 8, "epochs": 1}
MIN_INFORMATIVE_CASES = 2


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


def _validate_jobs(study, cases, *, resume=False):
    known = {"base": "base"}
    parents = {}
    names = {"base"}
    registered = {(e["id"], e["split"]) for e in cases["cases"]}
    used = set()
    prefixes = set()
    frozen = {}
    for job in _nonempty(study["jobs"]):
        name, kind = job["id"], job["kind"]
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,95}", name) or name.casefold() in names:
            raise ValueError("Job IDs must be unique simple names")
        names.add(name.casefold())
        policy = job.get("policy", "base")
        if known.get(policy) not in ("base", "sft", "rloo"):
            raise ValueError("Expected a previously produced policy")
        common = ("id", "kind")
        if kind in ("teach", "prefix", "evaluate", "controls"):
            required = {"teach": ["teacher"], "prefix": ["turns", "seed"],
                        "evaluate": ["policies", "seed"], "controls": []}[kind]
            optional = {"teach": ["prefix"], "prefix": ["policy"], "evaluate": ["baseline"], "controls": []}[kind]
            _keys(job, [*common, "case", *required], optional)
            split = "development" if kind in ("evaluate", "controls") else "train"
            if (job["case"], split) not in registered:
                raise ValueError(f"Case not registered for {split}")
            if kind == "teach" and job["teacher"].get("provider") == "openai":
                teacher_api.validate(job["teacher"], skip_expiry=resume)
            elif kind == "teach":
                make_teacher(job["teacher"], Path("unused"))
            if kind == "evaluate":
                refs = _nonempty(job["policies"])
                if (len(set(refs)) != len(refs) or "base" not in refs or
                        any(known.get(ref) not in ("base", "sft", "rloo", "refit") for ref in refs)):
                    raise ValueError("Development evaluations require distinct policy names and base")
                start = job["case"], job["seed"]
                if "baseline" in job:
                    if (len(refs) == 1 or not isinstance(job["baseline"], str)
                            or frozen.get(job["baseline"]) != start):
                        raise ValueError("Reuse requires an earlier base-only evaluation on the same case and seed")
                elif refs == ["base"]:
                    frozen[name] = start
            if "seed" in job:
                _integer(job["seed"], False)
            if kind == "prefix":
                _integer(job["turns"])
                if job["turns"] >= study["max_turns"]:
                    raise ValueError("Leave at least one continuation turn")
                key = (policy, job["case"], job["seed"], job["turns"])
                if key in prefixes:
                    raise ValueError("Duplicate prefix. Reuse its job ID for additional continuations")
                prefixes.add(key)
        elif kind == "sft":
            _keys(job, [*common, "examples"], ["policy"])
            if known[policy] == "rloo" or any(known.get(a) != "teach" for a in _nonempty(job["examples"])):
                raise ValueError("SFT requires teacher attempts and a base or supervised parent")
        elif kind == "refit":
            _keys(job, [*common, "policy", "source"])
            if known.get(job["source"]) != "rloo" or parents[job["source"]] != policy:
                raise ValueError("Refit requires the same parent and draws as an earlier RLOO job")
        elif kind == "rloo":
            _keys(job, [*common, "pairs", "policy"], ["min_informative_cases"])
            if known[policy] not in ("sft", "rloo"):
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
        else:
            raise ValueError(f"Unknown kind {kind}")
        for item in (job["pairs"] if kind == "rloo" else [job]):
            if "prefix" in item and (known.get(item["prefix"]) != "prefix" or
                    next(v["case"] for v in study["jobs"] if v["id"] == item["prefix"]) != item["case"]):
                raise ValueError("Prefix must belong to this training case")
        known[name] = kind
        parents[name] = policy


def resolve(path, *, resume=False):
    path = Path(path).resolve()
    study = gen.read(path)
    _keys(study, ("version", "model", "config", "cases", "wall_seconds", "max_turns", "jobs"),
          ("settings", "read_page_characters"))
    if type(study["version"]) is not int or study["version"] != 1:
        raise ValueError("Expected study version 1")
    for field in ("wall_seconds", "max_turns"):
        _integer(study[field])
    settings = {**DEFAULTS, **study.get("settings", {})}
    _keys(settings, DEFAULTS)
    for name in ("rank", "seed", "chunk", "epochs"):
        _integer(settings[name], name != "seed")
    for name in ("sft_lr", "rl_lr", "clip", "scale", "kl"):
        v = settings[name]
        if type(v) not in (int, float) or not math.isfinite(v) or v < 0 or (not v and name != "kl"):
            raise ValueError(f"Invalid {name}")
    directory = (path.parent / study["model"]).resolve()
    cases = validate_plan(gen.read(path.parent / study["cases"]))
    config = gen.read(path.parent / study["config"])
    if "read_page_characters" in study:
        config["read_page_characters"] = study["read_page_characters"]
    config.update(learning_offline=True, repair_assignment=True, learning_max_turns=study["max_turns"])
    config["supervision"]["wall_seconds"] = study["wall_seconds"]
    config["supervision"]["rationale"] = "One matched study budget per independent investigation including setup."
    validate_config(config)
    _integer(config["overnight"]["evaluation_wall_seconds"])
    if config.get("study_kind") or not config.get("device_context_tokens"):
        raise ValueError("Expected the device-bounded repair configuration")
    model = config["models"]["qwen"]
    validate_sampling(model["sampling"])
    args = gen.read(directory / "config.json")["text_config"]
    if (model.get("presence_penalty") or model.get("loader") != "bonsai_text"
            or model["sampling"]["top_k"] >= args["vocab_size"]
            or settings["rank"] > min(args["hidden_size"], args["intermediate_size"])
            or config["device_context_tokens"] > args["max_position_embeddings"]):
        raise ValueError("Model, adapter or sampler outside the supported training path")
    _integer(config["prefill_step_size"])
    if 1 not in config["seeds"] or config["enable_thinking"] is not True:
        raise ValueError("Expected native thinking and episode identity 1")
    _validate_jobs(study, cases, resume=resume)
    return {**study, "settings": settings, "model": str(directory), "config": config, "cases": cases}
