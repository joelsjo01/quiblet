"""Sequential local queue. A committed result is reusable, an uncertain request is not."""

import json
import os
import time
from contextlib import contextmanager
from functools import partial
from pathlib import Path

from .. import investigator as gen, research_investigator as flow
from ..supervision import ExecutionControl, fingerprint
from ..team_audit import verify_session
from ..team_investigator import ROOT, _sources
from ..workspace_tools import team_tools
from . import batches, branches, teacher_api
from .assessment import assess_attempt
from .cases import load_panel
from .comparison import compare_controls
from .evaluation import compare_attempts
from .journal import (
    check_checkpoint,
    check_initial_output,
    completed,
    locked_output,
    prepare_local_retry,
    register,
)
from .plan import MIN_INFORMATIVE_CASES
from .rollout import Episode
from .teacher import make_teacher

MLX = ROOT / ".venv-mlx/bin/python"


@contextmanager
def isolated_teacher_key():
    """Keep the caller's authorization out of every subprocess environment."""
    key = os.environ.pop("OPENAI_API_KEY", None)
    try:
        yield key
    finally:
        if key is not None:
            os.environ["OPENAI_API_KEY"] = key


def run_worker(control, output, module, *args):
    """The caller verifies the artifact on both fresh execution and resume."""
    if not output.exists():
        command = [str(MLX), "-m", module, *map(str, args)]
        process = flow.controlled_process(command, output, control=control)
        if process["status"] != "ok":
            raise RuntimeError(f"{module} failed. See {process['log']}")


class Broker:
    """Expose the key only during the synchronous hosted request, between workers."""

    def __init__(self, teacher, key):
        self.teacher, self.key = teacher, key

    def authorize_training_case(self, bundle, config):
        self.teacher.authorize_training_case(bundle, config)

    def resume(self, completed):
        self.teacher.resume(completed)

    def respond(self, protocol, *, turn):
        self.teacher.before_dispatch = self.before_dispatch
        answer = self.teacher.respond(protocol, turn=turn, api_key=self.key)
        self.last_receipt = self.teacher.last_receipt
        return answer


def _hosted_terms(teacher, renewal):
    """Renew billing approval separately from the immutable policy and prompt."""
    if renewal is not None and (not isinstance(renewal, dict) or set(renewal) != teacher_api.BILLING_FIELDS):
        raise ValueError("Renewal requires only the five billing fields")
    terms = {**teacher, **(renewal or {})}
    teacher_api.validate(terms)
    if any(terms[k] > teacher[k] for k in ("budget_eur", "budget_usd")):
        raise ValueError("Renewal cannot raise a registered budget")
    return terms


def update_job(plan, mode, parent, items, divisor=1):
    """Serialize an optimizer job identically for preflight and execution."""
    cfg = plan["settings"]
    policy = parent["policy"]
    return {
        "mode": mode,
        "model": plan["model"],
        "policy": policy,
        "reference": parent.get("reference", policy) if mode == "rloo" else None,
        "config": plan["config"],
        "optimizer": parent.get("optimizer") if parent.get("mode") == mode else None,
        "divisor": divisor,
        "items": items,
        "settings": {**cfg, "lr": cfg["rl_lr" if mode == "rloo" else "sft_lr"]},
    }


class Study:
    def __init__(self, plan, root, key, renewal=None):
        self.plan, self.root, self.key = plan, root, key
        self.renewal = renewal
        self.model = Path(plan["model"])
        self.settings = plan["settings"]
        self.config = root / "config.json"
        self.control = ExecutionControl(stop_path=root / "STOP")
        manifest = gen.sha(self.model / "quiblet-manifest.json")
        self.base = {"rank": self.settings["rank"], "sha256": manifest, "base": manifest, "adapter": None}
        self.results = {"base": {"policy": self.base}}
        self.used = set()
        self.prefixes = set()
        self.cases = {(c["id"], c["split"]): c for c in plan["cases"]["cases"] if c["split"] != "final"}

    def case(self, name, split):
        # Cross-split checks run once at plan admission. Revalidate the actual
        # immutable inputs every time a case is issued.
        entry = self.cases[name, split]
        load_panel(entry)
        return entry

    def guard(self):
        if self.control.poll():
            raise InterruptedError("Study stopped")
        if (self.root / "PAUSE").exists():
            raise InterruptedError("Study paused. Remove PAUSE and rerun the same command")
        if (
            _sources() != self.registration["sources"]
            or fingerprint(gen.read(self.config)) != fingerprint(self.plan["config"])
            or self.base["base"] != gen.sha(self.model / "quiblet-manifest.json")
        ):
            raise ValueError("Study inputs changed")

    def attempt(
        self,
        folder,
        case_id,
        seed,
        *,
        policy,
        prefix=None,
        teacher=None,
        capture=False,
        split="train",
        turns=None,
        collect=False,
        workspace_config=None,
    ):
        self.guard()
        if workspace_config is not None and (teacher or prefix or capture or collect):
            raise ValueError("A workspace comparison requires fresh unaided evaluations")
        config = self.config if workspace_config is None else workspace_config
        case = self.case(case_id, split)
        state = self.results[prefix]["snapshot"] if prefix else {}
        origin = fingerprint(state or {"case": fingerprint(case), "study": self.identity, "start": 0})
        start = state.get("turns", 0)
        meta = {
            "state": origin,
            "case_sha256": fingerprint(case),
            "split": split,
            "actor": "teacher" if teacher else "student",
            "policy": policy,
            "capture": capture,
            "start_turn": start,
            "prefix_seed": state.get("prefix_seed"),
            "assisted": bool(teacher),
            "arm_seed": seed,
            "deadline": state.get("deadline", self.registration["epoch"] + self.plan["wall_seconds"]),
            "max_turns": turns or self.plan["max_turns"] - start,
            "wall_seconds": state.get("remaining", self.plan["wall_seconds"]),
        }
        path = folder / "session"

        def run():
            record = None
            if path.exists():
                record = verify_session(path)
                if record["phase"] == "paused":
                    branches.verify_pause(path)
                if (
                    record.get("learning") != meta
                    or record["config_sha256"] != gen.sha(config)
                    or record["phase"] not in ("paused", "stopped", "finished")
                    or record["pending"]
                    or any(e["reason"] != "session_deadline" for e in record["interruptions"])
                ):
                    raise RuntimeError(f"Uncommitted investigation at {path}. Inspect before retrying")
            active = record is None or record["phase"] == "paused"
            actor = None
            if teacher and active:
                hosted = teacher["provider"] == "openai"
                terms = _hosted_terms(teacher, self.renewal) if hosted else teacher
                actor = make_teacher(
                    terms,
                    ROOT / "artifacts/teacher-ledger.jsonl",
                    tools=team_tools(config=self.plan["config"]),
                )
                if hosted:
                    if not self.key:
                        raise ValueError("Hosted teaching requires paid authorization and an API key")
                    actor = Broker(actor, self.key)
            if state and record is None:
                branches.restore(state, path, case, self.config)
            if active:
                episode = Episode(
                    config,
                    self.model,
                    case["directory"],
                    path,
                    registered_case=case,
                    resume=bool(state or record),
                )
                record = episode.start(meta, actor, parent=self.control, pause=self.root / "PAUSE")
                if record["phase"] == "paused":
                    gen.write(folder / "pause.json", branches.mutable_state(path))
                    raise InterruptedError("Remove PAUSE and rerun the study to resume this investigation")
            if collect and record["termination"] == "turn_limit":
                if branches.branchable(record):
                    return {"snapshot": branches.seal(path), "investigation_seconds": record["wall_seconds"]}
                return {
                    "skipped": "Prefix did not end at a usable tool boundary",
                    "investigation_seconds": record["wall_seconds"],
                }
            self.guard()
            budget = self.plan["config"]["overnight"]["evaluation_wall_seconds"]
            control = ExecutionControl(
                stop_path=self.root / "STOP", deadline_unix_seconds=time.time() + budget
            )
            prepare_local_retry(folder / "grade")
            grade = assess_attempt(path, case, folder / "grade", control=control, assisted=bool(teacher))
            if grade["status"] == "infra_error":
                raise RuntimeError(f"Invalid investigation at {path}: {grade['reason']}")
            return {
                "directory": str(path),
                "grade": grade,
                "grade_sha256": gen.sha(folder / "grade/assessment.json"),
            }

        return completed(folder, fingerprint([meta, teacher, collect]), run)

    def update(self, directory, mode, parent, items, divisor=1, **report):
        self.guard()
        if not items:
            raise ValueError("No verified teacher decisions. Inspect failed attempts before training")
        job = update_job(self.plan, mode, parent, items, divisor)
        policy, reference = job["policy"], job["reference"]
        path = directory / "update"
        spec = path / "job.json"
        if path.is_symlink() or spec.is_symlink():
            raise ValueError("Unexpected linked update job")
        path.mkdir(exist_ok=True)
        if spec.exists():
            if fingerprint(gen.read(spec)) != fingerprint(job):
                raise ValueError("In-flight optimizer job changed")
        else:
            gen.write(spec, job)
        checksum = gen.sha(spec)
        checkpoint = path / "checkpoint.json"
        run_worker(self.control, checkpoint, "quiblet.learning.update", spec, checksum)
        result = gen.read(checkpoint)
        check_checkpoint(result)
        if (
            result["job_sha256"] != checksum
            or result["parent"] != policy["sha256"]
            or result["mode"] != mode
            or result["policy"]["adapter"] != str(path / "adapter.safetensors")
            or result["optimizer"]["file"] != str(path / "optimizer.safetensors")
        ):
            raise ValueError("Incomplete checkpoint commit")
        self.guard()
        if reference:
            result["reference"] = reference
        return {**result, **report}

    def evaluate(self, job, directory):
        names, aliases = {}, {}
        for name in sorted(job["policies"], key=lambda n: (n != "base", "alias" in self.results[n])):
            digest = self.results[name]["policy"]["sha256"]
            if digest in names:
                aliases[name] = names[digest]
            else:
                names[digest] = name
        if len(names) == 1 and aliases:
            return {"skipped": "All policies identical", "aliases": aliases}
        grades = {}
        if "baseline" in job:
            # Registration fixes the clock, inputs and budgets across appended
            # jobs. Keep the original cost and verify its evidence before new work.
            origin = job["baseline"]
            frozen = self.results[origin]["grades"]["base"]
            folder = self.root / "jobs" / origin / "base"
            if (
                frozen["case_id"] != job["case"]
                or frozen["arm_seed"] != job["seed"]
                or frozen["policy_sha256"] != self.base["sha256"]
                or gen.read(folder / "grade/assessment.json") != frozen
                or gen.sha(folder / "session/session.json") != frozen["session_sha256"]
            ):
                raise ValueError("Frozen baseline differs from its original evaluation")
            grades["base"] = frozen
        for name in names.values():
            if name in grades:
                continue
            attempt = self.attempt(
                directory / name,
                job["case"],
                job["seed"],
                policy=self.results[name]["policy"],
                split="development",
            )
            grades[name] = attempt["grade"]
        report = {"grades": grades, "aliases": aliases, "comparison": None}
        if "baseline" in job:
            report["baseline"] = job["baseline"]
        if len(grades) > 1:
            report["comparison"] = compare_attempts(
                {name: [grade] for name, grade in grades.items()}, baseline="base"
            )
        return report

    def dispatch(self, job, directory):
        kind = job["kind"]
        parent_id = job.get("policy", "base")
        parent_id = self.results[parent_id].get("alias", parent_id)
        parent = self.results[parent_id]
        if kind in ("prefix", "teach"):
            prefix = job.get("prefix")
            if prefix and "snapshot" not in self.results[prefix]:
                return {"skipped": "Student already terminated before requested correction"}
            return self.attempt(
                directory / "attempt",
                job["case"],
                job.get("seed", 1),
                policy=parent["policy"],
                prefix=prefix,
                teacher=job.get("teacher"),
                turns=job.get("turns"),
                collect=kind == "prefix",
            )
        if kind == "controls":
            entry = self.case(job["case"], "development")
            prepare_local_retry(directory / "controls")
            return compare_controls(entry, directory / "controls", control=self.control)
        if kind == "evaluate":
            return self.evaluate(job, directory)
        if kind == "sft":
            examples = [self.results[k] for k in job["examples"] if "grade" in self.results[k]]
            items, rejected = batches.supervised(examples, self.model)
            return self.update(directory, kind, parent, items, rejected=rejected)
        if kind == "refit":
            source = self.results[job["source"]]
            items = batches.refit(source["pairs"], parent["policy"], self.plan["config"], self.model)
            if not items:
                return {
                    "alias": parent_id,
                    "policy": parent["policy"],
                    "skipped": "No verified student actions",
                }
            return self.update(directory, kind, parent, items, source=job["source"])
        if kind != "rloo":
            raise ValueError(f"Unknown job kind {kind}")
        return self.rloo(job, directory, parent_id, parent)

    def rloo(self, job, directory, parent_id, parent):
        pairs, excluded, draws = [], [], []
        for i, pair in enumerate(job["pairs"]):
            prefix = pair.get("prefix")
            if prefix and "snapshot" not in self.results[prefix]:
                excluded.append({"pair": i, "reason": "prefix terminated"})
                continue
            for seed in pair["seeds"]:
                key = [parent["policy"]["sha256"], pair["case"], prefix, seed]
                if tuple(key) in self.used or key in draws:
                    raise ValueError("Policy, case, starting state and seed already sampled")
                draws.append(key)
            arms = [
                self.attempt(
                    directory / f"pair-{i:03d}-{j}",
                    pair["case"],
                    seed,
                    policy=parent["policy"],
                    capture=True,
                    prefix=prefix,
                )
                for j, seed in enumerate(pair["seeds"])
            ]
            if any(not a["grade"]["eligible_for_rl"] for a in arms):
                excluded.append({"pair": i, "reason": "inconclusive or interrupted"})
                continue
            pairs.append(arms)
        items, stats, divisor = [], [], None
        if pairs:
            items, stats, divisor = batches.on_policy(
                pairs, parent["policy"], self.plan["config"], self.settings["scale"]
            )
        # Multiple seeds or forks of one case do not establish signal across
        # updates. Count the audited pair identities after exclusions and ties.
        minimum = job.get("min_informative_cases", MIN_INFORMATIVE_CASES)
        informative = [p for p in stats if p["advantage"]]
        cases = len({p["case_sha256"] for p in informative})
        states = len({p["state"] for p in informative})
        report = {
            "pairs": stats,
            "excluded": excluded,
            "draws": draws,
            "min_informative_cases": minimum,
            "informative_cases": cases,
            "informative_states": states,
        }
        if not items or min(cases, states) < minimum:
            reason = "Too few informative cases or states"
            if not items:
                reason = "All usable pairs tied" if pairs else "No eligible pairs"
            return {"alias": parent_id, "policy": parent["policy"], **report, "skipped": reason}
        return self.update(directory, "rloo", parent, items, divisor, **report)

    def run(self, *, extend=False):
        pinned = {"plan": self.plan, "sources": _sources(), "base": self.base}
        self.registration = register(self.root, pinned, extend=extend)
        (self.root / "jobs").mkdir(exist_ok=True)
        self.identity = fingerprint(self.registration)
        run = {"identity": self.identity, "plan_sha256": fingerprint(self.plan)}
        chain = self.identity
        progress = self.root / "progress.json"
        for job in self.plan["jobs"]:
            self.guard()
            name = job["id"]
            folder = self.root / "jobs" / name
            identity = fingerprint([chain, job])
            if job["kind"] == "prefix":
                # Ties and empty refits can expose one policy under several IDs.
                digest = self.results[job.get("policy", "base")]["policy"]["sha256"]
                key = (digest, job["case"], job["seed"], job["turns"])
                if key in self.prefixes:
                    raise ValueError("Duplicate prefix after resolving policy aliases")
                self.prefixes.add(key)
            if not (folder / "result.json").exists():
                gen.write(progress, {**run, "completed": list(self.results)[1:], "current": name})
            print(f"{job['kind']} {name}", flush=True)
            result = completed(folder, identity, partial(self.dispatch, job, folder))
            check_checkpoint(result)
            chain = fingerprint([identity, result])
            self.used.update(tuple(key) for key in result.get("draws", []))
            self.results[name] = result
            print(
                json.dumps(
                    {
                        key: result[key]
                        for key in ("history", "skipped", "pairs", "elapsed_seconds")
                        if key in result
                    }
                ),
                flush=True,
            )
        self.guard()
        gen.write(self.root / "study.json", {**run, "chain": chain, "results": self.results})
        gen.write(progress, {**run, "completed": list(self.results)[1:], "current": None})
        return self.results


def run(plan, output, *, allow_hosted=False, extend=False, renewal=None):
    """Start or resume this exact study. A single foreground worker owns its output."""
    with isolated_teacher_key() as key:
        root = Path(output).resolve()
        existing = (root / "registration.json").exists()
        if extend and not existing:
            raise ValueError("An extension needs an existing completed study")
        if renewal is not None and not (existing and allow_hosted):
            raise ValueError("Renewal requires a registered study and --allow-paid-teacher")
        for job in plan["jobs"]:
            if job.get("teacher", {}).get("provider") != "openai":
                continue
            if existing and (root / "jobs" / job["id"] / "result.json").exists():
                continue
            if not (key and allow_hosted):
                raise ValueError("Hosted jobs need explicit --allow-paid-teacher approval and OPENAI_API_KEY")
            _hosted_terms(job["teacher"], renewal)
        inputs = [
            plan["model"],
            *(entry["directory"] for entry in plan["cases"]["cases"] if "directory" in entry),
        ]
        if any(root.is_relative_to(Path(p).resolve()) for p in inputs):
            raise ValueError("Study output must be outside all model and case inputs")
        gen.verify_model(plan["model"], plan["config"]["models"]["qwen"])
        root.mkdir(parents=True, exist_ok=True)
        if not (root / "registration.json").exists():
            # Avoid leaving a lock in an unrelated directory. Recheck under the lock at registration.
            check_initial_output(root, plan["config"])
        with locked_output(root):
            return Study(plan, root, key if allow_hosted else None, renewal).run(extend=extend)
