"""Fresh demonstrations, a shared frozen pass and matched unaided repair attempts."""

import json
import shutil
from collections import defaultdict
from pathlib import Path

from quiblet import investigator as gen, research_investigator as flow
from quiblet.cases import verified_bytes
from quiblet.learning import assessment, journal, study
from quiblet.learning.evaluation import compare_attempts
from quiblet.supervision import fingerprint
from quiblet.team_audit import verify_session
from tools.edit_study import data, design, optimizer, workspace_results
from tools.edit_study.inputs import verify_submission


def _bind(path, value):
    if not path.exists():
        gen.write(path, value, replace=False)
    if path.is_symlink() or fingerprint(gen.read(path)) != fingerprint(value):
        raise ValueError(f"Changed registered artifact at {path}")


def _trials(plan):
    return [j for j in plan["jobs"] if j["kind"] == "evaluate"]


def _summary(jobs, results, controls):
    grades = {arm: [] for arm in design.ARMS}
    wins = defaultdict(list)
    starts = defaultdict(dict)
    for j in jobs:
        g = results[j["id"]]["grade"]
        grades[j["arm"]].append(g)
        starts[j["case"], j["seed"]][j["arm"]] = g["success"]
        if g["success"]:
            wins[j["arm"], j["case"]].append(j["seed"])
    comparison = compare_attempts(grades, baseline="base")
    cases = sorted({j["case"] for j in jobs})
    replicated = {arm: [c for c in cases if len(wins[arm, c]) == 2] for arm in grades}
    unsolved = [c for c in cases if not any(r["success"] for r in controls[c]["public_candidates"][2:])]
    # Compare against the independently graded public-selected blend as well.
    blend_failed = [c for c in cases if not controls[c]["arms"]["blend"]["success"]]
    return dict(
        comparison=comparison,
        successes={arm: sum(g["success"] for g in rows) for arm, rows in grades.items()},
        against_frozen={
            arm: dict(
                wins=sum(s[arm] and not s["base"] for s in starts.values()),
                losses=sum(s["base"] and not s[arm] for s in starts.values()),
            )
            for arm in optimizer.ARMS
        },
        public_blends_failed=unsolved,
        independent_blend_failed=blend_failed,
        successes_where_selected_blend_failed={
            arm: {c: wins[arm, c] for c in blend_failed} for arm in grades
        },
        replicated_cases=replicated,
        candidates_for_development=[a for a in grades if len(replicated[a]) >= 2],
    )


def _trace(record):
    tests = record["tests"]
    turns = record["turns"]
    return dict(
        completed=sum(g.get("finish_reason") == "stop" for g in record["generations"]),
        malformed=sum(
            not t["actions"] and any(o.get("type") == "action_error" for o in t["observations"])
            for t in turns
        ),
        tests=len(tests),
        valid=sum(t["valid"] for t in tests),
        nonempty=sum(t["valid"] and not t["validation"]["empty"] for t in tests),
        first_valid_turn=next(
            (
                t["turn"] + 1
                for t in turns
                if t["actions"] and t["actions"][0]["action"] == "test" and t["observations"][0].get("valid")
            ),
            None,
        ),
        submitted=record["selection"] is not None,
        termination=record["termination"],
    )


class EditStudy(study.Study):
    def __init__(self, plan, root):
        super().__init__(plan, root, None)
        self.workspaces = plan.get("workspaces")
        if self.base != plan["base"]:
            raise ValueError("Unexpected frozen investigator")
        if self.workspaces is not None:
            if (
                self.workspaces != design.workspaces(plan["config"])
                or self.workspaces["current"] != plan["config"]
                or plan["jobs"] != design.workspace_jobs()
                or plan["policy"]["base"] != self.base["base"]
                or not plan["policy"].get("query_rank")
            ):
                raise ValueError("Unexpected workspace comparison")
        elif plan["jobs"] != design.jobs() or plan["arms"] != optimizer.ARMS:
            raise ValueError("Unexpected base, jobs or adapter sizes")
        self.worker_versions = plan["provenance"]["worker_versions"]
        self._reset_checks()

    def _reset_checks(self):
        self.policies = {"base": self.base}
        if self.workspaces:
            self.policies.update(dict.fromkeys(self.workspaces, self.plan["policy"]))
        self.openings = {}
        self.traces = {}

    def _config_path(self, arm):
        if not self.workspaces or arm == "current":
            return self.config
        return self.root / f"config-{arm}.json"

    def _dataset(self):
        def lessons():
            for job in self.plan["jobs"]:
                if job["kind"] == "teach":
                    result = self.results[job["id"]]
                    yield job, result, self._verified_attempt(job, result)

        rows, manifest = data.assemble(lessons(), self.model)
        job = study.update_job(self.plan, "sft", self.results["base"], rows)
        optimizer.validate(job)
        return job, manifest

    def _fit(self, folder):
        folder.mkdir(exist_ok=True)
        if folder.resolve() != folder or any(
            p.is_symlink() or p.is_file() and p.stat().st_nlink != 1 for p in folder.iterdir()
        ):
            raise ValueError("Unsafe update location")
        job, manifest = self._dataset()
        path = folder / "job.json"
        if not path.exists() and any(folder.iterdir()):
            raise ValueError("Unregistered fit artifacts")
        _bind(path, job)
        _bind(self.root / "mixture.json", manifest)
        self.guard()
        output = folder / "fit.json"
        study.run_worker(self.control, output, "tools.edit_study.optimizer", path, gen.sha(path))
        result = gen.read(output)
        optimizer.verify(path, result, job)
        return dict(fit=result, fit_sha256=gen.sha(output), mixture=manifest)

    def guard(self):
        super().guard()
        if self.workspaces:
            for arm, cfg in self.workspaces.items():
                path = self._config_path(arm)
                if not path.exists() and any((self.root / "jobs").iterdir()):
                    raise ValueError("Missing registered workspace")
                _bind(path, cfg)
        if (
            design.sources() != self.plan["runner_sources"]
            or gen.read(self.root / "registration.json") != self.registration
            or any(p["adapter"] and gen.sha(p["adapter"]) != p["sha256"] for p in self.policies.values())
        ):
            raise ValueError("Changed study registration, sources or trained adapter")
        if "fit" in self.results and len(self.policies) == 1:
            # Also run on restart, when dispatch is skipped.
            folder = self.root / "jobs/fit/update"
            result = self.results["fit"]
            job, manifest = self._dataset()
            if (
                result["fit_sha256"] != gen.sha(folder / "fit.json")
                or result["fit"]["versions"] != self.worker_versions
                or result["mixture"] != manifest
                or manifest != gen.read(self.root / "mixture.json")
            ):
                raise ValueError("Paired update differs from lesson receipts")
            optimizer.verify(folder / "job.json", result["fit"], job)
            self.policies.update(result["fit"]["policies"])
            if len({p["sha256"] for p in self.policies.values()}) != len(design.ARMS):
                raise ValueError("Expected distinct comparison policies")
        for j in _trials(self.plan):
            if j["id"] in self.results and j["id"] not in self.traces:
                self.traces[j["id"]] = self._accept(j, self.results[j["id"]])

    def dispatch(self, job, directory):
        if shutil.disk_usage(self.root).free < 24 * 2**30:
            raise RuntimeError("Insufficient space for an episode, clean replay and reserve")
        if job["kind"] == "sft":
            return self._fit(directory / "update")
        teacher = job.get("teacher")
        return self.attempt(
            directory / "attempt",
            job["case"],
            job["seed"],
            policy=self.policies[job.get("arm", "base")],
            teacher=teacher,
            workspace_config=self._config_path(job["arm"]) if self.workspaces else None,
        )

    def _verified_attempt(self, job, result):
        """Bind lessons and trials to their own nested journal, start and independent replay."""
        case = self.cases[job["case"], "train"]
        folder = self.root / "jobs" / job["id"] / "attempt"
        g = result["grade"]
        session = json.loads(verified_bytes(folder / "session/session.json", g["session_sha256"]))
        teacher = job.get("teacher")
        policy = self.policies[job.get("arm", "base")]
        key = fingerprint(case)
        expected = dict(
            case_sha256=key,
            state=fingerprint(dict(case=key, study=self.identity, start=0)),
            actor="teacher" if teacher else "student",
            policy=policy,
            assisted=bool(teacher),
            capture=False,
            split="train",
            start_turn=0,
            prefix_seed=None,
            arm_seed=job["seed"],
            max_turns=self.plan["max_turns"],
            wall_seconds=self.plan["wall_seconds"],
            deadline=self.registration["epoch"] + self.plan["wall_seconds"],
        )
        attempt = journal._committed(folder, fingerprint([expected, teacher, False]))
        if (
            session["learning"] != expected
            or any(attempt[k] != result[k] for k in ("grade", "grade_sha256", "directory"))
            or result["directory"] != str(folder / "session")
            or json.loads(verified_bytes(folder / "grade/assessment.json", result["grade_sha256"])) != g
            or session["private_sha256"] != case["private_sha256"]
            or session["config_sha256"] != gen.sha(self._config_path(job.get("arm")))
            or session["model_manifest_sha256"] != self.base["base"]
            or session["sources"] != self.registration["sources"]
        ):
            raise ValueError("Mismatched study, policy or attempt receipt")

        # A journal entry seals the session index, not each file referenced by it.
        # Successful lessons get the same full audit when building the training batch.
        if (
            not (teacher and g["success"])
            and verify_session(folder / "session", control=self.control) != session
        ):
            raise ValueError("Investigation changed during audit")

        calls = session["generations"]
        if (
            not 0 < len(calls) <= expected["max_turns"]
            or len(calls) != len(session["turns"])
            or any(c["sampling_seed"] != flow.turn_sampling_seed(job["seed"], i) for i, c in enumerate(calls))
        ):
            raise ValueError("Unmatched turn budget or sampling seed")
        labels = ("kind", "lineage", "mechanism", "family", "split", "panel_sha256")
        attribution = dict(
            assessment._attribution(session),
            **{name: case[name] for name in labels},
            case_id=case["id"],
            case_sha256=key,
            config_sha256=session["config_sha256"],
            model_sha256=session["model_manifest_sha256"],
            sources_sha256=fingerprint(session["sources"]),
            first_prompt_sha256=session["turns"][0]["prompt_tokens_sha256"],
            seed=session["seed"],
            turns=len(calls),
            tests=len(session["tests"]),
            termination=session["termination"],
            investigation_seconds=session["wall_seconds"],
            output_tokens=sum(c.get("recorded_generation_tokens", 0) for c in calls),
            eligible_for_rl=False,
            paid_usd=0,
            paid_eur=0,
        )
        if g["status"] == "infra_error" or any(g[k] != v for k, v in attribution.items()):
            raise ValueError("Assessment disagrees with the registered case or recorded attempt")
        verify_submission(case, folder / "grade", session, g)
        return session

    def _accept(self, job, result):
        session = self._verified_attempt(job, result)
        g = result["grade"]
        opening = fingerprint(gen.read(Path(result["directory"]) / "turn-000/prompt-tokens.json"))
        policy = self.policies[job["arm"]]
        # A workspace changes the tool schema or budget in the prompt. Compare
        # openings across seeds within that workspace, not across different tools.
        pair = job["case"], job["arm"] if self.workspaces else job["seed"]
        if (
            g["qualification_sha256"] != self.plan["controls"][job["case"]]["qualification_sha256"]
            or g["assisted"]
            or opening != g["first_prompt_sha256"]
            or opening != self.openings.setdefault(pair, opening)
            or any(
                (call.get("supervision") or {}).get("reason") != "session_deadline"
                and (
                    call.get("learning") != dict(policy=policy, capture=False)
                    or any(call.get("environment", {}).get(k) != v for k, v in self.worker_versions.items())
                )
                for call in session["generations"]
            )
        ):
            raise ValueError("Different opening, policy, environment or assistance in matched trials")
        return dict(
            _trace(session),
            case=job["case"],
            arm=job["arm"],
            seed=job["seed"],
            success=g["success"],
            replayed=g["replayed"],
            objective=g.get("objective"),
        )

    def execute(self):
        self.run()
        journal.register(self.root, self.registration)
        # Reopen the underlying fit, lesson and trial evidence after the last
        # investigation. Journal receipts alone cover only the small records.
        self._reset_checks()
        self.guard()
        report = self._report()
        report.update(
            registration_sha256=gen.sha(self.root / "registration.json"),
            study_sha256=gen.sha(self.root / "study.json"),
        )
        _bind(self.root / "report.json", report)
        return report

    def _report(self):
        if self.workspaces:
            report = workspace_results.summarize(self.plan["jobs"], self.results, self.plan["controls"])
            return dict(report, policy=self.plan["policy"], fit_sha256=self.plan["provenance"]["fit_sha256"])
        fit = self.results["fit"]
        return dict(
            _summary(_trials(self.plan), self.results, self.plan["controls"]),
            trials=self.traces,
            controls=self.plan["controls"],
            mixture=fit["mixture"],
            training=fit["fit"]["runs"],
            fit_sha256=fit["fit_sha256"],
            elapsed_seconds={k: v["elapsed_seconds"] for k, v in self.results.items() if k != "base"},
        )


def run(name, *, workspace=False):
    with study.isolated_teacher_key():
        plan = design.workspace_plan() if workspace else design.preflight()
        root = design.output(name)
        root.mkdir(mode=0o700, exist_ok=True)
        if not (root / "registration.json").exists():
            journal.check_initial_output(root, plan["config"])
        with journal.locked_output(root):
            if (root / "extensions.json").exists():
                raise ValueError("The edit comparison has a fixed queue")
            return EditStudy(plan, root).execute()
