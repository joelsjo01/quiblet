"""Fresh demonstrations, a shared frozen pass and matched unaided repair attempts."""

import json
import shutil
from collections import defaultdict

from quiblet import investigator as gen, research_investigator as flow
from quiblet.cases import verified_bytes
from quiblet.learning import assessment, journal, study
from quiblet.learning.evaluation import compare_attempts
from quiblet.supervision import fingerprint
from tools.edit_study import data, design, optimizer
from tools.feedback_screen.runner import _check_submission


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
        if self.base != plan["base"] or plan["jobs"] != design.jobs() or plan["arms"] != optimizer.ARMS:
            raise ValueError("Unexpected base, jobs or adapter sizes")
        self.policies = {"base": self.base}
        self.openings = {}
        self.traces = {}

    def _dataset(self):
        teaching = [j for j in self.plan["jobs"] if j["kind"] == "teach"]
        rows, manifest = data.assemble(teaching, self.results, self.model)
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
        )

    def _accept(self, job, result):
        case = self.cases[job["case"], "train"]
        folder = self.root / "jobs" / job["id"] / "attempt"
        g = result["grade"]
        session = json.loads(verified_bytes(folder / "session/session.json", g["session_sha256"]))
        policy = self.policies[job["arm"]]
        meta = session["learning"]
        key = fingerprint(case)
        expected = dict(
            case_sha256=key,
            state=fingerprint(dict(case=key, study=self.identity, start=0)),
            actor="student",
            policy=policy,
            assisted=False,
            capture=False,
            split="train",
            start_turn=0,
            prefix_seed=None,
            arm_seed=job["seed"],
            max_turns=self.plan["max_turns"],
            wall_seconds=self.plan["wall_seconds"],
            deadline=self.registration["epoch"] + self.plan["wall_seconds"],
        )
        attempt = journal._committed(folder, fingerprint([expected, None, False]))
        opening = fingerprint(gen.read(folder / "session/turn-000/prompt-tokens.json"))
        if (
            meta != expected
            or attempt["grade"] != g
            or result["directory"] != str(folder / "session")
            or json.loads(verified_bytes(folder / "grade/assessment.json", result["grade_sha256"])) != g
            or g["case_id"] != case["id"]
            or g["case_sha256"] != key
            or g["panel_sha256"] != case["panel_sha256"]
            or g["qualification_sha256"] != self.plan["controls"][case["id"]]["qualification_sha256"]
            or g["config_sha256"] != gen.sha(self.config)
            or g["model_sha256"] != self.base["base"]
            or g["sources_sha256"] != fingerprint(self.registration["sources"])
            or g["split"] != "train"
            or g["status"] == "infra_error"
            or g["assisted"]
            or g["eligible_for_rl"]
            or g["paid_usd"]
            or g["paid_eur"]
            or any(g[k] != v for k, v in assessment._attribution(session).items())
            or opening != g["first_prompt_sha256"]
            or opening != self.openings.setdefault((job["case"], job["seed"]), opening)
            or any(
                call["sampling_seed"] != flow.turn_sampling_seed(job["seed"], i)
                or (call.get("supervision") or {}).get("reason") != "session_deadline"
                and call.get("learning") != dict(policy=policy, capture=False)
                for i, call in enumerate(session["generations"])
            )
        ):
            raise ValueError("Mismatched policy, start, grade or independent evidence")
        _check_submission(case, folder / "grade", session, g)
        return dict(
            _trace(session),
            case=case["id"],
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
        self.policies = {"base": self.base}
        self.openings.clear()
        self.traces.clear()
        self.guard()
        fit = self.results["fit"]
        report = dict(
            _summary(_trials(self.plan), self.results, self.plan["controls"]),
            trials=self.traces,
            controls=self.plan["controls"],
            mixture=fit["mixture"],
            training=fit["fit"]["runs"],
            fit_sha256=fit["fit_sha256"],
            registration_sha256=gen.sha(self.root / "registration.json"),
            study_sha256=gen.sha(self.root / "study.json"),
            elapsed_seconds={k: v["elapsed_seconds"] for k, v in self.results.items() if k != "base"},
        )
        _bind(self.root / "report.json", report)
        return report


def run():
    root = design.OUTPUT
    with study.isolated_teacher_key():
        if root.resolve() != root or (root / "extensions.json").exists():
            raise ValueError("Expected the fixed local output")
        root.mkdir(mode=0o700, exist_ok=True)
        with journal.locked_output(root):
            return EditStudy(design.preflight(), root).execute()
