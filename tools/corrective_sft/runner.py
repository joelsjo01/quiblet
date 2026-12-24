"""One fixed offline study. Teach on saved failures, fit from frozen, then compare unaided."""

import json
import shutil
from pathlib import Path

from quiblet import investigator as gen, research_investigator as flow
from quiblet.cases import verified_bytes
from quiblet.learning import assessment, journal, study
from quiblet.learning.evaluation import compare_attempts
from quiblet.learning.teacher import make_teacher
from quiblet.supervision import fingerprint
from quiblet.team_investigator import ROOT, _sources
from tools.corrective_sft import continuation, fit, lessons, mixture
from tools.feedback_screen import report
from tools.feedback_screen.runner import _check_submission
from tools.paired_sft import pilot
from tools.policy_screen import runner as phase1

OUTPUT = ROOT / "artifacts/corrective-sft-20261222"
PARENT = {
    "report.json": "1b1710bc7cd42aac8811f3e18edda969e7e124830dfe098b0ce1de3921c54c95",
    "registration.json": "52cb49609993a4c0512f185648311a5c345dd607a9503b3c42875f107f0e42be",
    "study.json": "ca2cf464dc608ecb385e8d246572d3536ab22a0e9afa3729fb6a8237648bb2ae",
    "config.json": "e44fd87bd3b18d9e34463d84d76f136c75800629f0d8ecb25dd45f407f791bc8",
}
ARMS = ("corrective", "base", "correction")


def sources():
    files = [
        *sorted(Path(__file__).parent.glob("*.py")),
        lessons.CONTRAST,
        ROOT / "tools/blend_demo.py",
        ROOT / "tools/lesson_export.py",
    ]
    return {**phase1.sources(), **{str(p.relative_to(ROOT)): gen.sha(p) for p in files}}


def jobs():
    parents = {j["id"]: j["case"] for j in phase1.jobs()}
    queue = [
        dict(row, id=f"teach-{i:02}", lesson=row["id"], kind="teach", case=parents[row["trial"]])
        for i, row in enumerate(lessons.lessons(), 1)
    ]
    queue.append(dict(id="fit", kind="sft", policy="base"))
    for i, (case, _) in enumerate(phase1.CASES):
        for k, arm in enumerate(ARMS[i:] + ARMS[:i]):
            queue.append(
                dict(
                    id=f"trial-{3 * i + k + 1:02}",
                    kind="evaluate",
                    policies=["attempt"],
                    case=case,
                    arm=arm,
                    seed=621 + i,
                )
            )
    if len(set(j["id"] for j in queue)) != len(queue):
        raise ValueError("Duplicate job")
    return queue


def preflight():
    code = sources()
    parent = phase1.preflight()
    saved = gen.read(phase1.OUTPUT / "registration.json")
    if (
        any(gen.sha(phase1.OUTPUT / name) != sha for name, sha in PARENT.items())
        or saved["plan"] != parent
        or saved["sources"] != _sources()
    ):
        raise ValueError("Changed Phase 1 inputs or controller")
    cases = {c["id"]: c for c in parent["cases"]["cases"]}
    queue = jobs()
    for j in queue:
        if j["kind"] == "teach":
            _, item = continuation._snapshot(
                j["trial"], j["turn"], cases[j["case"]], phase1.OUTPUT / "config.json", Path(parent["model"])
            )
            actions = j["actions"]
            make_teacher(dict(provider="scripted", actions=actions), OUTPUT / "unused")
            if (
                len(actions) > item["remaining_turns"]
                or actions[-1]["action"] != "finish"
                or any(not 0 <= i < len(actions) - 1 for i in j["exclude"])
                or j["turn"] <= 4
            ):
                raise ValueError("Incomplete lesson or invalid label exclusions")
    clean = mixture.originals()
    plan = dict(
        parent,
        jobs=queue,
        runner_sources=code,
        policies={k: parent["policies"][k] for k in ("base", "correction")},
        settings=dict(parent["settings"], epochs=fit.EPOCHS),
        provenance=dict(
            parent["provenance"],
            phase1=PARENT,
            original_manifest=pilot.MANIFEST,
            clean_sha256=fingerprint(clean),
        ),
    )
    fit._request(plan, plan["policies"]["base"], clean)
    if sources() != code:
        raise ValueError("Runner changed during registration")
    return plan, clean


def _publish(path, value):
    if not path.exists():
        gen.write(path, value, replace=False)
    if path.is_symlink() or fingerprint(gen.read(path)) != fingerprint(value):
        raise ValueError(f"Changed report at {path}")


class CorrectiveStudy(study.Study):
    def __init__(self, plan, root, clean):
        super().__init__(plan, root, None)
        self.policies = dict(plan["policies"])
        if (
            self.policies["base"] != self.base
            or plan["jobs"] != jobs()
            or fingerprint(clean) != plan["provenance"]["clean_sha256"]
        ):
            raise ValueError("Changed investigator, demonstrations or queue")
        self.clean = clean
        self.openings = {}
        self.arms = {name: {} for name, _ in phase1.CASES}

    def _dataset(self):
        teaching = [j for j in self.plan["jobs"] if j["kind"] == "teach"]
        items, audit = mixture.assemble(self.clean, teaching, self.results, self.model)
        _publish(self.root / "mixture.json", audit)
        return items, audit

    def guard(self):
        super().guard()
        if (
            sources() != self.plan["runner_sources"]
            or gen.read(self.root / "registration.json") != self.registration
            or gen.sha(self.config) != PARENT["config.json"]
            or any(gen.sha(phase1.OUTPUT / k) != v for k, v in PARENT.items())
            or any(p["adapter"] and gen.sha(p["adapter"]) != p["sha256"] for p in self.policies.values())
        ):
            raise ValueError("Study source, configuration, policy or registration changed")
        if "fit" in self.results and "corrective" not in self.policies:
            result = self.results["fit"]
            items, audit = self._dataset()
            if audit != result["mixture"]:
                raise ValueError("Changed training rows")
            fit.verify(
                self.root / "jobs/fit/update", plan=self.plan, base=self.base, items=items, result=result
            )
            self.policies["corrective"] = result["policy"]
            if len({p["sha256"] for p in self.policies.values()}) != len(ARMS):
                raise ValueError("Expected three different investigators")
        for j in self.plan["jobs"]:
            if j["kind"] == "evaluate" and j["id"] in self.results and j["arm"] not in self.arms[j["case"]]:
                self._accept(j, self.results[j["id"]])

    def dispatch(self, job, directory):
        if shutil.disk_usage(self.root).free < 32 * 2**30:
            raise RuntimeError("Insufficient space for new local work and replay")
        pause = self.root / "PAUSE"
        if job["kind"] == "teach":
            return continuation.run(
                directory / "attempt",
                config=self.config,
                model=self.model,
                case=self.case(job["case"], "train"),
                trial=job["trial"],
                turn=job["turn"],
                actions=job["actions"],
                control=self.control,
                pause=pause,
            )
        if job["kind"] == "sft":
            items, audit = self._dataset()
            self.guard()
            result = fit.train(
                directory / "update",
                plan=self.plan,
                base=self.base,
                items=items,
                control=self.control,
                pause=pause,
            )
            return dict(result, mixture=audit)
        if job["kind"] != "evaluate":
            raise ValueError("Unknown job")
        return self.attempt(directory / "attempt", job["case"], job["seed"], policy=self.policies[job["arm"]])

    def _accept(self, job, result):
        case_id, arm = job["case"], job["arm"]
        case = self.cases[case_id, "train"]
        folder = self.root / "jobs" / job["id"] / "attempt"
        g = result["grade"]
        session = json.loads(verified_bytes(folder / "session/session.json", g["session_sha256"]))
        opening = fingerprint(gen.read(folder / "session/turn-000/prompt-tokens.json"))
        policy = self.policies[arm]
        meta = session["learning"]
        expected = phase1.PolicyStudy._meta(self, job)
        attempt = journal._committed(folder, fingerprint([expected, None, False]))
        if (
            result["directory"] != str(folder / "session")
            or json.loads(verified_bytes(folder / "grade/assessment.json", result["grade_sha256"])) != g
            or meta != expected
            or attempt["grade"] != g
            or g["case_id"] != case_id
            or g["case_sha256"] != fingerprint(case)
            or g["panel_sha256"] != case["panel_sha256"]
            or g["qualification_sha256"] != self.plan["controls"][case_id]["qualification_sha256"]
            or g["config_sha256"] != gen.sha(self.config)
            or g["model_sha256"] != self.base["base"]
            or g["sources_sha256"] != fingerprint(self.registration["sources"])
            or g["status"] == "infra_error"
            or g["split"] != "train"
            or g["assisted"]
            or g["eligible_for_rl"]
            or g["paid_usd"]
            or g["paid_eur"]
            or any(g[k] != v for k, v in assessment._attribution(session).items())
            or opening != g["first_prompt_sha256"]
            or opening != self.openings.setdefault(case_id, opening)
            or any(
                call["sampling_seed"] != flow.turn_sampling_seed(job["seed"], i)
                or (call.get("supervision") or {}).get("reason") != "session_deadline"
                and call.get("learning") != dict(policy=policy, capture=False)
                for i, call in enumerate(session["generations"])
            )
        ):
            raise ValueError("Unaided comparison changed")
        _check_submission(case, folder / "grade", session, g)
        summary = report.summarize(session, g)
        # Fresh trials have no host strategy scanner. Never report an unmeasured zero.
        for metrics in (summary, summary["by_turn_12"], summary["by_two_hours"]):
            for key in ("first_candidate_turn", "candidate_versions", "incomplete_scans"):
                metrics.pop(key)
        self.arms[case_id][arm] = dict(summary, trial=job["id"])

    def execute(self):
        self.run()
        journal.register(self.root, self.registration)
        grades = {
            arm: [self.results[j["id"]]["grade"] for j in self.plan["jobs"] if j.get("arm") == arm]
            for arm in ARMS
        }
        wins = {arm: [g["case_id"] for g in rows if g["success"]] for arm, rows in grades.items()}
        result = dict(
            comparison=compare_attempts(grades, baseline="base"),
            successful_cases=wins,
            candidates_for_replication=[arm for arm in ARMS if len(wins[arm]) >= 2],
            arms=self.arms,
            controls=self.plan["controls"],
            mixture=self.results["fit"]["mixture"],
            training_loss=self.results["fit"]["fit"],
            registration_sha256=gen.sha(self.root / "registration.json"),
            study_sha256=gen.sha(self.root / "study.json"),
            provenance=self.plan["provenance"],
        )
        _publish(self.root / "report.json", result)
        return result


def run():
    with study.isolated_teacher_key():
        if OUTPUT.resolve() != OUTPUT or (OUTPUT / "extensions.json").exists():
            raise ValueError("Expected the fixed local output")
        OUTPUT.mkdir(mode=0o700, exist_ok=True)
        with journal.locked_output(OUTPUT):
            plan, clean = preflight()
            return CorrectiveStudy(plan, OUTPUT, clean).execute()
