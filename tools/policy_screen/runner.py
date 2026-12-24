"""One fixed three-by-three comparison, with no training or assisted arms."""

import json
import shutil
import time
from pathlib import Path

from quiblet import investigator as gen, research_investigator as flow
from quiblet.cases import verified_bytes
from quiblet.learning import assessment, branches, journal, study
from quiblet.learning.evaluation import compare_attempts
from quiblet.supervision import ExecutionControl, fingerprint
from quiblet.team_audit import verify_session
from quiblet.team_investigator import ROOT, validate_config
from tools.feedback_screen import inputs, report
from tools.feedback_screen.runner import _check_submission, _sources as feedback_sources
from tools.paired_sft import pilot
from tools.policy_screen import states

OUTPUT = ROOT / "artifacts/policy-screen-20261221"
FOLLOWUP = pilot.OUTPUT.with_name("supervised-followup")
FOLLOWUP_SHA = "67093c60dc0b06cf87f432fa2c2d74e3a1d503c64985cfb75511d936b2d8d660"
SECONDS = 10800
MAX_TURNS = 512
ARMS = ("correction_standard", "correction", "base")
CASES = (("train-extract", 611), ("train-carry", 612), ("train-action-router-360", 613))


def jobs():
    # Keep case and checkpoint names out of the student working directory.
    queue = []
    for i, (case, seed) in enumerate(CASES):
        for arm in ARMS[i:] + ARMS[:i]:
            queue.append(
                dict(
                    id=f"trial-{len(queue) + 1:02}",
                    kind="evaluate",
                    policies=["attempt"],
                    case=case,
                    arm=arm,
                    seed=seed,
                )
            )
    return queue


def sources():
    return {
        **feedback_sources(),
        **{str(p.relative_to(ROOT)): gen.sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
    }


def policies(original):
    followup = json.loads(verified_bytes(FOLLOWUP / "report.json", FOLLOWUP_SHA))
    training = followup["training"]["correction_standard"]
    policy = training["policy"]
    base, first = original["base"], original["policy"]
    adapter = FOLLOWUP / "jobs/correction_standard/update/adapter.safetensors"
    result = dict(base=base, correction=first, correction_standard=policy)
    if (
        training["parent"] != first["sha256"]
        or [row["step"] for row in training["history"]] != list(range(2, 17))
        or policy != dict(base, adapter=str(adapter), sha256=policy["sha256"])
        or adapter.resolve() != adapter
        or any(p["sha256"] != followup["comparison"]["policies"][name] for name, p in result.items())
        or len({p["sha256"] for p in result.values()}) != len(ARMS)
    ):
        raise ValueError("Expected distinct frozen, one-step and 16-step standard corrective policies")
    verified_bytes(adapter, policy["sha256"])
    return result, training["worker_seconds"]


def preflight():
    code = sources()
    original = inputs.inputs()
    actors, fit_seconds = policies(original)
    cases = original["cases"]
    expected = {name for name, _ in CASES}
    config = original["config"]
    config = dict(
        config, learning_max_turns=MAX_TURNS, supervision=dict(config["supervision"], wall_seconds=SECONDS)
    )
    validate_config(config)
    if (
        cases.keys() != expected
        or original["controls"].keys() != expected
        or any(cases[k]["id"] != k or cases[k]["split"] != "train" for k in expected)
        or config.get("learning_offline") is not True
        or config.get("repair_assignment") is not True
        or config.get("feedback_screen")
        or sources() != code
    ):
        raise ValueError("Expected three registered offline training cases and unchanged code")
    return dict(
        version=1,
        model=original["model"],
        config=config,
        settings=original["settings"],
        cases=dict(version=1, cases=[cases[name] for name, _ in CASES]),
        wall_seconds=SECONDS,
        max_turns=MAX_TURNS,
        jobs=jobs(),
        policies=actors,
        controls=original["controls"],
        runner_sources=code,
        provenance=dict(
            original["provenance"],
            followup_report_sha256=FOLLOWUP_SHA,
            correction_standard_additional_worker_seconds=fit_seconds,
        ),
    )


class PolicyStudy(study.Study):
    def __init__(self, plan, root):
        super().__init__(plan, root, None)
        self.policies = plan["policies"]
        if self.policies["base"] != self.base or plan["jobs"] != jobs():
            raise ValueError("Changed baseline or queue")
        self.openings = {}
        self.arms = {name: {} for name, _ in CASES}

    def guard(self):
        super().guard()
        if (
            sources() != self.plan["runner_sources"]
            or gen.read(self.root / "registration.json") != self.registration
            or any(p["adapter"] and gen.sha(p["adapter"]) != p["sha256"] for p in self.policies.values())
        ):
            raise ValueError("Policy, source or registration changed during comparison")
        # Runs recovered from the journal pass through the same checks as newly finished trials.
        for job in self.plan["jobs"]:
            if job["id"] in self.results and job["arm"] not in self.arms[job["case"]]:
                self._accept(job, self.results[job["id"]])

    def _meta(self, job):
        case = fingerprint(self.cases[job["case"], "train"])
        return dict(
            state=fingerprint(dict(case=case, study=self.identity, start=0)),
            case_sha256=case,
            split="train",
            actor="student",
            policy=self.policies[job["arm"]],
            capture=False,
            start_turn=0,
            prefix_seed=None,
            assisted=False,
            arm_seed=job["seed"],
            deadline=self.registration["epoch"] + SECONDS,
            max_turns=MAX_TURNS,
            wall_seconds=SECONDS,
        )

    def dispatch(self, job, directory):
        if shutil.disk_usage(self.root).free < 32 * 2**30:
            raise RuntimeError("Insufficient local space for a new investigation and independent replay")
        case = self.case(job["case"], "train")
        folder = directory / "attempt"
        folder.mkdir(exist_ok=True)
        path = folder / "session"
        meta = self._meta(job)
        record = verify_session(path) if path.exists() else None
        if record:
            if (
                record["learning"] != meta
                or record["phase"] not in ("paused", "stopped", "finished")
                or any(e["reason"] != "session_deadline" for e in record["interruptions"])
            ):
                raise ValueError("Uncommitted or mismatched trial")
            if record["phase"] == "paused":
                branches.verify_pause(path)
                if states.verify(folder / "states", record) != gen.read(folder / "paused-states.json"):
                    raise ValueError("Changed states during pause")
        if not record or record["phase"] == "paused":
            episode = states.CollectingEpisode(
                self.config,
                self.model,
                case["directory"],
                path,
                registered_case=case,
                resume=bool(record),
            )
            record = episode.start(meta, parent=self.control, pause=self.root / "PAUSE")
            if record["phase"] == "paused":
                gen.write(folder / "pause.json", branches.mutable_state(path))
                gen.write(folder / "paused-states.json", states.verify(folder / "states", record))
                raise InterruptedError("Trial saved. Remove PAUSE and rerun to resume")

        self.guard()
        journal.prepare_local_retry(folder / "grade")
        budget = self.plan["config"]["overnight"]["evaluation_wall_seconds"]
        control = ExecutionControl(stop_path=self.root / "STOP", deadline_unix_seconds=time.time() + budget)
        grade = assessment.assess_attempt(path, case, folder / "grade", control=control, assisted=False)
        if grade["status"] == "infra_error":
            raise RuntimeError(f"Trial {job['id']} needs review: {grade['reason']}")
        return dict(grade=grade, states=states.verify(folder / "states", record))

    def _accept(self, job, result):
        case_id, arm = job["case"], job["arm"]
        case = self.cases[case_id, "train"]
        folder = self.root / "jobs" / job["id"] / "attempt"
        grade = result["grade"]
        session = json.loads(verified_bytes(folder / "session/session.json", grade["session_sha256"]))
        meta = self._meta(job)
        opening = fingerprint(gen.read(folder / "session/turn-000/prompt-tokens.json"))
        if (
            session["learning"] != meta
            or gen.read(folder / "grade/assessment.json") != grade
            or grade["status"] == "infra_error"
            or grade["case_id"] != case_id
            or grade["case_sha256"] != fingerprint(case)
            or grade["split"] != "train"
            or grade["panel_sha256"] != case["panel_sha256"]
            or grade["qualification_sha256"] != self.plan["controls"][case_id]["qualification_sha256"]
            or grade["model_sha256"] != self.base["sha256"]
            or grade["config_sha256"] != gen.sha(self.config)
            or grade["sources_sha256"] != fingerprint(self.registration["sources"])
            or grade["assisted"]
            or grade["eligible_for_rl"]
            or grade["paid_usd"]
            or grade["paid_eur"]
            or any(grade[k] != v for k, v in assessment._attribution(session).items())
            or opening != grade["first_prompt_sha256"]
            or opening != self.openings.setdefault(case_id, opening)
            or any(
                g["sampling_seed"] != flow.turn_sampling_seed(job["seed"], i)
                or (g.get("supervision") or {}).get("reason") != "session_deadline"
                and g.get("learning") != dict(policy=meta["policy"], capture=False)
                for i, g in enumerate(session["generations"])
            )
            or result["states"] != states.verify(folder / "states", session)
        ):
            raise ValueError("Changed opening, policy, training states or grade")
        _check_submission(case, folder / "grade", session, grade)
        self.arms[case_id][arm] = dict(
            report.summarize(states.annotated(folder, session), grade),
            trial=job["id"],
            states=result["states"],
            state_copy_seconds=sum(item["copy_seconds"] for item in result["states"]),
        )

    def execute(self):
        self.run()
        journal.register(self.root, self.registration)
        grades = {
            arm: [self.results[j["id"]]["grade"] for j in self.plan["jobs"] if j["arm"] == arm]
            for arm in ARMS
        }
        wins = {arm: [g["case_id"] for g in rows if g["success"]] for arm, rows in grades.items()}
        summary = dict(
            comparison=compare_attempts(grades, baseline="base"),
            successful_cases=wins,
            candidates_for_replication=[arm for arm in ARMS if len(wins[arm]) >= 2],
            arms=self.arms,
            controls=self.plan["controls"],
            registration_sha256=gen.sha(self.root / "registration.json"),
            study_sha256=gen.sha(self.root / "study.json"),
            provenance=self.plan["provenance"],
        )
        output = self.root / "report.json"
        if not output.exists():
            gen.write(output, summary, replace=False)
        if fingerprint(gen.read(output)) != fingerprint(summary):
            raise ValueError("Policy report changed")
        return summary


def run():
    with study.isolated_teacher_key():
        if OUTPUT.is_symlink() or OUTPUT.resolve() != OUTPUT:
            raise ValueError("Unexpected output alias")
        OUTPUT.mkdir(mode=0o700, exist_ok=True)
        with journal.locked_output(OUTPUT):
            if (OUTPUT / "extensions.json").exists():
                raise ValueError("Fixed queue only")
            return PolicyStudy(preflight(), OUTPUT).execute()
