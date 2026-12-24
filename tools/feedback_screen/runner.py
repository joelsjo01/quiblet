"""Matched local investigations with one fixed, previously trained policy."""

import json
import shutil
from pathlib import Path

from quiblet import investigator as gen, research_investigator as flow
from quiblet.automatic_tests import MAX_AUTOMATIC_TESTS
from quiblet.cases import verified_bytes
from quiblet.learning import assessment, journal, study
from quiblet.supervision import fingerprint
from quiblet.team_investigator import ROOT, validate_config
from tools.feedback_screen import inputs
from tools.paired_sft import evaluation

OUTPUT = ROOT / "artifacts/feedback-screen-20261221"
SECONDS = 3 * 3600
MAX_TURNS = 512
PAIRS = (("train-extract", 601), ("train-carry", 602), ("train-action-router-360", 603))


def _jobs():
    """Neutral working paths. Alternate which condition goes first across consecutive pairs."""
    jobs = []
    for i, (case, seed) in enumerate(PAIRS):
        order = ("automatic", "current") if i % 2 else ("current", "automatic")
        for arm in order:
            jobs.append(
                dict(
                    id=f"trial-{len(jobs) + 1:02}",
                    kind="evaluate",
                    policies=["attempt"],
                    case=case,
                    seed=seed,
                    arm=arm,
                )
            )
    return jobs


def _sources():
    # Study pins quiblet/ separately. Include the exact input verifier and replay checker.
    return {
        str(path.relative_to(ROOT)): gen.sha(path)
        for folder in (Path(__file__).parent, Path(evaluation.__file__).parent)
        for path in sorted(folder.glob("*.py"))
    }


def preflight():
    sources = _sources()
    original = inputs.inputs()
    cases = original["cases"]
    expected = {name for name, _ in PAIRS}
    if (
        cases.keys() != expected
        or original["controls"].keys() != expected
        or any(cases[k]["id"] != k or cases[k]["split"] != "train" for k in expected)
    ):
        raise ValueError("Expected the three reviewed training cases and controls")
    cfg = original["config"]
    config = dict(
        cfg,
        feedback_screen=True,
        learning_max_turns=MAX_TURNS,
        supervision=dict(cfg["supervision"], wall_seconds=SECONDS),
    )
    validate_config(config)
    if config.get("learning_offline") is not True or config.get("repair_assignment") is not True:
        raise ValueError("The feedback comparison requires local offline repair investigations")
    if sources != _sources():
        raise ValueError("Screen code changed during preflight")
    return dict(
        version=1,
        model=original["model"],
        cases=dict(version=1, cases=[cases[name] for name, _ in PAIRS]),
        config=config,
        settings=original["settings"],
        wall_seconds=SECONDS,
        max_turns=MAX_TURNS,
        jobs=_jobs(),
        feedback=dict(
            sources=sources,
            policy=original["policy"],
            controls=original["controls"],
            provenance=original["provenance"],
            max_automatic_tests=MAX_AUTOMATIC_TESTS,
        ),
    )


def _check_submission(case, output, session, grade):
    """Recheck frozen replay evidence and score independent rows under the original training contract."""
    selected = session["selection"]
    if grade["submitted"] != (selected is not None) or grade["submitted"] != (
        session["termination"] == "model_finish"
    ):
        raise ValueError("An automatic measurement cannot submit a repair")
    if selected is not None:
        if flow.select_test(session["tests"], grade["test"]) != selected:
            raise ValueError("Submission differs from the selected snapshot")
        evaluation._verify_replay(case, output, session, grade)
    if not grade["replayed"]:
        if grade["status"] != "failed" or grade["success"]:
            raise ValueError("A successful repair requires independent replay")
        return
    if not selected or selected["patch_sha256"] != grade["patch_sha256"]:
        raise ValueError("Independent measurement requires the selected patch")
    panel = json.loads(verified_bytes(Path(case["panel"]), case["panel_sha256"]))
    inputs.verify_score(case, panel, output, grade["patch_sha256"], grade)


class FeedbackStudy(study.Study):
    """Use the normal job journal, pause seals, episode wall clock and independent grader."""

    def __init__(self, plan, root):
        super().__init__(plan, root, None)
        self.screen = plan["feedback"]
        self.policy = self.screen["policy"]
        if self.policy["base"] != self.base["sha256"] or self.policy["rank"] != self.base["rank"]:
            raise ValueError("Unexpected base investigator or adapter rank")
        self.openings = {}
        self.arms = {name: {} for name, _ in PAIRS}

    def guard(self):
        super().guard()
        if (
            self.screen["sources"] != _sources()
            or gen.sha(self.policy["adapter"]) != self.policy["sha256"]
            or gen.read(self.root / "registration.json") != self.registration
        ):
            raise ValueError("Feedback screen registration, source or policy changed")
        # Also validate jobs restored by the journal, which do not enter dispatch.
        for job in self.plan["jobs"]:
            if job["id"] in self.results and job["arm"] not in self.arms[job["case"]]:
                self._accept(job, self.results[job["id"]])

    def dispatch(self, job, directory):
        if shutil.disk_usage(self.root).free < 32 * 2**30:
            raise RuntimeError("Less than 32 GiB free for scratch files, patches and replay")
        return self.attempt(
            directory / "attempt",
            job["case"],
            job["seed"],
            policy=self.policy,
            automatic_tests=job["arm"] == "automatic",
        )

    def _accept(self, job, result):
        from tools.feedback_screen import report

        folder = self.root / "jobs" / job["id"] / "attempt"
        case_id, arm = job["case"], job["arm"]
        case = self.cases[case_id, "train"]
        grade = result["grade"]
        session = json.loads(verified_bytes(folder / "session/session.json", grade["session_sha256"]))
        assisted = arm == "automatic"
        meta = session["learning"]
        expected = dict(
            state=fingerprint({"case": fingerprint(case), "study": self.identity, "start": 0}),
            case_sha256=fingerprint(case),
            split="train",
            actor="student",
            policy=self.policy,
            capture=False,
            start_turn=0,
            prefix_seed=None,
            assisted=assisted,
            arm_seed=job["seed"],
            deadline=self.registration["epoch"] + SECONDS,
            max_turns=MAX_TURNS,
            wall_seconds=SECONDS,
        )
        if assisted:
            expected["automatic_tests"] = True
        attempt = journal._committed(folder, fingerprint([expected, None, False]))
        if (
            meta != expected
            or attempt["grade"] != grade
            or result["directory"] != str(folder / "session")
            or json.loads(verified_bytes(folder / "grade/assessment.json", result["grade_sha256"])) != grade
            or grade["status"] == "infra_error"
            or grade["case_id"] != case_id
            or grade["split"] != "train"
            or grade["case_sha256"] != fingerprint(case)
            or grade["panel_sha256"] != case["panel_sha256"]
            or grade["qualification_sha256"] != self.screen["controls"][case_id]["qualification_sha256"]
            or grade["model_sha256"] != self.policy["base"]
            or grade["sources_sha256"] != fingerprint(self.registration["sources"])
            or grade["config_sha256"] != gen.sha(self.config)
            or grade["assisted"] is not assisted
            or grade["eligible_for_rl"]
            or grade["paid_usd"]
            or grade["paid_eur"]
            or any(grade[k] != v for k, v in assessment._attribution(session).items())
        ):
            raise ValueError("Changed trial, assistance or assessment")
        opening = fingerprint(gen.read(folder / "session/turn-000/prompt-tokens.json"))
        # A deadline can interrupt a worker before it returns policy metadata.
        # The independent session audit verifies the request even for that turn.
        if (
            opening != grade["first_prompt_sha256"]
            or opening != self.openings.setdefault(case_id, opening)
            or any(
                g["sampling_seed"] != flow.turn_sampling_seed(job["seed"], i)
                or (g.get("supervision") or {}).get("reason") != "session_deadline"
                and g.get("learning") != dict(policy=self.policy, capture=False)
                for i, g in enumerate(session["generations"])
            )
        ):
            raise ValueError("Different opening prompt or sampling seed in matched pair")
        _check_submission(case, folder / "grade", session, grade)
        self.arms[case_id][arm] = report.summarize(session, grade)

    def execute(self):
        self.run()
        # Re-read the chain and all receipts after the last (potentially long) trial.
        journal.register(self.root, self.registration)
        summary = dict(
            arms=self.arms,
            controls=self.screen["controls"],
            policy_sha256=self.policy["sha256"],
            registration_sha256=gen.sha(self.root / "registration.json"),
            study_sha256=gen.sha(self.root / "study.json"),
        )
        path = self.root / "report.json"
        if not path.exists():
            gen.write(path, summary, replace=False)
        if fingerprint(gen.read(path)) != fingerprint(summary):
            raise ValueError("Feedback report differs from the verified study")
        return summary


def run():
    """Start or resume the exact six local attempts. Never extend the queue or launch training."""
    with study.isolated_teacher_key():
        if OUTPUT.is_symlink() or OUTPUT.resolve() != OUTPUT:
            raise ValueError("Unexpected output alias")
        OUTPUT.mkdir(mode=0o700, exist_ok=True)
        with journal.locked_output(OUTPUT):
            if (OUTPUT / "extensions.json").exists():
                raise ValueError("The feedback screen has a fixed queue")
            return FeedbackStudy(preflight(), OUTPUT).execute()
