"""A fixed two-by-two continuation of the offline supervised pilot."""

import shutil
import time
from contextlib import ExitStack
from pathlib import Path

from quiblet import investigator as gen
from quiblet.learning import journal, study
from quiblet.learning.evaluation import compare_attempts
from quiblet.supervision import ExecutionControl, fingerprint
from tools.paired_sft import evaluation, pilot
from tools.sft_followup import fit, parent, workflow

OUTPUT = pilot.OUTPUT.with_name("supervised-followup")
STEPS = 16


def sources():
    return {p.name: gen.sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))}


def registration(original):
    """Keep the original prompt's two timestamps. Each episode has a fresh wall timer."""
    plan = original["plan"]
    arms = [
        dict(id=context + suffix, kind="sft", context=context, name_mass=mass)
        for context, suffix, mass in [
            ("clean", "_standard", 0.0),
            ("correction", "_focused", 0.25),
            ("clean", "_focused", 0.25),
            ("correction", "_standard", 0.0),
        ]
    ]
    compare = dict(
        id="compare",
        kind="evaluate",
        policies=[a["id"] for a in arms],
        case=evaluation.CASE_ID,
        seed=evaluation.SEED,
    )
    link = dict(
        registration=parent.REGISTRATION,
        updates=parent.UPDATES,
        pilot_release=parent.RELEASE,
        sources=sources(),
        total_steps=STEPS,
    )
    spec = dict(plan, settings=dict(plan["settings"], epochs=STEPS - 1), jobs=[*arms, compare], followup=link)
    return dict(original, plan=spec)


def _check_machine(root):
    if any((root / marker).exists() for marker in ("PAUSE", "STOP")):
        raise InterruptedError(f"Stop or pause requested at {root}")
    if shutil.disk_usage(root).free < 32 * 2**30:
        raise RuntimeError("Less than 32 GiB free for scratch files and evaluation")


def _register(root, expected):
    path = root / "registration.json"
    if not path.exists():
        journal.check_initial_output(root, expected["plan"]["config"])
        if not (root / "config.json").exists():
            gen.write(root / "config.json", gen.read(pilot.OUTPUT / "config.json"))
        gen.write(path, expected, replace=False)
    if (
        path.is_symlink()
        or gen.read(path) != expected
        or gen.sha(root / "config.json") != gen.sha(pilot.OUTPUT / "config.json")
        or (root / "extensions.json").exists()
    ):
        raise ValueError("Changed follow-up registration, clock or configuration")


def _handoff(root):
    """Wait for the pilot's exclusive lock, never for a particular score."""
    print("Waiting for the signed-off pilot comparison", flush=True)
    with ExitStack() as stack:
        while True:
            _check_machine(root)
            _check_machine(pilot.OUTPUT)
            try:
                stack.enter_context(journal.locked_output(pilot.OUTPUT))
            except BlockingIOError:
                time.sleep(20)
            else:
                break
        print("Rechecking pilot inputs, updates and independent grades", flush=True)
        return parent.verify()


def _compare(grades):
    return compare_attempts({name: [grade] for name, grade in grades.items()}, baseline="base")


def _summary(root, name, grade):
    job = "frozen" if name == "base" else "compare"
    path = root / "jobs" / job / name / "session/session.json"
    if gen.sha(path) != grade["session_sha256"]:
        raise ValueError("Session changed during workflow review")
    return workflow.summarize(gen.read(path), grade)


class Followup(study.Study):
    def __init__(self, plan, root, previous, report):
        super().__init__(plan, root, None)
        self.previous = previous
        self.parent_report = report
        self.accepted = set()

    def guard(self):
        super().guard()
        _check_machine(self.root)
        parent.check_pins()
        if sources() != self.plan["followup"]["sources"]:
            raise ValueError("Follow-up sources changed")
        for arm in self.plan["jobs"][:-1]:
            name = arm["id"]
            if name in self.results and name not in self.accepted:
                source = self.previous[arm["context"]]
                job = fit.request(self.plan, arm, source)
                fit.verify(self.root / "jobs" / name / "update", job, source, self.results[name])
                self.accepted.add(name)

    def dispatch(self, job, directory):
        if job["kind"] == "sft":
            source = self.previous[job["context"]]
            request = fit.request(self.plan, job, source)
            return fit.run(self.root, directory / "update", request, source)
        if job["id"] != "compare":
            raise ValueError("Unexpected job")
        grades = dict(self.previous["compare"]["grades"])
        for name in job["policies"]:
            policy = self.results[name]["policy"]
            attempt = self.attempt(
                directory / name, job["case"], job["seed"], policy=policy, split="development"
            )
            grade = grades[name] = attempt["grade"]
            evaluation._attempt(self.root, self.plan, name, policy, grade)
            _compare(grades)  # Reject a changed prompt or budget before the next rollout.
            print(name, _summary(self.root, name, grade), flush=True)
        return dict(grades=grades, comparison=_compare(grades))

    def execute(self):
        results = self.run()
        self.accepted.clear()
        self.guard()
        previous = self.previous["compare"]["grades"]
        grades = results["compare"]["grades"]
        names = self.plan["jobs"][-1]["policies"]
        if (
            set(grades) != {*previous, *names}
            or any(grades[k] != v for k, v in previous.items())
            or _compare(grades) != results["compare"]["comparison"]
            or gen.read(pilot.OUTPUT / "report.json") != self.parent_report
            or gen.sha(pilot.OUTPUT / "study.json") != self.parent_report["study_sha256"]
        ):
            raise ValueError("Development comparison changed")
        arms = {k: _summary(pilot.OUTPUT, k, v) for k, v in previous.items()}
        training = {}
        for name in names:
            result = results[name]
            evaluation._attempt(self.root, self.plan, name, result["policy"], grades[name])
            arms[name] = _summary(self.root, name, grades[name])
            training[name] = {
                k: result[k]
                for k in ("parent", "policy", "worker_seconds", "mlx_peak_bytes", "history", "fit")
            }
        report = dict(
            case=evaluation.CASE_ID,
            seed=evaluation.SEED,
            arms=arms,
            training=training,
            controls=self.parent_report["controls"],
            comparison=_compare(grades),
            parent_study_sha256=self.parent_report["study_sha256"],
            study_sha256=gen.sha(self.root / "study.json"),
        )
        path = self.root / "report.json"
        if not path.exists():
            gen.write(path, report, replace=False)
        if fingerprint(gen.read(path)) != fingerprint(report):
            raise ValueError("Changed follow-up report")
        return report

    def replay(self):
        """Only after publishing the primary result. Never use development in an update."""
        self.guard()
        job = dict(
            session=str(pilot.OUTPUT / "jobs/frozen/base/session"),
            session_sha256=self.previous["frozen"]["grades"]["base"]["session_sha256"],
            report_sha256=gen.sha(self.root / "report.json"),
            config=self.plan["config"],
            model=self.plan["model"],
            policies={
                **{k: self.previous[k]["policy"] for k in ("base", "clean", "correction")},
                **{k: self.results[k]["policy"] for k in self.plan["jobs"][-1]["policies"]},
            },
        )
        path, out = self.root / "replay-job.json", self.root / "replay.json"
        if not path.exists():
            gen.write(path, job, replace=False)
        if path.is_symlink() or out.is_symlink() or gen.read(path) != job:
            raise ValueError("Changed development replay inputs")
        print("Replaying frozen tool openings, after primary report", flush=True)
        checksum = gen.sha(path)
        control = ExecutionControl(stop_path=self.root / "STOP", deadline_unix_seconds=time.time() + 7200)
        study.run_worker(control, out, "tools.sft_followup.replay", path, checksum, out)
        self.guard()
        result = gen.read(out)
        if (
            result["job_sha256"] != checksum
            or gen.sha(path) != checksum
            or [(r["turn"], r["condition"]) for r in result["rows"]]
            != [(i, c) for i in range(1, 13) for c in ("recorded", "empty")]
            or any(r["scores"].keys() != job["policies"].keys() for r in result["rows"])
        ):
            raise ValueError("Incomplete post-evaluation replay")


def run():
    with study.isolated_teacher_key():
        expected = registration(parent.check_pins())
        if OUTPUT.resolve() != OUTPUT:
            raise ValueError("Unexpected output alias")
        OUTPUT.mkdir(mode=0o700, exist_ok=True)
        with journal.locked_output(OUTPUT):
            _check_machine(OUTPUT)
            _register(OUTPUT, expected)
            print("Registered", fingerprint(expected), time.time(), flush=True)
            spec, previous, report = _handoff(OUTPUT)
            if registration(dict(parent.check_pins(), plan=spec)) != expected:
                raise ValueError("Reconstructed parent or follow-up sources changed while waiting")
            controller = Followup(expected["plan"], OUTPUT, previous, report)
            primary = controller.execute()
            controller.replay()
            return primary
