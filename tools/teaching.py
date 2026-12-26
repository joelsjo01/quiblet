"""Collect supervised decisions from controlled comparisons and real student prefixes."""

import argparse
import json
import shutil
from pathlib import Path

from quiblet import investigator as gen
from quiblet.cases import verified_bytes
from quiblet.learning import branches, cases, journal, study
from quiblet.supervision import fingerprint
from quiblet.team_audit import verify_session
from quiblet.team_investigator import ROOT
from tools import teaching_data, teaching_queue, teaching_storage
from tools.edit_study import collection, design, inputs, optimizer, runner
from tools.paired_sft import pilot

REGISTRY = "68f86c3daab7edb70cafac9b20322ef9236187f3c5ad68ccd99e35d05dd0b18c"


def sources():
    paths = [Path(__file__), *sorted(Path(__file__).parent.glob("teaching_*.py"))]
    return {**design.sources(), **{str(p.relative_to(ROOT)): gen.sha(p) for p in paths}}


def plan():
    before = sources()
    original = inputs.inputs()
    registry = inputs._read(pilot.COLLECTION / "registry.json", REGISTRY)
    for name, receipt in teaching_queue.EXTRA.items():
        folder = ROOT / "artifacts/transfer-20261225" if name == "voice-position" else pilot.COLLECTION
        addition = inputs._read(folder / name / "registry.json", receipt)
        [entry] = addition["cases"]
        if entry["id"] != "train-" + name or entry["split"] != "train":
            raise ValueError("Unexpected additional teaching case")
        registry["cases"].append(entry)
    # Check all splits together, including the reserved comparison tasks.
    registry = cases.validate_plan(registry)
    train = {c["id"]: c for c in registry["cases"] if c["split"] == "train"}
    selected = train.keys() - set(inputs.CASE_IDS)
    queue = teaching_queue.jobs()
    if (
        any(train.get(k) != c for k, c in original["train"].items())
        or {j["case"] for j in queue} != selected
        or len({c["panel_sha256"] for c in train.values()}) != len(train)
    ):
        raise ValueError("Teaching and comparison cases must remain separate")
    config = design.config(original["config"])
    teaching_queue.validate(queue, config)
    folder = design.output("20261224") / "jobs/fit/update"
    fit = inputs._read(folder / "fit.json", design.QUERY_FIT)
    policy = fit["policies"]["query"]
    dims = gen.read(Path(original["model"]) / "config.json")["text_config"]
    optimizer._verify_adapter(folder, "query", policy, original["base"]["base"], dims)
    if fit["versions"] != original["provenance"]["worker_versions"] or sources() != before:
        raise ValueError("Changed sources or student runtime")
    return dict(
        version=3,
        jobs=queue,
        config=config,
        settings=dict(
            original["settings"], epochs=optimizer.SETTINGS["epochs"], sft_lr=optimizer.SETTINGS["lr"]
        ),
        model=original["model"],
        base=original["base"],
        student=policy,
        max_turns=design.TURNS,
        wall_seconds=design.SECONDS,
        cases=dict(version=1, cases=[train[k] for k in sorted(selected)]),
        runner_sources=before,
        provenance=dict(
            original["provenance"],
            registry_sha256=REGISTRY,
            reserved=list(inputs.CASE_IDS),
            fit_sha256=design.QUERY_FIT,
            extra=teaching_queue.EXTRA,
        ),
    )


def continuation(job, record, panel):
    """Choose from the student's public evidence. Never spend the same test twice."""
    tests = record["tests"]
    if not tests:
        return job
    # Invalid attempts consume budget too. The student can keep a measured
    # solution, even at exhaustion, if the public comparisons justify it.
    measured = collection._screen(record, panel)
    if len(measured) != sum(bool(t["valid"]) for t in tests):
        return None
    methods = ["student" if t["valid"] else "invalid" for t in tests]
    winners = [
        i
        for i in measured
        if not tests[i]["validation"]["empty"] and collection._choice(measured, dict(test=i)) == "admitted"
    ]
    if len(winners) == 1:
        steps = [dict(action="finish", test=winners[0])]
    elif len(tests) < 6 and all(not all(s["passes"] for s in ss) for ss in measured.values()):
        methods.extend(job["methods"])
        steps = [job["teacher"]["actions"][0], dict(action="finish", test=len(tests))]
    else:
        return None
    return dict(
        job,
        methods=methods,
        labels=list(range(len(steps))),
        exclude=[len(steps)],
        teacher=dict(provider="scripted", actions=steps + [dict(action="stop")]),
    )


class TeachingStudy(study.Study):
    def __init__(self, spec, root):
        super().__init__(spec, root, None)
        if self.base != spec["base"] or self.plan["jobs"] != teaching_queue.jobs():
            raise ValueError("Unexpected collection inputs")
        self.student = spec["student"]
        self.patches = {}

    def guard(self):
        super().guard()
        if (
            sources() != self.plan["runner_sources"]
            or gen.sha(self.student["adapter"]) != self.student["sha256"]
            or gen.read(self.root / "registration.json") != self.registration
        ):
            raise ValueError("Collection source, adapter or registration changed")

    def _meta(self, job, state, *, student=False):
        key = fingerprint(self.cases[job["case"], "train"])
        start = state.get("turns", 0)
        return dict(
            state=fingerprint(state or dict(case=key, study=self.identity, start=0)),
            case_sha256=key,
            split="train",
            actor="student" if student else "teacher",
            policy=self.student if student else self.base,
            capture=False,
            start_turn=start,
            prefix_seed=state.get("prefix_seed"),
            assisted=not student,
            arm_seed=job["seed"],
            deadline=self.registration["epoch"] + self.plan["wall_seconds"],
            max_turns=job["turns"] if student else self.plan["max_turns"] - start,
            wall_seconds=state.get("remaining", self.plan["wall_seconds"]),
        )

    def _prefix(self, name):
        """Only continue a sealed, unfinished student state."""
        result = self.results[name]
        if "snapshot" not in result:
            return None
        snapshot = result["snapshot"]
        folder = self.root / "jobs" / name / "attempt/session"
        job = next(j for j in self.plan["jobs"] if j["id"] == name)
        if (
            snapshot["directory"] != str(folder)
            or branches.seal(folder) != snapshot
            or snapshot["prefix_seed"] != job["seed"]
            or snapshot["turns"] != job["turns"]
            or snapshot["case_sha256"] != fingerprint(self.cases[job["case"], "train"])
            or snapshot["config_sha256"] != gen.sha(self.config)
        ):
            raise ValueError("Unmatched student prefix")
        record = json.loads(verified_bytes(folder / "session.json", snapshot["session_sha256"]))
        expected = self._meta(job, {}, student=True)
        sealed = journal._committed(folder.parent, fingerprint([expected, None, True]))
        versions = self.plan["provenance"]["worker_versions"]
        if (
            sealed["snapshot"] != snapshot
            or record["learning"] != expected
            or record["model_manifest_sha256"] != self.base["base"]
            or record["sources"] != self.registration["sources"]
            or any(
                c.get("learning") != dict(policy=self.student, capture=False)
                or any(c.get("environment", {}).get(k) != v for k, v in versions.items())
                for c in record["generations"]
            )
        ):
            raise ValueError("Expected the saved attention adapter throughout the student prefix")
        return snapshot

    def resolve(self, job):
        if "prefix" not in job:
            return job
        state = self._prefix(job["prefix"])
        if not state:
            return None
        record = inputs._read(Path(state["directory"]) / "session.json", state["session_sha256"])
        case = self.cases[job["case"], "train"]
        return continuation(job, record, inputs._read(Path(case["panel"]), case["panel_sha256"]))

    def dispatch(self, job, directory):
        if shutil.disk_usage(self.root).free < 24 * 2**30:
            raise RuntimeError("Insufficient reserve for an investigation and independent replay")
        if job["kind"] == "prefix":
            return self.attempt(
                directory / "attempt",
                job["case"],
                job["seed"],
                policy=self.student,
                turns=job["turns"],
                collect=True,
            )
        if job["kind"] != "teach" or job["teacher"]["provider"] != "scripted":
            raise ValueError("Only local data collection is supported")
        job = self.resolve(job)
        if job is None:
            return dict(skipped="No eligible student continuation")
        result = self.attempt(
            directory / "attempt",
            job["case"],
            job["seed"],
            policy=self.base,
            prefix=job.get("prefix"),
            teacher=job["teacher"],
        )
        teaching_storage.coalesce(directory / "attempt", result, self.patches)
        return result

    def _verified_attempt(self, job, result):
        case = self.cases[job["case"], "train"]
        folder = self.root / "jobs" / job["id"] / "attempt"
        state = self._prefix(job["prefix"]) if "prefix" in job else {}
        if state is None:
            raise ValueError("Missing sealed student prefix")
        expected = self._meta(job, state)
        start = expected["start_turn"]
        receipt = journal._committed(folder, fingerprint([expected, job["teacher"], False]))
        grade = result["grade"]
        record = json.loads(verified_bytes(folder / "session/session.json", grade["session_sha256"]))
        if (
            any(result[k] != receipt[k] for k in ("grade", "grade_sha256", "directory"))
            or result["directory"] != str(folder / "session")
            or inputs._read(folder / "grade/assessment.json", result["grade_sha256"]) != grade
            or record["learning"] != expected
            or record["sources"] != self.registration["sources"]
            or record["config_sha256"] != gen.sha(self.config)
            or record["private_sha256"] != case["private_sha256"]
            or record["model_manifest_sha256"] != self.base["base"]
            or grade["case_sha256"] != expected["case_sha256"]
            or grade["case_id"] != job["case"]
            or grade["status"] == "infra_error"
            or grade["eligible_for_rl"]
            or not grade["assisted"]
            or any(
                grade[k] != case[k]
                for k in ("split", "kind", "lineage", "mechanism", "family", "panel_sha256")
            )
            or not start < len(record["turns"]) <= self.plan["max_turns"]
        ):
            raise ValueError("Mismatched teaching receipt")
        if state:
            origin = dict(directory=state["directory"], turns=start, session_sha256=state["session_sha256"])
            prefix = inputs._read(Path(state["directory"]) / "session.json", state["session_sha256"])
            if (
                record["branch_origin"] != origin
                or record["generations"][:start] != prefix["generations"]
                or [t["generation_sha256"] for t in record["turns"][:start]]
                != [t["generation_sha256"] for t in prefix["turns"]]
            ):
                raise ValueError("Unmatched student history")
        # Successful attempts get the complete session audit during supervised admission.
        if not grade["success"] and verify_session(folder / "session", control=self.control) != record:
            raise ValueError("Changed session")
        inputs.verify_submission(case, folder / "grade", record, grade)
        return record

    def execute(self):
        self.run()
        journal.register(self.root, self.registration)
        self.guard()
        items, manifest = teaching_data.assemble(self)
        self.guard()
        runner._bind(self.root / "decisions.json", items)
        runner._bind(self.root / "mixture.json", manifest)
        report = dict(
            registration_sha256=gen.sha(self.root / "registration.json"),
            study_sha256=gen.sha(self.root / "study.json"),
            decisions_sha256=gen.sha(self.root / "decisions.json"),
            mixture=manifest,
        )
        runner._bind(self.root / "report.json", report)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = design.output(args.name)
    with study.isolated_teacher_key():
        spec = plan()
        print(
            json.dumps(
                dict(plan_sha256=fingerprint(spec), jobs=len(spec["jobs"]), cases=len(spec["cases"]["cases"]))
            ),
            flush=True,
        )
        if args.check:
            return
        root.mkdir(mode=0o700, exist_ok=True)
        if not (root / "registration.json").exists():
            journal.check_initial_output(root, spec["config"])
        with journal.locked_output(root):
            if (root / "extensions.json").exists():
                raise ValueError("Unexpected collection extension")
            report = TeachingStudy(spec, root).execute()
        print(json.dumps({k: v for k, v in report["mixture"].items() if k != "review"}, indent=2))


if __name__ == "__main__":
    main()
