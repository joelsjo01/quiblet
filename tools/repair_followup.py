"""Run offline repair comparisons beside curriculum-3. Publish review evidence only."""

import argparse
import json
from pathlib import Path

from quiblet import investigator as gen
from quiblet.learning import journal, study
from quiblet.learning.rollout import tokenizer_for
from quiblet.learning.teacher import _END, native_answer
from quiblet.supervision import fingerprint
from quiblet.team_investigator import ROOT
from quiblet.workspace_tools import team_tools
from tools import repair_candidates, teaching, teaching_data, teaching_queue
from tools.edit_study import collection, design, inputs, runner

PARENT = design.output("curriculum-3")
PINS = {
    "registration": "98915e76a081d9ddecc11554d3067f98a86596d3ee1e23961b20b95562c55dbb",
    "report": "09f8145cd866954a0e1f7757e19a43da4ef4037c8d437ccd3c539f43384c775b",
    "mixture": "4ad8f0e18a52272d807732d6829fb4ff9a97be48da6e9ae2f4bd18a221074b1b",
    "decisions": "1aecdc26f33510c4f13ee5f8551c5c3398053238e726633c823b052ebb39acdf",
    "study": "6b099d22920a0c1b3756452d238d439679ba0958a8103440cdd3044c5a337e03",
}
PREFIX = "trial-152"


def _sources():
    return {
        str(path.relative_to(ROOT)): gen.sha(path)
        for path in (Path(__file__), Path(repair_candidates.__file__))
    }


def _verify_parent():
    for name, digest in PINS.items():
        path = PARENT / f"{name}.json"
        if path.is_symlink() or gen.sha(path) != digest:
            raise ValueError(f"Original collection changed at {path}")


def parent_study():
    _verify_parent()
    registration = inputs._read(PARENT / "registration.json", PINS["registration"])
    report = inputs._read(PARENT / "study.json", PINS["study"])
    original = teaching.TeachingStudy(registration["plan"], PARENT)
    original.registration = registration
    original.identity = fingerprint(registration)
    original.results = report["results"]
    original.guard()
    chain = original.identity
    for job in original.plan["jobs"]:
        key = fingerprint([chain, job])
        result = journal._committed(PARENT / "jobs" / job["id"], key)
        if result != original.results[job["id"]]:
            raise ValueError("Mismatched original result")
        chain = fingerprint([key, result])
    if report["chain"] != chain or report["identity"] != original.identity:
        raise ValueError("Mismatched original registration")
    return original


def plan(original):
    jobs = repair_candidates.jobs()
    source = next(j for j in original.plan["jobs"] if j["id"] == PREFIX)
    config = original.plan["config"]
    teaching_queue.validate([source, *jobs], config)
    tools = team_tools(config=config)
    tokenizer = tokenizer_for(original.model)
    budget = min(16384, config["device_context_tokens"]) - config["team"]["max_prompt_tokens"]
    for job in jobs:
        if job["kind"] != "teach" or (job["case"], "train") not in original.cases:
            raise ValueError("Expected registered training cases only")
        prior = 5 if "prefix" in job else 0
        tests = [a["code"] for a in job["teacher"]["actions"] if a["action"] == "test"]
        if job["methods"][:prior] != ["student"] * prior or tests != [
            repair_candidates.PROGRAMS[m] for m in job["methods"][prior:]
        ]:
            raise ValueError("Script and declared interventions disagree")
        for action in job["teacher"]["actions"]:
            reply = native_answer(action, tools) + _END
            if len(tokenizer.encode(reply, add_special_tokens=False)) > budget:
                raise ValueError(f"Reply exceeds reserved space in {job['id']}")
    return dict(original.plan, jobs=jobs, parent=PINS, followup_sources=_sources())


def _check_prefix(state, entry):
    """Continue only when viable attempts disagree and one last test remains."""
    record = inputs._read(Path(state["directory"]) / "session.json", state["session_sha256"])
    panel = inputs._read(Path(entry["panel"]), entry["panel_sha256"])
    measured = collection._screen(record, panel)
    tests = record["tests"]
    if (
        len(tests) != 5
        or set(measured) != set(range(5))
        or any(t["validation"]["empty"] for t in tests)
        or len({t["patch_sha256"] for t in tests}) != 5
        or sum(all(s["passes"] for s in pair) for pair in measured.values()) < 2
        or any(collection._choice(measured, dict(test=i)) == "admitted" for i in measured)
    ):
        raise ValueError("Expected an unresolved five-test student history")


def _exclude_duplicates(proposed, review, previous):
    """Quarantine both sides of any collision, including matched partners."""
    seen = {fingerprint(row["prompt"]): None for row in previous}
    collisions = set()
    for key, rows in proposed.items():
        for row in rows:
            h = fingerprint(row["prompt"])
            if h in seen:
                collisions.add(key)
                if seen[h]:
                    collisions.add(seen[h])
            else:
                seen[h] = key
    for key in collisions:
        review[key]["status"] = "duplicate_prompt"
        proposed.pop(key)
    teaching_data._match(review, proposed)
    for key in list(proposed):
        info = review[key]
        if info["pair"] and not info.get("paired"):
            info["status"] = "unmatched_comparison"
            proposed.pop(key)


class Followup(teaching.TeachingStudy):
    def __init__(self, original, root):
        if root == PARENT or root.resolve() != root:
            raise ValueError("Expected an isolated study directory")
        # Use the same offline dispatch and receipt checks with a separate job list.
        study.Study.__init__(self, plan(original), root, None)
        self.student = self.plan["student"]
        self.patches = {}
        self.original = original
        if self.base != original.base:
            raise ValueError("Unexpected base model")
        self.state = self._prefix(PREFIX)
        _check_prefix(self.state, self.cases["train-action-router-135", "train"])

    def guard(self):
        super().guard()
        if self.plan["followup_sources"] != _sources():
            raise ValueError("Changed follow-up sources")

    def _prefix(self, name):
        if name != PREFIX:
            raise ValueError("Unexpected parent")
        return self.original._prefix(name)

    def _meta(self, job, state, *, student=False):
        meta = super()._meta(job, state, student=student)
        if state:
            meta["deadline"] = state["deadline"]
        return meta

    def resolve(self, job):
        return job

    def dispatch(self, job, directory):
        if "prefix" not in job:
            return super().dispatch(job, directory)
        # Study.attempt restores the sealed state into a private directory.
        # Avoid recording the original result as a job in this new study.
        if self._prefix(job["prefix"]) != self.state:
            raise ValueError("Changed student state")
        self.results[PREFIX] = {"snapshot": self.state}
        try:
            return super().dispatch(job, directory)
        finally:
            del self.results[PREFIX]

    def review(self):
        proposed, review = {}, {}
        for job in self.plan["jobs"]:
            key = job["id"]
            result = self.results[key]
            record = self._verified_attempt(job, result)
            entry = self.cases[job["case"], "train"]
            panel = inputs._read(Path(entry["panel"]), entry["panel_sha256"])
            select = teaching_data._correction if "prefix" in job else collection.select
            rows, status = select(job, result, record, self.model, panel)
            info = review[key] = dict(
                case=job["case"],
                scenario=job["scenario"],
                pair=job["pair"],
                methods=job["methods"],
                status=status,
                assessment=result["grade_sha256"],
                **teaching_data._evidence(record),
            )
            if not rows:
                continue
            if status == "admitted":
                info["selected"] = result["grade"]["test"]
                tests = record["tests"]
                if not result["grade"]["replayed"] or len({t["patch_sha256"] for t in tests}) != len(tests):
                    raise ValueError("Expected independently verified, distinct repairs")
            start = record["learning"]["start_turn"]
            for row in rows:
                if row["turn"] - start not in job["labels"] or row["case"] != fingerprint(entry):
                    raise ValueError("Unexpected candidate label")
            proposed[key] = rows
        previous = inputs._read(PARENT / "decisions.json", PINS["decisions"])
        _exclude_duplicates(proposed, review, previous)
        for key, rows in proposed.items():
            review[key]["candidate_turns"] = [r["turn"] for r in rows]
        return dict(
            registration_sha256=gen.sha(self.root / "registration.json"),
            study_sha256=gen.sha(self.root / "study.json"),
            parent=PINS,
            review=review,
            candidate_turns=sum(map(len, proposed.values())),
        )

    def execute(self):
        self.run()
        journal.register(self.root, self.registration)
        self.guard()
        report = self.review()
        journal.register(self.root, self.registration)
        self.guard()
        _verify_parent()
        runner._bind(self.root / "review.json", report)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = design.output("repair-followup-1")
    with study.isolated_teacher_key():
        current = Followup(parent_study(), root)
        print(json.dumps(dict(plan_sha256=fingerprint(current.plan), jobs=len(current.plan["jobs"]))))
        if args.check:
            return
        root.mkdir(mode=0o700, exist_ok=True)
        with journal.locked_output(root):
            if not (root / "registration.json").exists():
                journal.check_initial_output(root, current.plan["config"])
            if (root / "extensions.json").exists():
                raise ValueError("Unexpected extension")
            report = current.execute()
        print(json.dumps(dict(candidate_turns=report["candidate_turns"])))


if __name__ == "__main__":
    main()
