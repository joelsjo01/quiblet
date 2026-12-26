"""Collect isolated training-only candidate lessons without updating any checkpoint."""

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
from tools import precision_edits, repair_followup, teaching, teaching_data, teaching_queue
from tools.edit_study import collection, design, inputs, runner

FIRST = design.output("repair-followup-1")
PINS = {
    "registration": "49a0d392ada67d4f46e561edec010dd18261ddb3701c3bb5eda399a51b6663f0",
    "study": "ab21c48b8ef666136b5a4bdd98c8aacaca4f09d8942056f5b34517110804c2ab",
    "review": "3e5fdafbc08f9bfbace36212c31fd1cfc5dfa4db1cda6c258692905e7b9cc13b",
}


def history_key(info, turn):
    """Ignore incidental differences in clocks and tool artifact IDs."""
    history = info["history"]
    if not 0 <= turn <= len(history):
        raise ValueError("Invalid decision index")
    return info["case"], tuple(history[:turn])


def previous():
    repair_followup._verify_parent()
    for name, digest in PINS.items():
        path = FIRST / f"{name}.json"
        if path.is_symlink() or gen.sha(path) != digest:
            raise ValueError(f"Changed follow-up at {path}")
    original = gen.read(repair_followup.PARENT / "mixture.json")["review"]
    extra = gen.read(FIRST / "review.json")["review"]
    return {
        history_key(x, t)
        for x in [*original.values(), *extra.values()]
        for t in x.get("turns", x.get("candidate_turns", []))
    }


def lesson(case, name, code, opening=(), *, origin=None):
    """Only the repair is new when replaying a previous opening."""
    first = len(opening)
    actions = [*opening, dict(action="test", code=code), dict(action="finish", test=0), dict(action="stop")]
    labels = [first] if origin else [first, first + 1]
    return dict(
        case=case,
        kind="teach",
        methods=[name],
        scenario="early" if origin else "open" if not first else "alternative",
        teacher=dict(provider="scripted", actions=actions),
        origin=origin,
        pair=None,
        initial_error=None,
        labels=labels,
        exclude=[i for i in range(len(actions)) if i not in labels],
    )


def precision_jobs():
    return [
        lesson("train-evidence-judge-360", "calibrated_start", precision_edits.CALIBRATED_START),
        lesson("train-search-query-gen-360", "projection", precision_edits.PROJECTION),
    ]


def _sources(paths):
    return {**repair_followup._sources(), **{str(p.relative_to(ROOT)): gen.sha(p) for p in paths}}


def _plan(original, proposals, paths, tag, seed):
    jobs = [dict(j, id=f"{tag}-{i:03}", seed=seed + i) for i, j in enumerate(proposals)]
    cfg = original.plan["config"]
    teaching_queue.validate(jobs, cfg)
    tok = tokenizer_for(original.model)
    tools = team_tools(config=cfg)
    budget = (
        min(16384, cfg["device_context_tokens"], cfg["quantized_kv_start"]) - cfg["team"]["max_prompt_tokens"]
    )
    seen = previous()
    for job in jobs:
        actions = job["teacher"]["actions"]
        if (
            (job["case"], "train") not in original.cases
            or job["kind"] != "teach"
            or job["teacher"]["provider"] != "scripted"
        ):
            raise ValueError("Only scripted training examples are permitted")
        history = []
        for i, action in enumerate(actions):
            if i in job["labels"]:
                key = (job["case"], tuple(history))
                if key in seen:
                    raise ValueError(f"Repeated history at {job['id']} turn {i}")
                seen.add(key)
            if action["action"] in ("python", "test"):
                compile(action["code"], "<lesson>", "exec")
            answer = native_answer(action, tools) + _END
            if len(tok.encode(answer, add_special_tokens=False)) > budget:
                raise ValueError(f"Reply exceeds reserved space in {job['id']}")
            history.append(fingerprint([action]))
    return dict(
        original.plan,
        jobs=jobs,
        parent=repair_followup.PINS,
        first_followup=PINS,
        trial_sources=_sources(paths),
    )


class Trials(teaching.TeachingStudy):
    def __init__(self, spec, root):
        # TeachingStudy's constructor accepts only the original curriculum.
        # Retain its dispatch and audit with a separately registered queue.
        study.Study.__init__(self, spec, root, None)
        if self.base != spec["base"] or root.resolve() != root or root in (repair_followup.PARENT, FIRST):
            raise ValueError("Expected the frozen investigator and isolated trial directory")
        self.student = spec["student"]
        self.patches = {}
        self.paths = [ROOT / key for key in spec["trial_sources"]]

    def guard(self):
        super().guard()
        if self.plan["trial_sources"] != _sources(self.paths):
            raise ValueError("Trial sources changed")

    def review(self):
        seen, report = previous(), {}
        for job in self.plan["jobs"]:
            key, case = job["id"], job["case"]
            result = self.results[key]
            record = self._verified_attempt(job, result)
            entry = self.cases[case, "train"]
            panel = inputs._read(Path(entry["panel"]), entry["panel_sha256"])
            rows, status = collection.select(job, result, record, self.model, panel)
            info = report[key] = dict(
                case=case,
                methods=job["methods"],
                scenario=job["scenario"],
                origin=job["origin"],
                pair=None,
                status=status,
                assessment=result["grade_sha256"],
                **teaching_data._evidence(record),
            )
            if not rows:
                continue
            if (
                status != "admitted"
                or [r["turn"] for r in rows] != job["labels"]
                or not result["grade"]["replayed"]
            ):
                raise ValueError("Unexpected lesson or missing replay")
            info.update(selected=result["grade"]["test"], candidate_turns=job["labels"])
            for row in rows:
                identity = history_key(info, row["turn"])
                if row["case"] != fingerprint(entry) or identity in seen:
                    raise ValueError("Wrong case or duplicate lesson")
                seen.add(identity)
        return dict(
            registration_sha256=gen.sha(self.root / "registration.json"),
            study_sha256=gen.sha(self.root / "study.json"),
            candidate_turns=sum(len(x.get("candidate_turns", [])) for x in report.values()),
            review=report,
        )

    def execute(self):
        self.run()
        report = self.review()
        journal.register(self.root, self.registration)
        self.guard()
        previous()
        runner._bind(self.root / "review.json", report)
        return report


def collect(tag, seed, propose, sources):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = design.output(f"repair-{tag}-1")
    paths = [Path(__file__), *map(Path, sources)]
    with study.isolated_teacher_key():
        before = _sources(paths)
        original = repair_followup.parent_study()
        spec = _plan(original, propose(original), paths, tag, seed)
        if spec["trial_sources"] != before:
            raise ValueError("Changed source during preflight")
        current = Trials(spec, root)
        print(json.dumps(dict(plan_sha256=fingerprint(spec), jobs=len(spec["jobs"]))), flush=True)
        if args.check:
            return
        root.mkdir(mode=0o700, exist_ok=True)
        with journal.locked_output(root):
            if not (root / "registration.json").exists():
                journal.check_initial_output(root, spec["config"])
            if (root / "extensions.json").exists():
                raise ValueError("Unexpected extension")
            report = current.execute()
        print(json.dumps(dict(candidate_turns=report["candidate_turns"])))


if __name__ == "__main__":
    collect("precision", 5101, lambda _: precision_jobs(), [precision_edits.__file__])
