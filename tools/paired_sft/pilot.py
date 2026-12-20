"""One offline paired study from the reviewed December collection."""

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

from quiblet.cases import digest, publish_json, read_json, verified_bytes
from quiblet.learning import cases, journal, plan, study
from quiblet.supervision import fingerprint
from quiblet.team_investigator import ROOT
from tools import collect_diverse, collection_history
from tools.paired_sft import checkpoint, evaluation, examples, prepare

COLLECTION = ROOT / "artifacts/diversity-20261220/collection"
INPUTS = COLLECTION.parent / "review/paired"
SNAPSHOT = collection_history.SNAPSHOT
OUTPUT = COLLECTION.parent / "supervised"
MANIFEST = "82b3ef6e1b94e87de400bad14ed0e1951849183cbe7af2b24e75edb906f44ad9"
# Pin the reviewed execution code separately from the historical collection.
RELEASE = Path(__file__).with_name("release.sha256")


def _runtime():
    """Both local interpreters must match the versions reviewed with the collection."""
    versions = {}
    for python, lock in ((sys.executable, "requirements.lock"), (study.MLX, "requirements-mlx.lock")):
        required = dict(line.split("==") for line in (ROOT / lock).read_text().splitlines() if line)
        result = subprocess.check_output(
            [
                python,
                "-B",
                "-c",
                "import importlib.metadata as m,json,sys; print(json.dumps({k:m.version(k) for k in sys.argv[1:]}))",
                *required,
            ],
            cwd=ROOT,
            text=True,
        )
        actual = json.loads(result)
        if actual != required:
            changes = [k for k, v in required.items() if actual.get(k) != v]
            raise ValueError(f"{python} differs from {lock} at {changes}")
        versions[lock] = fingerprint(actual)
        if python == study.MLX:
            versions["worker"] = {name: actual[name] for name in ("mlx", "mlx-metal", "mlx-lm")}
    return versions


def _sources():
    # The original study guard already covers quiblet/. The cross-study adapter
    # lives outside that historical source set and must be pinned as well.
    return dict(
        collection=fingerprint(collect_diverse.sources()),
        paired={p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
    )


def _jobs(manifest):
    common = dict(kind="evaluate", case=evaluation.CASE_ID, seed=evaluation.SEED)
    return [
        dict(common, id="frozen", policies=["base"]),
        *[
            dict(kind="sft", id=arm, policy="base", prepared_sha256=manifest["arms"][arm]["job_sha256"])
            for arm in prepare.ARMS
        ],
        dict(common, id="compare", policies=["base", *prepare.ARMS], baseline="frozen"),
    ]


def _inputs(manifest):
    return {
        arm: json.loads(verified_bytes(INPUTS / arm / "job.json", manifest["arms"][arm]["job_sha256"]))
        for arm in prepare.ARMS
    }


def preflight():
    """Rebuild the signed-off inputs, then independently check the actual teacher records."""
    sources = _sources()
    if RELEASE.is_symlink() or RELEASE.read_bytes() != (fingerprint(sources) + "\n").encode("ascii"):
        raise ValueError("Execution sources differ from the reviewed pilot release")
    versions = _runtime()
    manifest = json.loads(verified_bytes(INPUTS / "manifest.json", MANIFEST))
    jobs = _inputs(manifest)
    selected = COLLECTION / "selected"
    queue = _jobs(manifest)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        prepare.reproduce(COLLECTION, folder / "inputs", manifest, SNAPSHOT)
        # Use the normal plan resolver for the complete registry, sampler, clock
        # and development assignment. Only the two cross-study jobs are special.
        spec = dict(
            version=1,
            config=str(ROOT / "configs/investigator_bonsai_from_scratch.json"),
            model=jobs["clean"]["model"],
            cases=str(selected / "registry.json"),
            wall_seconds=7200,
            max_turns=12,
            jobs=queue[:1],
        )
        publish_json(folder / "plan.json", spec)
        resolved = plan.resolve(folder / "plan.json")
    for job in jobs.values():
        expected = prepare.worker_job(resolved, manifest["base"], job["items"])
        if fingerprint(job) != fingerprint(expected):
            raise ValueError("Prepared worker and pilot settings disagree")
    choices = examples.verify_examples(selected, jobs)
    if len(choices) != 11 or len({c["case"] for c in choices.values()}) != 11:
        raise ValueError("Expected the eleven reviewed two-test choices")
    (development,) = (c for c in resolved["cases"]["cases"] if c["split"] == "development")
    controls = evaluation.verified_controls(development)
    if cases.require_screen_qualification(development) != controls["qualification_sha256"]:
        raise ValueError("Gemma qualification changed since the control measurements")
    if _sources() != sources:
        raise ValueError("Source changed during preflight")
    contract = dict(manifest=MANIFEST, sources=sources, versions=versions, controls=controls, choices=choices)
    resolved.update(jobs=queue, paired=contract)
    return resolved, manifest, jobs


def _verify_loss(path, update, result, choices):
    report = read_json(path)
    metrics = ("before", "after", "seconds")
    if (
        path.is_symlink()
        or not isinstance(report, dict)
        or set(report) != {"checkpoint_sha256", "mlx_peak_bytes", "choice_log_odds", *metrics}
        or report["checkpoint_sha256"] != digest(update / "checkpoint.json")
        or report["before"] != result["history"][0]["objective"]
        or any(
            type(report[k]) not in (int, float) or not math.isfinite(report[k]) or report[k] < 0
            for k in metrics
        )
        or type(report["mlx_peak_bytes"]) is not int
        or report["mlx_peak_bytes"] <= 0
    ):
        raise ValueError("Reloaded adapter scoring disagrees with the update")
    odds = report["choice_log_odds"]
    if (
        not isinstance(odds, dict)
        or set(odds) != {c["case"] for c in choices.values()}
        or any(
            not isinstance(row, dict)
            or set(row) != {"before", "after"}
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in row.values())
            for row in odds.values()
        )
    ):
        raise ValueError("Incomplete training choice diagnostics")
    return report


class PairedStudy(study.Study):
    """Reuse the ordinary local controller and its journal, budgets, grading and stop handling."""

    def __init__(self, spec, root, manifest, inputs):
        super().__init__(spec, root, None)
        if (
            self.base != manifest["base"]
            or self.plan["jobs"] != _jobs(manifest)
            or self.plan["paired"]["manifest"] != MANIFEST
        ):
            raise ValueError("Unexpected paired study")
        self.manifest = manifest
        self.inputs = inputs
        self.choices = spec["paired"]["choices"]
        self.checked = set()

    def guard(self):
        super().guard()
        if self.plan["paired"]["sources"] != _sources():
            raise ValueError("Paired study source changed")
        # Study.run reuses committed results without calling dispatch on resume.
        # Check each recovered dependency before the next job can run.
        if "frozen" in self.results and "frozen" not in self.checked:
            evaluation.verify_frozen(self.root, self.plan, self.results)
            self.checked.add("frozen")
        for arm in prepare.ARMS:
            if arm in self.results and arm not in self.checked:
                self._accept(arm, self.results[arm])
                self.checked.add(arm)

    def _accept(self, arm, result):
        folder = self.root / "jobs" / arm
        update = folder / "update"
        checkpoint.verify_update(update, self.inputs[arm], result)
        loss = _verify_loss(folder / "loss.json", update, result, self.choices)
        if (
            result["versions"] != self.plan["paired"]["versions"]["worker"]
            or loss != result["fit"]
            or result["prepared_sha256"] != self.manifest["arms"][arm]["job_sha256"]
        ):
            raise ValueError("Changed supervised input or loss report")

    def dispatch(self, job, directory):
        if job["kind"] == "evaluate":
            if job["id"] == "compare":
                checkpoint.verify_pair(self.results["clean"], self.results["correction"])
            return super().dispatch(job, directory)
        arm = job["id"]
        if job["kind"] != "sft" or arm not in prepare.ARMS or job["policy"] != "base":
            raise ValueError("Only the reviewed independent supervised updates are supported")
        data = self.inputs[arm]
        update = directory / "update"
        result = self.update(
            directory, "sft", self.results["base"], data["items"], prepared_sha256=job["prepared_sha256"]
        )
        checkpoint.verify_update(update, data, result)
        loss = directory / "loss.json"
        study.run_worker(
            self.control, loss, "tools.paired_sft.measure", update, loss, json.dumps(self.choices)
        )
        result["fit"] = _verify_loss(loss, update, result, self.choices)
        self.guard()
        return result

    def execute(self):
        results = self.run()
        # A long evaluation may separate the initial checks from publication.
        for arm in prepare.ARMS:
            self._accept(arm, results[arm])
        checkpoint.verify_pair(results["clean"], results["correction"])
        report = evaluation.verify_evaluation(self.root, self.plan, results)
        report["controls"] = self.plan["paired"]["controls"]
        report["study_sha256"] = digest(self.root / "study.json")
        report["training"] = {
            arm: {
                k: results[arm][k]
                for k in (
                    "prepared_sha256",
                    "policy",
                    "history",
                    "fit",
                    "preparation_seconds",
                    "worker_seconds",
                    "elapsed_seconds",
                    "mlx_peak_bytes",
                )
            }
            for arm in prepare.ARMS
        }
        path = self.root / "report.json"
        if not path.exists():
            publish_json(path, report)
        if fingerprint(read_json(path)) != fingerprint(report):
            raise ValueError("Report differs from the verified study")
        return report


def run():
    """Launch or resume the fixed local queue. No teacher credentials reach workers."""
    with study.isolated_teacher_key():
        if OUTPUT.is_symlink() or OUTPUT.resolve() != OUTPUT:
            raise ValueError("Pilot output must be an independent directory")
        OUTPUT.mkdir(mode=0o700, exist_ok=True)
        with journal.locked_output(OUTPUT):
            if (OUTPUT / "extensions.json").exists():
                raise ValueError("The paired study has a fixed queue")
            spec, manifest, jobs = preflight()
            return PairedStudy(spec, OUTPUT, manifest, jobs).execute()
