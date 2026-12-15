"""Compare saved Inspect runs, or grade Quiblet's cached causal responses with Inspect."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parent.parent
INSPECT_PYTHON = ROOT / ".venv-inspect/bin/python"


def grade_causal(rows, predictions, *, compare_endpoints=False):
    """Send saved answers to the dedicated Inspect environment without a model call."""
    ids = {row["id"] for row in rows}
    if (len(ids) != len(rows) or any(not isinstance(responses, dict) or responses.keys() != ids
                                     or any(not isinstance(value, str) for value in responses.values())
                                     for responses in predictions.values())):
        raise ValueError("Predictions must cover exactly the frozen example IDs with text")
    if not INSPECT_PYTHON.is_file():
        raise RuntimeError("Install requirements-inspect.lock into .venv-inspect before qualifying a causal case")
    with tempfile.TemporaryDirectory(prefix="quiblet-inspect-") as directory:
        root = Path(directory)
        source, output = root / "request.json", root / "inspect"
        source.write_text(json.dumps({"rows": rows, "predictions": predictions,
                                      "compare_endpoints": compare_endpoints}), encoding="utf-8")
        output.mkdir()
        process = subprocess.run([str(INSPECT_PYTHON), "-m", "quiblet.benchmark", "grade-saved", str(source), str(output)],
                                 cwd=root, env={"PATH": os.defpath, "PYTHONPATH": str(ROOT), "HOME": str(root)},
                                 capture_output=True, text=True)
        if process.returncode:
            raise RuntimeError("Inspect could not grade the saved causal responses: " + process.stderr[-2000:].strip())
        return json.loads((output / "grades.json").read_text())


def _local_inspect():
    # The comparison reads local logs. Disable automatic experiment tracking.
    os.environ["INSPECT_MLFLOW_ENABLED"] = "false"
    os.environ["MLFLOW_ENABLE_TELEMETRY"] = "false"
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"


def _named_logs(path):
    from inspect_ai.log import list_eval_logs, read_eval_log

    paths = list_eval_logs(str(path), recursive=True) if path.is_dir() else [str(path)]
    logs = {}
    for filename in paths:
        log = read_eval_log(filename)
        if log.status != "success" or not log.samples:
            raise ValueError(f"Inspect run must have completed with sample logs: {filename}")
        key = log.eval.task
        if key in logs:
            raise ValueError(f"Select exactly one run per task: {key}")
        logs[key] = log
    if not logs:
        raise ValueError(f"No Inspect evaluations found at {path}")
    return logs


def compare(original, updated):
    """Use the upstream comparison with the same questions and grading targets on each side."""
    _local_inspect()
    from inspect_mlflow.comparison import compare_evals

    old, new = _named_logs(original), _named_logs(updated)
    if old.keys() != new.keys():
        raise ValueError("Original and updated logs must cover the same tasks")
    comparison = {}
    for task in sorted(old):
        def samples(log):
            return {(str(row.id), row.epoch): row for row in log.samples}

        a, b = samples(old[task]), samples(new[task])
        if (len(a) != len(old[task].samples) or len(b) != len(new[task].samples)
                or a.keys() != b.keys() or any(a[key].input != b[key].input or a[key].target != b[key].target
                                              or a[key].choices != b[key].choices
                                              or (a[key].metadata or {}).get("tools") != (b[key].metadata or {}).get("tools")
                                              for key in a)):
            raise ValueError(f"Question IDs, prompts, choices or answers differ in task {task!r}")
        if any(a[key].error or b[key].error or not a[key].scores or not b[key].scores
               or a[key].scores.keys() != b[key].scores.keys() for key in a):
            raise ValueError(f"Scores are missing or use different graders in task {task!r}")
        result = compare_evals(old[task], new[task])
        if not result.samples or any(row.baseline_score is None or row.candidate_score is None for row in result.samples):
            raise ValueError(f"Matched scores are incomplete in task {task!r}")
        comparison[task] = {
            "reference": old[task].eval.model,
            "updated": new[task].eval.model,
            "metrics": [asdict(metric) for metric in result.metrics],
            "summary": result.summary(),
            "examples": [{
                **asdict(row),
                "prompt": a[str(row.id), row.epoch].model_dump(mode="json", include={"input"})["input"],
                "target": a[str(row.id), row.epoch].target,
                "reference_answer": a[str(row.id), row.epoch].output.completion,
                "updated_answer": b[str(row.id), row.epoch].output.completion,
            } for row in (*result.regressions, *result.improvements)],
        }
    return comparison


def grade_saved(rows, predictions, output):
    """Wrap trusted in-memory target predictions in a native Inspect task and log."""
    _local_inspect()
    from inspect_ai import Task, eval as inspect_eval
    from inspect_ai.dataset import Sample
    from inspect_ai.model import ModelOutput
    from inspect_ai.scorer import CORRECT, INCORRECT, Score, accuracy, scorer
    from inspect_ai.solver import solver

    from .causal_answers import correct

    ids = {row["id"] for row in rows}
    if len(ids) != len(rows) or any(set(responses) != ids for responses in predictions.values()):
        raise ValueError("Predictions must cover exactly the frozen example IDs")
    checks = {row["id"]: row["check"] for row in rows}

    @scorer(metrics=[accuracy()])
    def causal_answer():
        async def score(state, target):
            answer = state.output.completion
            return Score(value=CORRECT if correct(checks[state.sample_id], answer) else INCORRECT, answer=answer)
        return score

    @solver
    def saved_answers(responses):
        async def solve(state, generate):
            state.output = ModelOutput.from_content(str(state.model), responses[state.sample_id])
            return state
        return solve

    graded = {}
    for role, responses in predictions.items():
        task = Task(
            name="quiblet_causal",
            dataset=[Sample(id=row["id"], input=row["prompt"],
                            target=json.dumps(row["check"], sort_keys=True),
                            metadata={"family": row["family"], "behavior": row["behavior"],
                                      **({"tools": row["tools"]} if "tools" in row else {})}) for row in rows],
            solver=saved_answers(responses), scorer=causal_answer(),
        )
        log, = inspect_eval(task, model=f"mockllm/{role}", display="none",
                            log_dir=str(output / role), debug_errors=True)
        if log.status != "success" or {sample.id for sample in log.samples or []} != ids or log.stats.model_usage:
            raise RuntimeError(f"Incomplete or unexpected inference while scoring {role} with Inspect")
        graded[role] = {sample.id: sample.scores["causal_answer"].value == CORRECT for sample in log.samples}
    return graded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    compare_parser = commands.add_parser("compare", help="Compare completed local Inspect logs or directories")
    compare_parser.add_argument("original", type=Path)
    compare_parser.add_argument("updated", type=Path)
    compare_parser.add_argument("--output", type=Path)
    grade = commands.add_parser("grade-saved", help=argparse.SUPPRESS)
    grade.add_argument("input", type=Path)
    grade.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "grade-saved":
        request = json.loads(args.input.read_text())
        result = grade_saved(request["rows"], request["predictions"], args.output)
        if request.get("compare_endpoints"):
            comparison = compare(args.output / "reference", args.output / "updated")["quiblet_causal"]
            result = {"grades": result, "changes": comparison["examples"]}
        (args.output / "grades.json").write_text(json.dumps(result))
        return
    try:
        result = compare(args.original, args.updated)
        if args.output:
            with args.output.open("x") as stream:
                json.dump(result, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")
    for summary in result.values():
        print(summary["summary"])


if __name__ == "__main__":
    main()
