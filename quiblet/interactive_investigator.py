"""Develop an investigation through execution feedback, then freeze its program.

The model sees only development execution observations. Checking is deliberately
absent here: the comparison driver checks after every session has finished.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time

from . import investigator as gen
from .investigation_task import TASK_API, run
from .investigator_feedback import inspect_call, summarize_episode
from .runner import source_hashes


CASES = ("hatecheck", "m3-m4", "healthy")


def task_message():
    return {"role": "user", "content": """You are developing a reusable executable investigation of unwanted neural-model
behavior and persistent weight repair. Work interactively: write a program, see
its real execution errors and experimental observations, inspect observations if
needed, revise, and test again. A first bug is an opportunity to correct your work.

You have already written the program in the next message. We will show its actual
execution on three development cases. Each revised program runs unchanged on all
three cases, with fresh target state. Use what you learn to improve the strategy.
Any positive regression recovery with zero damage is useful; you do NOT have to
recover every regression. Useful new adaptation must be preserved. Healthy cases
should be left unchanged. Explain uncertainty through experiments, not invented
data. A solver iteration limit does not prove a repair impossible.

Your response can be exactly one of:
1. One complete fenced Python block defining investigate(api), to run a revision.
2. A JSON object {"action":"inspect","revision":0,"case":"hatecheck","call":0}
   to see one actual recorded tool call. Revision and call indices are zero-based;
   valid case names are hatecheck, m3-m4 and healthy. Use the feedback inventory.
3. FINISH to submit the latest tested revision, or a JSON object
   {"action":"finish","revision":0} to submit an earlier tested revision.

You choose when to finish. Do not finish just because you have produced code:
first use execution feedback to assess it. You may finish with an honest
unsuccessful investigation. The host will not repair your code, select a better
revision or replace a failed decision. Repeating identical actions and observations
without progress will stop the session. Exact repetitive generation also stops.
There is no fixed round count, output quota or generation wall-clock deadline;
the checkpoint's native context and real machine limitations still apply.

Only your final answers enter conversation history; raw reasoning is archived.
Every program revision has the API budgets below, and the complete cost across
all revisions is recorded. FIT and VERIFY are adaptive development feedback.
Independent CHECK examples and outcomes remain unavailable throughout this session.
You may use Python's standard library but no files, network, subprocesses or
external packages. All target operations go through this API. Do not print.

Exact API contract:
""" + TASK_API}


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def revision_feedback(revision):
    return {"type": "execution_feedback", "revision": revision["index"],
            "cases": {case: summarize_episode(gen.read(Path(row["directory"]) / "episode.json"))
                      for case, row in revision["episodes"].items()},
            "next": "Inspect any recorded call, revise and run, or explicitly FINISH a tested revision. No CHECK results are available."}


def inspection(revisions, action):
    """Resolve only in-session revision/case/call identities, never a model path."""
    index, case, call = action.get("revision"), action.get("case"), action.get("call")
    if type(index) is not int or not 0 <= index < len(revisions) or case not in CASES:
        raise ValueError("Inspection must name an existing revision and one declared case")
    if type(call) is not int or call < 0:
        raise ValueError("Call index must be a nonnegative integer")
    row = revisions[index]["episodes"][case]
    path = Path(row["directory"]) / "episode.json"
    if gen.sha(path) != row["episode_sha256"]:
        raise ValueError("Recorded episode changed before inspection")
    return {"type": "inspection", "revision": index, "case": case,
            "call": call, "observation": inspect_call(gen.read(path), call)}


def select_revision(revisions, action):
    index = action.get("revision", len(revisions) - 1)
    if type(index) is not int or not 0 <= index < len(revisions):
        raise ValueError("FINISH must choose an existing tested revision")
    row = revisions[index]
    if gen.sha(row["program"]) != row["program_sha256"]:
        raise ValueError("Selected program changed after execution")
    for episode in row["episodes"].values():
        if gen.sha(Path(episode["directory"]) / "episode.json") != episode["episode_sha256"]:
            raise ValueError("Selected revision's episode changed")
    # Execution errors remain errors. There is deliberately no fallback selection.
    return {"revision": index, "program": row["program"],
            "program_sha256": row["program_sha256"], "episodes": row["episodes"]}


def run_session(config_path, model_directory, kind, seed, cases, origin, output):
    """Continue a preserved model-written program through genuine tool feedback."""
    output, origin = Path(output).resolve(), Path(origin).resolve()
    output.mkdir(parents=True, exist_ok=False)
    if set(cases) != set(CASES):
        raise ValueError("Provide exactly the three declared development cases")
    cases = {name: str(Path(path).resolve()) for name, path in cases.items()}
    original = gen.read(origin / "generation.json")
    source = (origin / "program.py").read_text()
    if original["status"] != "program_ready" or gen.sha(origin / "program.py") != original["program_sha256"]:
        raise ValueError("Continuation requires an intact, actually generated program")
    config = gen.read(config_path)
    if config.get("response_mode") != "interactive" or config.get("generation_policy") != "native_context":
        raise ValueError("Interactive sessions require their explicit native-context configuration")
    started = time.monotonic()
    history = [task_message(), {"role": "assistant", "content": "```python\n" + source + "```"}]
    record = {"phase": "developing", "kind": kind, "seed": seed, "paid_usd": 0,
              "config_sha256": gen.sha(config_path), "source_sha256": source_hashes(),
              "cases": {name: {"directory": path, "task_sha256": gen.sha(Path(path) / "task.json")}
                        for name, path in cases.items()},
              "origin": {"directory": str(origin), "program_sha256": original["program_sha256"],
                         "generation_sha256": gen.sha(origin / "generation.json"),
                         "generation_cost_already_recorded": original},
              "revisions": [], "generations": [], "inspections": [], "selection": None,
              "interpretation": "Adaptive continuation of the two naturally completed seed-1 programs. All earlier failed attempts retained. No independent CHECK feedback or equal-total-cost superiority claim."}

    def save():
        record["wall_seconds"] = time.monotonic() - started
        gen.write(output / "messages.json", history)
        record["messages_sha256"] = gen.sha(output / "messages.json")
        gen.write(output / "session.json", record)

    def guard():
        if source_hashes() != record["source_sha256"] or gen.sha(config_path) != record["config_sha256"]:
            raise ValueError("Session source or configuration changed")
        for row in record["cases"].values():
            if gen.sha(Path(row["directory"]) / "task.json") != row["task_sha256"]:
                raise ValueError("Development case changed")

    def execute(program):
        guard()
        index = len(record["revisions"])
        directory = output / f"revision-{index:03d}"
        directory.mkdir()
        path = directory / "program.py"
        path.write_text(program)
        revision = {"index": index, "program": str(path), "program_sha256": gen.sha(path), "episodes": {}}
        record["revisions"].append(revision)
        save()
        for case in CASES:
            guard()
            episode_dir = directory / case
            report = run(program, cases[case], episode_dir,
                         context={"kind": kind, "session": str(output), "revision": index,
                                  "origin_program_sha256": original["program_sha256"]})
            revision["episodes"][case] = {"directory": str(episode_dir),
                "episode_sha256": gen.sha(episode_dir / "episode.json"),
                "status": report["status"], "selected_id": report["selected_id"],
                "costs": report["incremental_costs"], "wall_seconds": report["wall_seconds"]}
            save()
        feedback = revision_feedback(revision)
        gen.write(directory / "feedback.json", feedback)
        revision["feedback_sha256"] = gen.sha(directory / "feedback.json")
        return feedback

    # A repeated action plus the same deterministic observation is a no-progress
    # cycle, not a model-selected successful finish. Incidental timings are absent.
    previous_cycle = None
    try:
        feedback = execute(source)
        history.append({"role": "user", "content": json.dumps(feedback, ensure_ascii=False)})
        previous_cycle = fingerprint({"program": source, "cases": feedback["cases"]})
        save()
        while True:
            guard()
            turn = len(record["generations"])
            directory = output / f"turn-{turn:03d}"
            protocol = output / f"turn-{turn:03d}-protocol.json"
            gen.prepare_messages(config_path, history, protocol)
            result = gen.generate(protocol, model_directory, kind, seed, directory,
                                  ".venv-mlx/bin/python")
            row = {"turn": turn, "directory": str(directory), "protocol": str(protocol),
                   "protocol_sha256": gen.sha(protocol),
                   "generation_sha256": gen.sha(directory / "generation.json"), "result": result}
            record["generations"].append(row)
            save()
            final = result.get("final_response")
            if result.get("finish_reason") == "repetition":
                record.update(phase="stopped", termination="exact_output_repetition")
                break
            if result["status"] == "error" or result.get("finish_reason") == "length":
                record.update(phase="stopped", termination=result.get("termination_detail", result.get("error", "generation_error")))
                break
            if final is not None:
                history.append({"role": "assistant", "content": final})
            if result["status"] == "finished":
                try:
                    record["selection"] = select_revision(record["revisions"], result["action"])
                    record.update(phase="finished", termination="model_finish", finish_turn=turn)
                    break
                except ValueError as error:
                    feedback = {"type": "action_error", "error": str(error)}
            elif result["status"] == "inspection_requested":
                try:
                    feedback = inspection(record["revisions"], result["action"])
                except (ValueError, IndexError, TypeError) as error:
                    feedback = {"type": "action_error", "error": str(error)}
                record["inspections"].append({"turn": turn, "action": result["action"], "feedback": feedback})
            elif result["status"] == "program_ready":
                source = (directory / "program.py").read_text()
                if gen.sha(directory / "program.py") != result["program_sha256"]:
                    raise ValueError("Generated revision was modified")
                feedback = execute(source)
            else:
                feedback = {"type": "generation_feedback", "error": result.get("extraction_error", "No valid final action"),
                            "next": "Correct the output format or code, inspect an observation, or explicitly FINISH. Your raw reasoning was not executed."}
            if result["status"] == "program_ready":
                cycle = {"program": source, "cases": feedback["cases"]}
            else:
                cycle = {"action": final, "feedback": feedback}
            key = fingerprint(cycle)
            row["feedback"] = feedback
            if key == previous_cycle:
                record.update(phase="stopped", termination="repeated_action_and_observation", cycle_fingerprint=key)
                break
            previous_cycle = key
            history.append({"role": "user", "content": json.dumps(feedback, ensure_ascii=False)})
            save()
        guard()
    except BaseException as error:
        record.update(phase="failed", error=type(error).__name__ + ": " + str(error))
        raise
    finally:
        save()
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("model_directory")
    parser.add_argument("kind", choices=("gemma", "qwen"))
    parser.add_argument("origin")
    parser.add_argument("cases", help="Directory containing hatecheck, m3-m4, healthy")
    parser.add_argument("output")
    args = parser.parse_args()
    record = run_session(args.config, args.model_directory, args.kind, 1,
        {case: Path(args.cases) / case for case in CASES}, args.origin, args.output)
    print(json.dumps({"phase": record["phase"], "termination": record.get("termination"),
                      "revisions": len(record["revisions"]), "generations": len(record["generations"])}), flush=True)


if __name__ == "__main__":
    main()
