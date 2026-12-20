"""Launch a solo Bonsai investigation and independently check its selected repair."""

import argparse
import fcntl
import importlib
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path

from . import investigator as gen, research_evaluation as evaluation, team_investigator as team
from .causal_case import case_paths, qualify_case
from .supervision import ControlledInterrupt, ExecutionControl

ROOT = Path(__file__).resolve().parents[1]
COLD_CONFIG = ROOT / "configs/investigator_bonsai_from_scratch.json"
COLD_MODEL = gen.BONSAI_DIRECTORY


@contextmanager
def exclusive_run():
    """Prevent accidentally starting two memory-intensive overnight jobs."""
    path = ROOT / "artifacts/.overnight.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another overnight job is already running") from None
        yield


def read_session(directory):
    try:
        return gen.read(Path(directory) / "session.json")
    except FileNotFoundError:
        return None


def describe_session(record):
    if record is None:
        return "Preparing the investigation"
    pending = record.get("pending") or {}
    return (
        f"{record.get('phase', 'unknown')}, {pending.get('operation', 'between turns')}. "
        f"{len(record.get('turns', []))} turns, {len(record.get('commands', []))} executions, "
        f"{len(record.get('tests', []))} strategy tests."
    )


class Progress:
    def __init__(self, directory, interval=60):
        self.directory, self.interval = directory, interval
        self.session = directory / "session"
        self.phase = "investigation"
        self.stop_requested = False
        self.done = threading.Event()
        self.lock = threading.Lock()
        self.log = (directory / "run.log").open("x", buffering=1)
        self.thread = threading.Thread(target=self.watch, name="overnight-progress", daemon=True)

    def say(self, message):
        line = f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] {message}\n"
        with self.lock:
            self.log.write(line)
            try:
                sys.stdout.write(line)
                sys.stdout.flush()
            except (BrokenPipeError, OSError):
                # A detached terminal must not destroy the recorded investigation.
                pass

    def request_stop(self):
        self.stop_requested = True
        path = self.directory / "EVALUATION_STOP" if self.phase == "checking" else self.session / "STOP"
        if path.parent.is_dir():
            try:
                with path.open("x") as stream:
                    stream.write(f"User interrupted the overnight launcher. Stop {self.phase}.\n")
            except FileExistsError:
                pass

    def watch(self):
        next_report = time.monotonic() + self.interval
        while not self.done.wait(min(1, self.interval)):
            if self.stop_requested:
                self.request_stop()
            if time.monotonic() < next_report:
                continue
            next_report = time.monotonic() + self.interval
            try:
                self.say(
                    describe_session(read_session(self.session))
                    if self.phase == "investigation"
                    else "Independent audit, checking and replay are running"
                )
            except (OSError, ValueError) as error:
                self.say(f"Progress read unavailable: {error}")

    def close(self):
        self.done.set()
        if self.thread.ident is not None:
            self.thread.join()
        self.log.close()


@contextmanager
def stop_on_signal(progress):
    """First interrupt uses the existing controller's child-process cancellation."""
    previous = {}

    def handle(signum, frame):
        if progress.stop_requested:
            raise KeyboardInterrupt("Overnight launcher interrupted")
        progress.request_stop()

    try:
        for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            previous[signum] = signal.signal(signum, handle)
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def preflight(config, model, cases, *, qualify_new=False):
    settings = gen.read(config)
    team.validate_config(settings)
    from .workspace_terminal import executable_paths

    importlib.import_module("quiblet.web_packages")
    if not executable_paths():
        raise ValueError("No local pipeline utilities are available")
    seconds = settings.get("overnight", {}).get("evaluation_wall_seconds")
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Declare a positive evaluation_wall_seconds in the investigator config")
    for name in (".venv", ".venv-mlx", ".venv-inspect"):
        interpreter = ROOT / name / "bin/python"
        if not interpreter.is_file() or not os.access(interpreter, os.X_OK):
            raise ValueError(f"Required Python environment is missing: {interpreter}")
    gen.verify_model(model, settings["models"]["qwen"])
    for name in evaluation.ordered_cases(cases):
        manifest = Path(cases[name]) / "private.json"
        if not manifest.is_file():
            raise ValueError(f"Prepare the investigation cases first. Missing {manifest}")
        if qualify_new and not manifest.with_name("qualification-result.json").exists():
            result = qualify_case(manifest)["result"]
            if result["status"] != "pass":
                raise ValueError(
                    f"{name} qualification {result['status']}. See {manifest.with_name('qualification-result.json')}"
                )
    identities = {name: evaluation._case_identity(path) for name, path in cases.items()}
    evaluation._case_contract(identities)
    return settings, identities


def summary_text(result):
    session = result.get("investigation") or {}
    checked = result.get("evaluation") or {}
    lines = [
        "Quiblet overnight investigation",
        f"Launcher: {result['phase']}",
        f"Investigation: {session.get('phase', 'not started')}",
        f"End reason: {session.get('termination') or session.get('error') or 'not recorded'}",
        f"Independent evaluation: {checked.get('phase', 'not completed')}",
        f"Declared limits: {result['investigation_wall_limit_seconds'] / 3600:g} hours investigating; "
        f"{result['evaluation_wall_limit_seconds'] / 3600:g} hours independently checking afterwards",
        f"Elapsed: {result['wall_seconds'] / 3600:.2f} hours",
        "",
    ]
    for name, outcome in checked.get("outcomes", {}).items():
        lines.append(
            f"{name}: selection={outcome.get('selection_status')}, "
            f"check={outcome.get('check_status')}, replay={outcome.get('replay_status')}"
        )
        if "score" in outcome:
            lines.append("  Independent score: " + json.dumps(outcome["score"], sort_keys=True))
    for error in result.get("errors", []):
        lines.append(f"ERROR ({error['stage']}): {error['error']}")
    lines.extend(
        [
            "",
            "A stopped or unsubmitted attempt is not a verified repair.",
            "These are exposed development cases; no generalization or RL improvement is established.",
            f"Full evidence: {result['output']}",
            "",
        ]
    )
    return "\n".join(lines)


def check(config, model, cases_root):
    """Render the real first prompt and compare tokenizers without starting the investigator."""
    config, model, cases_root = (Path(p).resolve() for p in (config, model, cases_root))
    cases = case_paths(cases_root)
    primary = cases[evaluation.ordered_cases(cases)[0]]
    with exclusive_run():
        settings, _ = preflight(config, model, cases)
        tokens = {}
        with tempfile.TemporaryDirectory(prefix="quiblet-first-turn-") as tmp:
            preview = team.Team(config, model, primary, Path(tmp) / "preview")
            try:
                messages, receipt = preview.context("lead")
                if any(preview.workspace.iterdir()) or any(
                    preview.record[key]
                    for key in (
                        "generations",
                        "commands",
                        "tests",
                        "interruptions",
                        "research",
                        "turns",
                        "memories",
                    )
                ):
                    raise ValueError("Initial workspace contains inherited work")
                tokens["lead"] = receipt["projected_prompt_tokens"]
                schemas = preview.active_tools("lead")
                tools_checked = [tool["function"]["name"] for tool in schemas]
                protocol = {
                    "messages": messages,
                    "config": settings,
                    "tools": schemas,
                    "tools_sha256": team.fingerprint(schemas),
                }
                worker = subprocess.run(
                    [preview.inference_interpreter, "-m", "quiblet.bonsai", "--check-tokenizer", str(model)],
                    cwd=ROOT,
                    input=json.dumps(protocol),
                    text=True,
                    stdout=subprocess.PIPE,
                    check=True,
                )
                if worker.stdout.strip() != receipt["prompt_tokens_sha256"]:
                    raise ValueError("The investigator and controller tokenizers disagree on the first turn")
            finally:
                preview.lock.close()
        return {
            "phase": "ready",
            "model": str(model),
            "role_prompt_tokens": tokens,
            "tools": tools_checked,
            "public_cases_verified": len(cases),
            "tokenizer_check": "Controller and MLX worker agree with the publisher tokenizer on the full first turn",
            "investigation_wall_limit_seconds": settings["supervision"]["wall_seconds"],
            "evaluation_wall_limit_seconds": settings["overnight"]["evaluation_wall_seconds"],
            "scope": "Verified local model files, clean cases and the actual empty first turn. No generation or target experiment.",
        }


def run(config, model, cases_root, output=None, *, seed=1, progress_interval=60):
    if (
        type(progress_interval) not in (int, float)
        or not math.isfinite(progress_interval)
        or progress_interval <= 0
    ):
        raise ValueError("Progress interval must be positive and finite")
    config, model, cases_root = (Path(p).resolve() for p in (config, model, cases_root))
    cases = case_paths(cases_root)
    primary = cases[evaluation.ordered_cases(cases)[0]]
    started = time.monotonic()
    with exclusive_run(), ExitStack() as cleanup:
        settings, identities = preflight(config, model, cases, qualify_new=True)
        if output is None:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
            output = ROOT / "artifacts" / f"bonsai-{stamp}-{uuid.uuid4().hex[:8]}"
        output = Path(output).resolve()
        output.mkdir(parents=True, exist_ok=False)
        gen.write(output / "config.json", settings)
        gen.write(output / "cases.json", cases)
        result = {
            "version": 1,
            "phase": "running",
            "output": str(output),
            "seed": seed,
            "config_source": str(config),
            "config_source_sha256": gen.sha(config),
            "effective_config_sha256": gen.sha(output / "config.json"),
            "model": str(model),
            "case_identities": identities,
            "investigation_wall_limit_seconds": settings["supervision"]["wall_seconds"],
            "evaluation_wall_limit_seconds": settings["overnight"]["evaluation_wall_seconds"],
            "paid_usd": 0,
            "errors": [],
        }
        gen.write(output / "run.json", result)
        progress = Progress(output, progress_interval)
        cleanup.callback(progress.close)
        progress.thread.start()
        progress.say(f"Evidence and progress log: {output}")
        progress.say(
            f"One local investigation, up to {settings['supervision']['wall_seconds'] / 3600:g} hours, "
            f"followed by up to {settings['overnight']['evaluation_wall_seconds'] / 3600:g} hours of "
            "independent checking. No automatic restart or training."
        )
        progress.say(f"To stop: create {output / 'session/STOP'} or press Ctrl-C once.")
        try:
            with stop_on_signal(progress):
                try:
                    team.run_team(output / "config.json", model, primary, output / "session", seed=seed)
                except (Exception, KeyboardInterrupt) as error:
                    result["errors"].append(
                        {"stage": "investigation", "error": type(error).__name__ + ": " + str(error)}
                    )
                    progress.say("Investigation error; retaining all work and attempting independent audit.")
                    with (output / "investigation-error.txt").open("x") as stream:
                        traceback.print_exc(file=stream)
                record = read_session(output / "session")
                if record is None:
                    raise ValueError("Investigation produced no session receipt")
                result["investigation"] = {
                    key: record.get(key) for key in ("phase", "termination", "error", "selection")
                }
                result["investigation"]["counts"] = {
                    key: len(record.get(key, [])) for key in ("turns", "commands", "research", "tests")
                }
                if record.get("phase") == "paused":
                    result["phase"] = "paused"
                    progress.say("Paused checkpoint preserved. No checking or automatic resumption.")
                else:
                    progress.phase = "checking"
                    # Preserve cancellation across the handoff, even if the
                    # investigator finished just before it saw the request.
                    if progress.stop_requested or (progress.session / "STOP").exists():
                        progress.request_stop()
                    control = ExecutionControl(
                        stop_path=output / "EVALUATION_STOP",
                        deadline_unix_seconds=time.time() + settings["overnight"]["evaluation_wall_seconds"],
                    )
                    result["evaluation_control"] = control.describe()
                    gen.write(output / "run.json", result)
                    progress.say(
                        "Investigation ended. Auditing the saved session and checking/replaying its exact selection."
                    )
                    progress.say(
                        f"To stop checking: create {output / 'EVALUATION_STOP'} or press Ctrl-C once."
                    )
                    try:
                        if event := control.poll():
                            raise ControlledInterrupt(event)
                        if {
                            name: evaluation._case_identity(path) for name, path in cases.items()
                        } != identities:
                            raise ValueError("Declared development cases changed during investigation")
                        checked = evaluation.complete(
                            output / "session", cases, output / "evaluation", control=control
                        )
                        result["evaluation"] = {key: checked[key] for key in ("phase", "outcomes", "costs")}
                    except (Exception, KeyboardInterrupt) as error:
                        result["evaluation"] = {
                            "phase": "interrupted"
                            if isinstance(error, (ControlledInterrupt, KeyboardInterrupt))
                            else "failed"
                        }
                        if isinstance(error, ControlledInterrupt):
                            result["evaluation"]["supervision"] = error.evidence
                        result["errors"].append(
                            {"stage": "evaluation", "error": type(error).__name__ + ": " + str(error)}
                        )
                        with (output / "evaluation-error.txt").open("x") as stream:
                            traceback.print_exc(file=stream)
                if result["phase"] != "paused":
                    result["phase"] = "failed" if result["errors"] else "closed"
        except (Exception, KeyboardInterrupt) as error:
            result["errors"].append({"stage": "launcher", "error": type(error).__name__ + ": " + str(error)})
            result["phase"] = "failed"
        finally:
            result["wall_seconds"] = time.monotonic() - started
            gen.write(output / "summary.json", result)
            (output / "SUMMARY.txt").write_text(summary_text(result))
            gen.write(output / "run.json", result)
            progress.say(f"{result['phase']}: read {output / 'SUMMARY.txt'}")
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=COLD_CONFIG, help="Bonsai investigator settings")
    parser.add_argument("--model", type=Path, default=COLD_MODEL, help="Local Bonsai checkpoint")
    parser.add_argument(
        "--cases-root", type=Path, required=True, help="Prepared paired study or standalone trial directory"
    )
    parser.add_argument(
        "--output", type=Path, help="New run directory (default: a unique directory under artifacts/)"
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify the already qualified case inputs and render the first prompt",
    )
    args = parser.parse_args()
    try:
        if args.check:
            print(json.dumps(check(args.config, args.model, args.cases_root), indent=2))
            return
        del args.check
        result = run(**vars(args))
    except Exception as error:
        parser.exit(1, f"Cannot start overnight investigation: {type(error).__name__}: {error}\n")
    raise SystemExit(1 if result["phase"] == "failed" else 0)


if __name__ == "__main__":
    main()
