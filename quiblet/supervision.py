"""Host-owned cancellation and deterministic evidence of repeated work.

These checks do not infer scientific progress from CPU usage or silence. Explicit
session budgets bound runtime; the investigator cannot extend them. Repetition
evidence detects exact repeated states, not every possible semantic loop.
"""

import ast
import hashlib
import json
import math
import os
import signal
import stat
import time
import uuid
from pathlib import Path


def fingerprint(value):
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


class ExecutionControl:
    """Poll host files and a shared session deadline while a child is running.

    STOP is persistent. INTERRUPT is atomically moved to a unique receipt file so
    it applies to one operation only. A monotonic deadline is derived once from
    the supplied wall-clock expiry; subsequent clock adjustments cannot extend it.
    No default timeout or arbitrary token/turn bound is introduced.
    """

    def __init__(self, *, stop_path=None, interrupt_path=None, deadline_unix_seconds=None):
        if deadline_unix_seconds is not None and (
            type(deadline_unix_seconds) not in (int, float) or not math.isfinite(deadline_unix_seconds)
        ):
            raise ValueError("Session deadline must be a finite Unix timestamp")
        self.stop_path = Path(stop_path).absolute() if stop_path is not None else None
        self.interrupt_path = Path(interrupt_path).absolute() if interrupt_path is not None else None
        if self.stop_path is not None and self.stop_path == self.interrupt_path:
            raise ValueError("STOP and INTERRUPT need distinct host files")
        self.deadline_unix_seconds = deadline_unix_seconds
        self._deadline = (
            time.monotonic() + max(0.0, deadline_unix_seconds - time.time())
            if deadline_unix_seconds is not None
            else None
        )

    def describe(self):
        return {
            "stop_path": str(self.stop_path) if self.stop_path else None,
            "interrupt_path": str(self.interrupt_path) if self.interrupt_path else None,
            "deadline_unix_seconds": self.deadline_unix_seconds,
        }

    def outside(self, writable):
        root = Path(writable).resolve()
        for path in (self.stop_path, self.interrupt_path):
            if path is not None and (path.resolve() == root or path.resolve().is_relative_to(root)):
                raise ValueError("Cancellation files must be outside the worker's writable workspace")

    def _file(self, path, reason, *, consume=False):
        if path is None:
            return None
        try:
            info = path.lstat()
        except FileNotFoundError:
            return None
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Cancellation request must be an ordinary host file")
        source = path
        if consume:
            source = path.with_name(path.name + ".consumed-" + uuid.uuid4().hex)
            try:
                os.rename(path, source)
            except FileNotFoundError:
                return None
        descriptor = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(descriptor, "rb") as stream:
            if not os.path.samestat(info, os.fstat(descriptor)):
                raise ValueError("Cancellation request changed while being consumed")
            raw = stream.read()
        return {
            "reason": reason,
            "scope": "operation" if consume else "session",
            "request_path": str(path),
            "receipt_path": str(source),
            "request_sha256": hashlib.sha256(raw).hexdigest(),
            "message": raw.decode("utf-8", errors="replace"),
            "detected_unix_seconds": time.time(),
        }

    def poll(self):
        requested = self._file(self.stop_path, "host_stop")
        if requested is not None:
            return requested
        if self._deadline is not None and time.monotonic() >= self._deadline:
            return {
                "reason": "session_deadline",
                "scope": "session",
                "deadline_unix_seconds": self.deadline_unix_seconds,
                "detected_unix_seconds": time.time(),
                "message": "Declared session runtime budget exhausted; this is not evidence of impossibility.",
            }
        return self._file(self.interrupt_path, "host_interrupt", consume=True)


def kill_process_group(process):
    """Kill a private child process group; callers still reap and preserve output."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError:
        if process.poll() is None:
            process.kill()


class ControlledInterrupt(Exception):
    def __init__(self, evidence):
        self.evidence = evidence
        super().__init__(evidence["reason"])


def canonical_action(action):
    """Ignore Python comments/formatting, while retaining the complete program AST."""
    if isinstance(action, list):
        return [canonical_action(value) for value in action]
    if not isinstance(action, dict):
        return action
    result = dict(action)
    if result.get("action") == "python" and isinstance(result.get("code"), str):
        try:
            result["code"] = {"python_ast": ast.dump(ast.parse(result["code"]), include_attributes=False)}
        except (SyntaxError, RecursionError, ValueError):
            # Very deep expressions can exceed the parser or dumper's stack.
            # Exact text is still usable cycle evidence.
            pass
    return result


class CycleDetector:
    """Detect repeated complete action/observation/workspace sequences.

    The period bound limits retained history, not the permitted investigation.
    Changed observations or workspace contents break the match. The returned
    evidence is a reason to stop the repeated work, never a claim of incapability.
    """

    def __init__(self, *, max_period=16, min_repeats=3):
        if type(max_period) is not int or max_period < 1 or type(min_repeats) is not int or min_repeats < 2:
            raise ValueError("Cycle evidence needs positive periods and at least two repetitions")
        self.max_period, self.min_repeats = max_period, min_repeats
        self.history, self.count = [], 0

    def observe(self, action, observation, workspace):
        self.history.append(
            fingerprint(
                {"action": canonical_action(action), "observation": observation, "workspace": workspace}
            )
        )
        self.count += 1
        self.history = self.history[-self.max_period * self.min_repeats :]
        for period in range(1, min(self.max_period, len(self.history) // self.min_repeats) + 1):
            suffix = self.history[-period * self.min_repeats :]
            pattern = suffix[:period]
            if suffix == pattern * self.min_repeats:
                return {
                    "reason": "repeated_action_cycle",
                    "period_actions": period,
                    "repeats": self.min_repeats,
                    "start_action": self.count - len(suffix),
                    "end_action_exclusive": self.count,
                    "state_fingerprints": pattern,
                    "interpretation": "Repeated actions, observations and workspace contents; no claim that the task is impossible.",
                }
        return None
