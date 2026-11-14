"""Copied into an OS sandbox by sandbox.py; never run as a trusted evaluator."""

import contextlib
import json
import math
import resource
import sys


MAX_MESSAGE = 65536
_protocol = sys.stdout


def send(message):
    encoded = json.dumps(message, allow_nan=False, separators=(",", ":"))
    if len(encoded.encode()) > MAX_MESSAGE:
        raise ValueError("strategy message exceeds byte limit")
    _protocol.write(encoded + "\n")
    _protocol.flush()


class API:
    def __init__(self):
        self.sequence = 0

    def _request(self, method, args):
        self.sequence += 1
        send({"type": "call", "id": self.sequence, "method": method, "args": args})
        line = sys.stdin.buffer.readline(MAX_MESSAGE + 2)
        if len(line) > MAX_MESSAGE + 1 or not line.endswith(b"\n"):
            raise RuntimeError("invalid controller response")
        response = json.loads(line)
        if response.get("id") != self.sequence or "result" not in response:
            raise RuntimeError("invalid controller response")
        return response["result"]

    def describe(self):
        return self._request("describe", {})

    def evaluate(self, candidate, indices=None):
        args = {"candidate": candidate}
        if indices is not None:
            args["indices"] = indices
        return self._request("evaluate", args)

    def examples(self, indices):
        return self._request("examples", {"indices": indices})


def main():
    seconds = float(sys.argv[2])
    cpu = max(1, math.ceil(seconds))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
    resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    # Darwin rejects RLIMIT_DATA/AS changes on supported hosts. The trusted
    # controller independently watches RSS and kills this process if necessary.
    send({"type": "ready"})
    with open(sys.argv[1], encoding="utf-8") as stream:
        source = stream.read()
    namespace = {"__name__": "strategy"}
    with contextlib.redirect_stdout(sys.stderr):
        exec(compile(source, "strategy.py", "exec"), namespace)
        candidate = namespace["investigate"](API())
    if not isinstance(candidate, dict):
        raise TypeError("investigate(api) must return a candidate dict")
    send({"type": "result", "candidate": candidate})


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        send({"type": "error", "error": f"{type(exc).__name__}: {exc}"[:2000]})
        sys.exit(1)
