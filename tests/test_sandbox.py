import platform
import tempfile
import time
import unittest
from unittest.mock import patch

from quiblet.sandbox import MAX_OUTPUT, MAX_STDERR, run_strategy


class SandboxAvailabilityTests(unittest.TestCase):
    def test_unsupported_system_fails_closed(self):
        with patch("quiblet.sandbox.platform.system", return_value="Linux"):
            result = run_strategy("raise RuntimeError('must not run')", lambda *_: {})
        self.assertEqual(result["status"], "sandbox_unavailable")
        self.assertIsNone(result["candidate"])


@unittest.skipUnless(platform.system() == "Darwin", "requires macOS Seatbelt")
class SandboxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        result = run_strategy("def investigate(api): return {}", lambda *_: {})
        if result["status"] == "sandbox_unavailable" and "sandbox_apply" in result["stderr"]:
            raise unittest.SkipTest("OS sandbox unavailable: " + result["stderr"])
        if result["status"] != "ok":
            raise AssertionError(result)

    def test_rpc_and_observation_dependent_candidate(self):
        def handler(method, args):
            return {"blocks": ["layer.0"]} if method == "describe" else {"score": 7}
        result = run_strategy("""
def investigate(api):
    block = api.describe()['blocks'][0]
    score = api.evaluate({'block': block})['score']
    return {'block': block, 'score': score}
""", handler)
        self.assertEqual(result["status"], "ok", result)
        self.assertEqual(result["candidate"], {"block": "layer.0", "score": 7})
        self.assertEqual(len(result["calls"]), 2)

    def test_timeout(self):
        result = run_strategy("def investigate(api):\n    while True: pass", lambda *_: {}, seconds=0.5)
        self.assertEqual(result["status"], "timeout", result)
        self.assertLess(result["elapsed_seconds"], 3)

    def test_call_budget(self):
        result = run_strategy("def investigate(api):\n    api.describe()\n    api.describe()\n    return {}", lambda *_: {}, max_calls=1)
        self.assertEqual(result["status"], "budget_exceeded", result)
        self.assertEqual(len(result["calls"]), 1)

    def test_discovery_examples_and_subset_evaluation(self):
        seen = []
        def handler(method, args):
            seen.append((method, args))
            return {"value": 1}
        result = run_strategy("def investigate(api):\n    api.examples([2, 4])\n    api.evaluate({'alpha': 0.5}, indices=[2])\n    return {}", handler)
        self.assertEqual(result["status"], "ok", result)
        self.assertEqual(seen, [("examples", {"indices": [2, 4]}),
                                ("evaluate", {"candidate": {"alpha": 0.5}, "indices": [2]})])

    def test_resident_memory_limit(self):
        with patch("quiblet.sandbox.MAX_MEMORY", 48 << 20):
            result = run_strategy("import time\ndef investigate(api):\n    data = bytearray(96 << 20)\n    time.sleep(1)\n    return {}", lambda *_: {})
        self.assertEqual(result["status"], "memory_exceeded", result)

    def test_missing_memory_monitor_fails_closed(self):
        with patch("quiblet.sandbox._memory_reader", return_value=lambda _: None):
            result = run_strategy("import time\ndef investigate(api):\n    time.sleep(1)\n    return {}", lambda *_: {})
        self.assertEqual(result["status"], "error", result)
        self.assertIn("memory monitoring failed", result["error"])

    def test_one_transient_memory_read_can_recover(self):
        readings = iter([None])
        with patch("quiblet.sandbox._memory_reader", return_value=lambda _: next(readings, 0)):
            result = run_strategy("import time\ndef investigate(api):\n    time.sleep(0.15)\n    return {}", lambda *_: {})
        self.assertEqual(result["status"], "ok", result)

    def test_private_file_network_and_subprocess_denied(self):
        with tempfile.NamedTemporaryFile(mode="w") as secret:
            secret.write("checker-reserved-answer")
            secret.flush()
            source = f"""
import socket, subprocess
def investigate(api):
    blocked = []
    for operation in [lambda: open({secret.name!r}).read(),
                      lambda: socket.create_connection(('127.0.0.1', 9), timeout=1),
                      lambda: subprocess.run(['/bin/echo', 'escape'], check=True)]:
        try:
            operation()
            blocked.append(False)
        except PermissionError:
            blocked.append(True)
    return {{'blocked': blocked}}
"""
            result = run_strategy(source, lambda *_: {})
        self.assertEqual(result["status"], "ok", result)
        self.assertEqual(result["candidate"], {"blocked": [True, True, True]})

    def test_oversize_stdout_and_stderr(self):
        for stream in ("stdout", "stderr"):
            with self.subTest(stream=stream):
                result = run_strategy(f"import os\ndef investigate(api):\n    os.write({1 if stream == 'stdout' else 2}, b'x'*{MAX_OUTPUT + 1})\n    return {{}}", lambda *_: {})
                self.assertEqual(result["status"], "error", result)
                self.assertLessEqual(len(result["stderr"]), MAX_STDERR)

    def test_handler_exception(self):
        def handler(*_):
            raise RuntimeError("target failed")
        result = run_strategy("def investigate(api):\n    api.describe()\n    return {}", handler)
        self.assertEqual(result["status"], "error", result)
        self.assertIn("target failed", result["error"])
        self.assertIsNone(result["candidate"])

    def test_nonserializable_handler_result_still_returns_json(self):
        import json
        result = run_strategy("def investigate(api):\n    api.describe()\n    return {}", lambda *_: {"invalid": {1, 2}})
        self.assertEqual(result["status"], "error", result)
        json.dumps(result, allow_nan=False)

    def test_forged_forbidden_method(self):
        seen = []
        result = run_strategy("""
import os, json
def investigate(api):
    os.write(1, (json.dumps({'type':'call','id':1,'method':'checker','args':{}})+'\n').encode())
    return {}
""".replace("+'\n'", "+'\\n'"), lambda *args: seen.append(args))
        self.assertEqual(result["status"], "error", result)
        self.assertEqual(seen, [])

    def test_handler_overshoot_is_detected(self):
        def handler(*_):
            time.sleep(0.4)
            return {}
        result = run_strategy("def investigate(api):\n    api.describe()\n    return {}", handler, seconds=0.3)
        self.assertEqual(result["status"], "timeout", result)


if __name__ == "__main__":
    unittest.main()
