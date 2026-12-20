"""Shared public scores test data and builders."""

import hashlib
import json


def write_bundle(directory, questions, answers=None):
    files = {}
    for name, content in questions.items():
        files[f"{name}.json"] = content
    if answers is not None:
        files["development-benchmark.json"] = {"answers": answers}
    manifest = {}
    for filename, data in files.items():
        encoded = json.dumps(data).encode()
        (directory / filename).write_bytes(encoded)
        manifest[filename] = hashlib.sha256(encoded).hexdigest()
    (directory / "case.json").write_text(json.dumps({"files": manifest}))
    return directory


def build_public(tmp_path):
    def question(key, behavior, check):
        return {"id": key, "family": key, "behavior": behavior, "prompt": f"Question {key}", "check": check}

    fit = [
        question("regressed", "math", {"kind": "number", "answer": "1/2"}),
        question("gained", "text", {"kind": "exact", "answers": ["yes", "Yes"]}),
        question("both_wrong", "text", {"kind": "json", "answer": {"a": 1}}),
        question("both_right", "text", {"kind": "exact", "answers": ["ok"]}),
    ]
    verify = [question("verify_only", "math", {"kind": "number", "answer": "2"})]
    answers = {
        "fit": {
            "reference": {
                "both_right": "ok",
                "regressed": "Reasoning\nFinal answer: 0.50",
                "both_wrong": '{"a":true}',
                "gained": "no",
            },
            "updated": {"both_wrong": "invalid", "both_right": "ok", "gained": "Yes", "regressed": "1"},
        },
        "verify": {"reference": {"verify_only": "2"}, "updated": {"verify_only": "4/2"}},
    }
    return write_bundle(tmp_path, {"fit": fit, "verify": verify}, answers)
