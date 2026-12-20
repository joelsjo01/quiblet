"""Shared harness test data and builders."""

from itertools import repeat
from pathlib import Path

import pytest

from quiblet import harness_plan, investigator as gen
from quiblet_fixtures.student import call, generate
from quiblet_fixtures.tokenizer import _tokenizer


def build_pilot(catalog, tmp_path, monkeypatch):
    case = Path(catalog[0]["directory"])
    with pytest.raises(ValueError, match="TactLM"):
        harness_plan.opening_pilot(case)
    monkeypatch.setattr(harness_plan, "TACTLM_ENDPOINTS", gen.read(case / "private.json")["models"])
    plan = harness_plan.opening_pilot(case)
    model = tmp_path / "actor"
    _tokenizer(model)
    monkeypatch.setattr(harness_plan, "MODEL", model)
    monkeypatch.setattr(gen, "verify_model", lambda path, spec: gen.read(path / "quiblet-manifest.json"))
    calls = []
    monkeypatch.setattr(gen, "generate", _student(calls, repeat(call("stop"))))
    return plan, tmp_path / "batch", calls


def _student(calls, responses):
    def simulated(protocol, model, kind, seed, output, interpreter, **options):
        assert not options["learning"]["capture"] and not options["learning"]["policy"]["adapter"]
        assert "research" not in {t["function"]["name"] for t in gen.read(protocol)["tools"]}
        calls.append(options["sampling_seed"])
        result = generate(protocol, model, kind, seed, output, interpreter, responses=responses, **options)
        path = output / "request.json"
        gen.write(path, {**gen.read(path), "learning": options["learning"]})
        result.update(request_sha256=gen.sha(path), learning=options["learning"])
        gen.write(output / "generation.json", result)
        return result

    return simulated
