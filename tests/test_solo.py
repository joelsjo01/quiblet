"""Only generation is scripted. The real executor, Inspect grader and checker run on tiny target weights."""
from functools import partial
import json
from pathlib import Path
import platform
import sys

import pytest
from transformers import AutoTokenizer

from quiblet import causal_case, investigator as gen, overnight, research_evaluation, team_audit, team_investigator
from quiblet.benchmark import INSPECT_PYTHON
from quiblet.cases import write_json
from test_causal_evaluation import prepared


def call(tool, **arguments):
    params = "".join(f"<parameter={key}>\n{value}\n</parameter>\n" for key, value in arguments.items())
    return f"<tool_call>\n<function={tool}>\n{params}</function>\n</tool_call>"


def generate(protocol_path, model, kind, seed, output, interpreter, *, responses, **options):
    protocol = gen.read(protocol_path)
    supplied = next(responses)
    supplied = {"final": supplied} if isinstance(supplied, str) else dict(supplied)
    final, reasoning = supplied.pop("final", ""), supplied.pop("reasoning", "Fixture reasoning.\n")
    output.mkdir()
    request = {"protocol": protocol, "protocol_sha256": gen.sha(protocol_path),
               "generator_sha256": gen.sha(gen.__file__), "kind": kind, "seed": seed,
               "model_directory": str(model), "model_manifest": gen.read(model / "quiblet-manifest.json"),
               "model_manifest_sha256": gen.sha(model / "quiblet-manifest.json"),
               "sampling_seed": options.get("sampling_seed", seed)}
    gen.write(output / "request.json", request)
    raw = reasoning + "</think>\n" + final + "<|im_end|>"
    final, reasoning = gen.extract_native_response(raw, "stop", True,
                                                   reasoning_format=protocol["config"].get("reasoning_format"))
    for filename, text in (("raw-response.txt", raw), ("final-response.txt", final),
                           ("reasoning-response.txt", reasoning)):
        (output / filename).write_text(text)
    tokens = team_investigator.load_encoder(model, protocol["config"], protocol["tools"])(protocol["messages"])
    gen.write(output / "prompt-tokens.json", tokens)
    result = {"status": "response_ready", "finish_reason": "stop", "final_response": final,
              "reasoning_content": reasoning, "request_sha256": gen.sha(output / "request.json"),
              "raw_sha256": gen.sha(output / "raw-response.txt"),
              "final_response_sha256": gen.sha(output / "final-response.txt"),
              "reasoning_sha256": gen.sha(output / "reasoning-response.txt"),
              "recorded_generation_tokens": 17, "total_seconds": .25, "paid_usd": 0}
    result["prompt_tokens_sha256"] = gen.sha(output / "prompt-tokens.json")
    result.update(supplied)
    gen.write(output / "generation.json", result)
    return result


@pytest.mark.skipif(platform.system() != "Darwin" or not INSPECT_PYTHON.is_file(),
                    reason="The production workspace requires macOS and Inspect")
def test_solo_submission_from_first_prompt_to_private_replay(prepared, tmp_path, monkeypatch):
    for directory in causal_case.case_paths(prepared).values():
        causal_case.qualify_case(Path(directory) / "private.json")
    model = tmp_path / "investigator"
    write_json(model / "quiblet-manifest.json", {})
    tokenizer = AutoTokenizer.from_pretrained(prepared / "update/bundle/reference", local_files_only=True)
    tokenizer.chat_template = "{{ tools | tojson }} {{ messages | tojson }}"
    tokenizer.save_pretrained(model)
    config = overnight.COLD_CONFIG
    strategy = """from pathlib import Path
import torch
from lab import ResearchCase

def investigate(case_dir, output_dir):
    case = ResearchCase(case_dir)
    case.load("updated")
    name = "lm_head.weight"
    with torch.no_grad():
        case.model.lm_head.weight[:, 1].copy_(case.weight(name, "reference")[:, 1])
    patch = Path(output_dir) / "patch.safetensors"
    case.save_patch(patch, [name])
    return patch.name
"""
    calls = iter([
        call("terminal", command="ls -A"),
        call("write", path="strategy.py", content=strategy),
        {"status": "generated", "finish_reason": "length", "termination_detail": "device_context_exhausted",
         "final": call("python", code="raise ValueError('unfinished')"), "final_response": ""},
        *([call("guide", name="workspace")] * 3),
        call("test", strategy="strategy.py"),
        call("finish", test=0, reason="Select the measured change"),
    ])
    monkeypatch.setattr(gen, "generate", partial(generate, responses=calls))
    session = tmp_path / "session"
    run = team_investigator.run_team(config, model, prepared / "update", session, execution_interpreter=sys.executable)
    assert run["phase"] == "finished" and run["selection"]["test"] == 0
    assert run["turns"][2]["actions"] == [] and len(run["commands"]) == 1
    assert run["turns"][3]["context"]["omitted_exchange_ids"] == [row["exchange"]["id"] for row in run["turns"][:2]]
    assert len(run["recoveries"]) == 1
    next_prompt = run["briefings"][run["turns"][6]["briefing"]]["messages"][-1]["content"]
    assert run["recoveries"][0]["evidence"]["id"] in next_prompt
    assert team_audit.verify_session(session) == run
    checked = research_evaluation.complete(session, causal_case.case_paths(prepared), tmp_path / "checked")
    for name in ("update", "healthy"):
        result = checked["outcomes"][name]
        assert result["check_status"] == result["replay_status"] == "complete", result
        assert result["score"]["status"] == "pass", result
    assert checked["outcomes"]["update"]["score"]["totals"]["recovered"] == 24
    assert checked["outcomes"]["healthy"]["score"]["abstained"]
    final_turn = Path(run["turns"][-1]["generation"]).parent
    (final_turn / "raw-response.txt").write_text("replaced after selection")
    with pytest.raises(ValueError, match="content changed"):
        team_audit.verify_session(session)
