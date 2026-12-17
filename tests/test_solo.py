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
from test_causal_evaluation import prepared, released_checkpoint, suite_data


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
import sys
import torch
from lab import ResearchCase

def investigate(case_dir, output_dir):
    case_path, work = Path(case_dir), Path(output_dir)
    assert case_path.name == "case" and work == case_path.parent / "work"
    assert Path(__file__).parent == case_path.parent / "scripts"
    import json
    assert {p.name for p in SCORES_DIR.iterdir()} == {"fit.json", "verify.json"}
    assert all("updated_answer" in row for row in json.loads((SCORES_DIR / "fit.json").read_text()))
    for path in [case_dir, output_dir, __file__, sys.argv[0], *sys.path]:
        assert not ({"update", "healthy", "reuse", "test-000"} & set(Path(path).parts)), path
    case = ResearchCase(case_dir)
    case.load("updated")
    name = "lm_head.weight"
    with torch.no_grad():
        case.model.lm_head.weight[:, 1].copy_(case.weight(name, "reference")[:, 1])
    patch = Path(output_dir) / "patch.safetensors"
    return case.save_patch(patch, [name])
"""
    calls = iter([
        call("terminal", command="ls -A"),
        call("write", path="strategy.py", content=strategy),
        {"status": "generated", "finish_reason": "length", "termination_detail": "device_context_exhausted",
         "final": call("python", code="raise ValueError('unfinished')"), "final_response": ""},
        *([call("guide", name="workspace")] * 3),
        call("test", strategy="strategy.py"),
        call("scores", view="losses", limit=1),
        call("python", code="""import json
from safetensors.torch import save_file
from lab import ResearchCase
rows = json.loads((SCORES_DIR / 'fit.json').read_text())
assert len(rows) == 48 and all('updated_answer' in r for r in rows)
try:
    (SCORES_DIR / 'fit.json').write_text('[]')
except PermissionError:
    pass
else:
    raise AssertionError('Public scores were writable')
case = ResearchCase(CASE_DIR)
weight = case.weight('lm_head.weight')
weight[:, 1].copy_(case.weight('lm_head.weight', 'reference')[:, 1])
save_file({'lm_head.weight': weight}, 'repair.safetensors')"""),
        call("benchmark", patch="workspace:repair.safetensors", split="verify",
             ids='["verify-regression-1","verify-gain-0"]'),
        call("scores", result=9, view="fixes"),
        call("terminal", command="cat $SCORES_DIR/result-9.json"),
        call("write", path="broken.py", content="raise ValueError('inspect this failed strategy')"),
        call("test", strategy="broken.py"),
        call("scores", test=0, split="verify", view="fixes"),
        call("scores", test=1),
        call("inspect", test=1, stream="stderr"),
        call("finish", test=0, reason="Select the measured change"),
    ])
    monkeypatch.setattr(gen, "generate", partial(generate, responses=calls))
    session = tmp_path / "session"
    run = team_investigator.run_team(config, model, prepared / "update", session, execution_interpreter=sys.executable)
    assert run["phase"] == "finished" and run["selection"]["test"] == 0
    assert run["turns"][2]["actions"] == [] and len(run["commands"]) == 3
    assert run["turns"][7]["observations"][0]["matching"] == 24
    patch = run["turns"][9]["observations"][0]
    assert patch["correct"] == patch["questions"] == 2 and patch["comparison"]["gains_kept"] == 1
    assert patch["updated_correct"] == patch["reference_correct"] == 1
    fixes = run["turns"][10]["observations"][0]
    assert fixes["split"] == "verify" and [e["id"] for e in fixes["examples"]] == ["verify-regression-1"]
    assert run["commands"][-1]["status"] == "ok"
    published = session / "public-scores" / fixes["rows_file"]
    assert Path(run["commands"][-1]["stdout"]["path"]).read_bytes() == published.read_bytes()
    independent = run["tests"][0]["development"]["scores"]["verify"]["grades"]["proposed"]
    assert all(r["candidate_correct"] == independent[r["id"]] for r in gen.read(published))
    assert run["turns"][3]["context"]["omitted_exchange_ids"] == [row["exchange"]["id"] for row in run["turns"][:2]]
    assert len(run["recoveries"]) == 1
    assert run["tests"][1]["valid"] is False
    fixes = run["turns"][-4]["observations"][0]
    assert fixes["test"] == 0 and fixes["matching"] == 24 and fixes["coverage"] == "full"
    assert fixes["patch_sha256"] == run["selection"]["patch_sha256"]
    assert fixes["strategy_sha256"] == run["selection"]["files"]["strategy.py"]
    assert all(r["candidate_correct"] and not r["updated_correct"] for r in fixes["examples"])
    assert run["turns"][-3]["observations"][0]["type"] == "action_error"
    assert "ValueError: inspect this failed strategy" in run["turns"][-2]["observations"][0]["text"]
    next_prompt = run["briefings"][run["turns"][6]["briefing"]]["messages"][-1]["content"]
    assert run["recoveries"][0]["evidence"]["id"] in next_prompt
    later = run["briefings"][run["turns"][7]["briefing"]]["messages"][-1]["content"]
    assert "loop_notice" not in json.loads(later.split("\n", 1)[1])
    assert team_audit.verify_session(session) == run
    development = session / "test-000/development.json"
    saved_test = development.read_bytes()
    gen.write(development, dict(run["tests"][0]["development"], private_sha256="changed"))
    with pytest.raises(ValueError, match="public test measurement"):
        team_audit.verify_session(session)
    development.write_bytes(saved_test)
    saved_rows = published.read_bytes()
    published.write_text("[]")
    with pytest.raises(ValueError, match="score rows changed"):
        team_audit.verify_session(session)
    published.write_bytes(saved_rows)
    # The auditor reconstructs the layout independently from verified past turns.
    altered = gen.read(session / "session.json")
    altered["briefings"][0]["history_forms"] = ["full"]
    gen.write(session / "session.json", altered)
    with pytest.raises(ValueError, match="rebuilt history"):
        team_audit.verify_session(session)
    gen.write(session / "session.json", run)
    checked = research_evaluation.complete(session, causal_case.case_paths(prepared), tmp_path / "checked")
    costs = checked["costs"]["public_patch_benchmarks"]
    assert costs["requests"] == costs["worker_processes"] == costs["completed"] == 1
    assert costs["newly_generated_questions_in_completed_requests"] == patch["generated_questions"]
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


@pytest.mark.skipif(platform.system() != "Darwin" or not INSPECT_PYTHON.is_file(),
                    reason="The production workspace requires macOS and Inspect")
def test_standalone_healthy_investigation_qualifies_and_checks_its_own_selection(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from safetensors.torch import load_file, save_file
    from quiblet import causal_evaluation

    reference = released_checkpoint(tmp_path / "original", updated=False)
    updated = released_checkpoint(tmp_path / "modified", updated=False)
    suite = suite_data()
    rule = dict(suite["contract"]["behaviors"]["gain"], role="guard")
    suite["contract"]["behaviors"] = {"arithmetic": rule}
    for part, rows in suite["parts"].items():
        for i, row in enumerate(rows):
            row["check"]["answer"] = "0" if row["behavior"] == "gain" else "1"
            row.update(behavior="arithmetic", id=f"{part}-{i}", family=f"{part}-{i}")
    source = tmp_path / "suite.json"
    write_json(source, suite)
    with pytest.raises(ValueError, match="adaptation and a regression"):
        causal_evaluation.validate_suite(suite)
    bad_contract = {**suite["contract"], "behaviors": {"arithmetic": {**rule, "min_updated_accuracy": 0}}}
    with pytest.raises(ValueError, match="positive accuracy floors"):
        causal_evaluation.validate_suite({**suite, "contract": bad_contract}, standalone_healthy=True)
    root = tmp_path / "inputs"
    options = dict(case_group="PRIVATE_HEALTH_LABEL", max_new_tokens=1, standalone_healthy=True, blind_start=True)
    with pytest.raises(ValueError, match="genuinely changed weight"):
        causal_case.prepare(reference, updated, source, root, **options)
    state = load_file(updated / "model.safetensors")
    state["model.layers.0.mlp.down_proj.weight"][0, 0] += 1  # Its input is identically zero.
    save_file(state, updated / "model.safetensors", metadata={"format": "pt"})
    causal_case.prepare(reference, updated, source, root, **options)
    assert list(causal_case.case_paths(root)) == ["case"]
    with pytest.raises(ValueError, match="passing qualification"):
        causal_case.require_qualification(root / "case/private.json")
    rows = suite["parts"]["qualification"]
    wrong = dict.fromkeys((row["id"] for row in rows), "9")
    assert causal_evaluation._score(rows, {"reference": wrong, "updated": wrong}, suite["contract"],
                                    healthy=True, identical=False)["status"] == "fail"

    model = tmp_path / "investigator"
    write_json(model / "quiblet-manifest.json", {})
    tokenizer = AutoTokenizer.from_pretrained(reference, local_files_only=True)
    tokenizer.chat_template = "{{ tools | tojson }} {{ messages | tojson }}"
    tokenizer.save_pretrained(model)
    monkeypatch.setattr(gen, "verify_model", lambda *args: None)
    monkeypatch.setattr(overnight, "exclusive_run", nullcontext)  # This fixture never starts Bonsai.
    unchanged = ("from pathlib import Path\nfrom safetensors.torch import save_file\n"
                 "def investigate(case_dir, output_dir):\n"
                 "    save_file({}, Path(output_dir) / 'patch.safetensors')\n"
                 "    return 'patch.safetensors'\n")
    calls = iter([call("write", path="strategy.py", content=unchanged),
                  call("test", strategy="strategy.py", limit=3), call("finish", test=0)])
    monkeypatch.setattr(gen, "generate", partial(generate, responses=calls))
    output = tmp_path / "run"
    result = overnight.run(overnight.COLD_CONFIG, model, root, output)
    assert result["phase"] == "closed", result["errors"]
    outcome = result["evaluation"]["outcomes"]["case"]
    assert outcome["check_status"] == outcome["replay_status"] == "complete"
    assert outcome["score"]["status"] == "pass" and outcome["score"]["abstained"]
    assert gen.read(output / "evaluation/freeze.json")["selections"]["case"]["role"] == "primary"
    opening = json.dumps(gen.read(output / "session/protocol-000.json")["messages"])
    assert "PRIVATE_HEALTH_LABEL" not in opening and "standalone_healthy" not in opening
    assert "selection_reason" not in gen.read(output / "session/session.json")
    stopped_calls = iter([call("stop")])
    monkeypatch.setattr(gen, "generate", partial(generate, responses=stopped_calls))
    stopped = overnight.run(overnight.COLD_CONFIG, model, root, tmp_path / "stopped")
    assert stopped["evaluation"]["phase"] == "uncompleted", stopped["errors"]
    assert gen.read(tmp_path / "stopped/session/session.json")["termination"] == "model_stop"
    assert stopped["evaluation"]["outcomes"]["case"] == {
        "selection_status": "not_submitted", "check_status": "not_checked", "replay_status": "not_checked"}
