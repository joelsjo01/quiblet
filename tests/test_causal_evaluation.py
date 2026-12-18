"""A tiny generative checkpoint pair through the actual submission and checker paths."""

import platform
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from quiblet import causal_case, causal_evaluation, overnight, research_evaluation, team_investigator
from quiblet.cases import digest, read_json, write_json
from quiblet.research_investigator import public_development, select_test, test_strategy as run_strategy
from quiblet.benchmark import INSPECT_PYTHON


pytestmark = pytest.mark.skipif(not INSPECT_PYTHON.is_file(), reason="Causal scoring needs the Inspect environment")


def suite_data():
    rules = {role: {"role": role, "min_change": .20, "max_loss": 0.,
                    "min_updated_accuracy": .60 if role == "gain" else 0.,
                    "min_gain_retention": .60 if role == "gain" else 0.,
                    "min_recovery": .20 if role == "regression" else 0.}
             for role in ("gain", "regression")}
    parts = {part: [{"id": f"{part}-{behavior}-{i}", "family": f"{part}-{behavior}-{i}",
                     "behavior": behavior, "prompt": f"{part} {i} {behavior}",
                     "check": {"kind": "number", "answer": "1"}}
                    for behavior in rules for i in range(24)]
             for part in causal_evaluation.PARTITIONS}
    return {"version": 1, "contract": {"alpha": .05, "behaviors": rules}, "parts": parts}


def released_checkpoint(path, *, updated):
    path.mkdir()
    vocab = {"<pad>": 0, "<unk>": 1, "<eos>": 2, "gain": 3, "regression": 4, "0": 5, "1": 6}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", eos_token="<eos>",
                                       unk_token="<unk>", chat_template="{{ messages[0]['content'] }}")
    tokenizer.save_pretrained(path)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=len(vocab), hidden_size=8, num_hidden_layers=1,
                                        intermediate_size=16, num_attention_heads=2, num_key_value_heads=2,
                                        pad_token_id=0, eos_token_id=2, tie_word_embeddings=False))
    with torch.no_grad():
        for value in model.parameters():
            value.zero_()
        model.model.embed_tokens.weight[3, 0] = 1
        model.model.embed_tokens.weight[4, 1] = 1
        model.model.norm.weight.fill_(1)
        model.lm_head.weight[6 if updated else 5, 0] = 1
        model.lm_head.weight[5 if updated else 6, 1] = 1
    model.save_pretrained(path)
    if updated:
        write_json(path / "generation_config.json", {"eos_token_id": 0, "num_beams": 3})
    if updated:
        write_json(path / "model.safetensors.index.json", {
            "weight_map": {name: "model.safetensors" for name, _ in model.named_parameters()}})
        write_json(path / "quiblet-download.json", {
            "files": {file.name: {"sha256": digest(file)} for file in path.iterdir()}})
    return path


@pytest.fixture
def prepared(tmp_path):
    reference = released_checkpoint(tmp_path / "reference", updated=False)
    updated = released_checkpoint(tmp_path / "updated", updated=True)
    suite = tmp_path / "suite.json"
    write_json(suite, suite_data())
    root = tmp_path / "cases"
    causal_case.prepare(reference, updated, suite, root, case_group="constructive-fixture", max_new_tokens=1)
    return root


def test_one_extra_math_answer_does_not_qualify_an_update():
    suite = suite_data()
    rows = suite["parts"]["qualification"]
    reference, updated = {}, {}
    for index, row in enumerate(rows):
        if row["behavior"] == "gain":
            reference[row["id"]] = "1" if index < 9 else "0"
            updated[row["id"]] = "1" if index < 10 else "0"
        else:
            reference[row["id"]], updated[row["id"]] = "1", "0"
    result = causal_evaluation._score(rows, {"reference": reference, "updated": updated},
                                      suite["contract"], healthy=False, identical=False)
    gain = result["behaviors"]["gain"]
    assert gain["items"]["gained"] == 1 and gain["items"]["lost"] == 0
    assert gain["criteria"]["gain"]["status"] != "pass" and result["status"] != "pass"


def test_qualification_and_private_case_boundary(prepared):
    private = prepared / "update/private.json"
    with pytest.raises(ValueError, match="passing qualification"):
        causal_case.require_qualification(private)
    for directory in (prepared / "update", prepared / "healthy"):
        assert causal_case.validate_public_case(directory / "bundle")["interface"] == causal_case.QUALIFIED_INTERFACE
        assert not (directory / "bundle/check.json").exists()
        assert not (directory / "bundle/qualification.json").exists()
        assert not (directory / "bundle/.predictions").exists()
        record = causal_case.qualify_case(directory / "private.json")
        assert record["result"]["status"] == "pass", record["result"]
        assert causal_case.require_qualification(directory / "private.json")
    identities = {name: research_evaluation._case_identity(path)
                  for name, path in causal_case.case_paths(prepared).items()}
    research_evaluation._case_contract(identities)
    receipt = private.with_name("qualification-result.json")
    record = read_json(receipt)
    record["baselines"]["updated"].popitem()
    write_json(receipt, record)
    with pytest.raises(ValueError, match="exactly"):
        causal_case.require_qualification(private)


def test_qualified_bonsai_first_turn_and_adjustable_benchmark(prepared, tmp_path):
    directory = prepared / "update"
    bundle = directory / "bundle"
    config = overnight.COLD_CONFIG
    model = tmp_path / "investigator"
    write_json(model / "quiblet-manifest.json", {})
    causal_case.qualify_case(directory / "private.json")
    team = team_investigator.Team(config, model, directory, tmp_path / "session")
    try:
        prompt = team.pinned("lead")[1]["content"]
        assert prompt.startswith("Investigate the updated model.")
        exploratory = {**read_json(config), "study_kind": "exploratory_improvement"}
        assert team_investigator.role_task(team.bundle, team.workspace, config=exploratory)["content"] == prompt
        assert 'test(strategy="method.py") alone' in prompt
        assert "case:development-benchmark.json" in prompt and "case.benchmark(" in prompt
        assert str(directory) not in prompt and str(team.workspace) not in prompt
        assert team.bundle == team.output / "case"
        summary = read_json(bundle / "case.json")["fit_summary"]
        for name, counts in summary.items():
            assert name in prompt
            assert counts["questions"] == 24
        assert summary["gain"]["gained"] == summary["regression"]["lost"] == 24
        assert summary["gain"]["lost"] == summary["regression"]["gained"] == 0
        report = read_json(team_investigator.public_alias(team.workspace, bundle, "case:development-benchmark.json"))
        rows = {row["id"]: row for row in read_json(bundle / "fit.json")}
        assert set(report["answers"]) == {"fit", "verify"}
        for split, checkpoints in report["answers"].items():
            ids = {row["id"] for row in read_json(bundle / f"{split}.json")}
            assert set(checkpoints) == {"reference", "updated"}
            assert all(set(replies) == ids for replies in checkpoints.values())
        assert len(report["changes"]) == len(rows) == 48
        for change in report["changes"]:
            assert change["prompt"] == rows[change["id"]]["prompt"] and change["expected"] == rows[change["id"]]["check"]
            assert (change["direction"], change["reference_answer"], change["updated_answer"]) == (
                ("improved", "0", "1") if change["behavior"] == "gain" else ("regressed", "1", "0"))
        assert list(team.workspace.iterdir()) == []
    finally:
        team.lock.close()
    control_report = read_json(prepared / "healthy/bundle/development-benchmark.json")
    assert control_report["changes"] == [] and set(control_report) == set(report)
    lab = causal_case.causal_lab.ResearchCase(bundle)
    options = dict(split="verify", behavior="gain", limit=5, seed=27)
    quick = lab.benchmark(**options)
    assert quick["correct"] == quick["questions"] == 5 and quick["max_new_tokens"] == 1
    lab.load("reference")
    before = lab.benchmark(**options, max_new_tokens=2)
    assert [r["id"] for r in quick["examples"]] == [r["id"] for r in before["examples"]]
    assert before["correct"] == 0 and before["max_new_tokens"] == 2
    assert lab.benchmark(**options)["max_new_tokens"] == 1
    with pytest.raises(ValueError, match="Public benchmark splits"):
        lab.benchmark("check")
    with pytest.raises(ValueError, match="No public"):
        lab.benchmark(behavior="missing")


def test_interrupted_public_baseline_resumes_without_repeating_completed_batches(tmp_path, monkeypatch):
    reference = released_checkpoint(tmp_path / "reference", updated=False)
    updated = released_checkpoint(tmp_path / "updated", updated=True)
    suite = suite_data()
    source, output = tmp_path / "suite.json", tmp_path / "prepared"
    write_json(source, suite)
    original = causal_case.causal_lab.ResearchCase.predict
    completed = set()
    interrupted = False

    def predict(case, batch):
        nonlocal interrupted
        key = (case.role, tuple(row["id"] for row in batch))
        if completed and not interrupted:
            interrupted = True
            raise RuntimeError("power loss")
        assert key not in completed
        completed.add(key)
        return original(case, batch)

    monkeypatch.setattr(causal_case.causal_lab.ResearchCase, "predict", predict)
    with pytest.raises(RuntimeError, match="power loss"):
        causal_case.prepare(reference, updated, source, output, case_group="resume", max_new_tokens=1)
    assert not output.exists()
    causal_case.prepare(reference, updated, source, output, case_group="resume", max_new_tokens=1)
    public_rows = len(suite["parts"]["fit"]) + len(suite["parts"]["verify"])
    assert sum(len(ids) for _, ids in completed) == public_rows * 2
    assert all(ids[0].startswith(("fit-", "verify-")) for _, ids in completed)


def test_blind_start_keeps_case_benchmark_but_omits_measurements(tmp_path, monkeypatch):
    reference = released_checkpoint(tmp_path / "reference", updated=False)
    updated = released_checkpoint(tmp_path / "updated", updated=True)
    source = tmp_path / "suite.json"
    write_json(source, suite_data())
    monkeypatch.setattr(causal_case.causal_lab.ResearchCase, "predict",
                        lambda *a, **kw: pytest.fail("Blind-start preparation ran a baseline"))
    root = tmp_path / "blind"
    causal_case.prepare(reference, updated, source, root, case_group="blind", max_new_tokens=1, blind_start=True)
    for path in causal_case.case_paths(root).values():
        bundle = Path(path) / "bundle"
        prompt = team_investigator.role_task(bundle, tmp_path / "workspace", "lead", read_json(overnight.COLD_CONFIG))
        assert "case.benchmark(" in prompt["content"] and "fit_summary" not in read_json(bundle / "case.json")
        assert "development-benchmark.json" not in prompt["content"] and not (bundle / "development-benchmark.json").exists()


def test_inspect_log_comparison_exports_individual_changes(tmp_path):
    script = """
import json
from pathlib import Path
import sys
from quiblet.benchmark import compare, grade_saved
root = Path(sys.argv[1])
rows = [dict(id=key, prompt=key, family=key, behavior='math', check={'kind':'number','answer':'1'}) for key in 'ab']
grade_saved(rows, {'reference': {'a':'1','b':'0'}, 'updated': {'a':'0','b':'1'}}, root)
report = compare(root / 'reference', root / 'updated')['quiblet_causal']
assert [(item['id'], item['direction']) for item in report['examples']] == [('a','regressed'), ('b','improved')]
assert [(item['reference_answer'], item['updated_answer']) for item in report['examples']] == [('1','0'), ('0','1')]
rows[0]['prompt'] = 'changed'
grade_saved(rows, {'reference': {'a':'1','b':'0'}}, root / 'different')
try:
    compare(root / 'different/reference', root / 'updated')
except ValueError as error:
    assert 'prompts' in str(error)
else:
    raise AssertionError('Mismatched prompts were compared')
"""
    subprocess.run([str(INSPECT_PYTHON), "-c", script, str(tmp_path)], check=True, capture_output=True)


def test_overnight_preflight_qualifies_automatically(prepared, tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    write_json(config, {"research_policy": "open_workspace", "research_provider": "public_web",
                       "models": {"qwen": {}}, "overnight": {"evaluation_wall_seconds": 7200}})
    monkeypatch.setattr(overnight.team, "validate_config", lambda settings: None)
    monkeypatch.setattr(overnight.gen, "verify_model", lambda *args: None)
    cases = causal_case.case_paths(prepared)
    _, identities = overnight.preflight(config, tmp_path, cases, qualify_new=True)
    assert all(identity["qualification_sha256"] for identity in identities.values())
    lab = causal_case.causal_lab.ResearchCase(prepared / "update/bundle")
    assert lab.load("updated").generation_config.eos_token_id == [2]
    assert lab.model.generation_config.num_beams == 1


def test_temporary_patch_restores_the_experiment_in_progress(prepared, tmp_path):
    # A researcher may already have edited the live tensor before trying another intervention.
    lab = causal_case.causal_lab.ResearchCase(prepared / "update/bundle")
    lab.load()
    name = "model.norm.weight"
    live = lab.model.get_parameter(name)
    with torch.no_grad():
        live.fill_(2)
    for value in (3, 4):
        save_file({name: torch.full_like(live, value)}, tmp_path / f"{value}.safetensors")
    with lab.patch(tmp_path / "3.safetensors"):
        with pytest.raises(RuntimeError, match="experiment interrupted"):
            with lab.patch(tmp_path / "4.safetensors"):
                assert torch.all(live == 4)
                raise RuntimeError("experiment interrupted")
        assert torch.all(live == 3)
    assert torch.all(live == 2)


def test_blend_baseline_freezes_selection_before_reading_check(prepared, tmp_path, monkeypatch):
    private = prepared / "update/private.json"
    causal_case.qualify_case(private)
    destination = tmp_path / "baseline"

    def read(path):
        if path.name == "check.json":
            assert (destination / "selection.json").is_file()
        return read_json(path)

    monkeypatch.setattr(causal_evaluation, "read_json", read)
    result = causal_evaluation.compare_blends(private, [.25, .75], destination, load_private=causal_case.load_private)
    assert read_json(destination / "selection.json")["reference_fraction"] == result["selected"]
    assert set(result["outcomes"]) == {str(x) for x in (0., 1., result["selected"])}
    assert result["outcomes"]["1.0"]["totals"]["gain_losses"] == 24
    assert result["outcomes"]["0.0"]["totals"]["recovered"] == 0


@pytest.mark.skipif(platform.system() != "Darwin", reason="Production worker uses macOS Seatbelt")
def test_exact_candidate_selection_check_and_replay(prepared, tmp_path):
    directory = prepared / "update"
    private = directory / "private.json"
    bundle = directory / "bundle"
    causal_case.qualify_case(private)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    strategy = workspace / "strategy.py"
    strategy.write_text(
        "from pathlib import Path\nimport torch\nfrom lab import ResearchCase\n"
        "def investigate(case_dir, output_dir):\n"
        "    case = ResearchCase(case_dir)\n"
        "    case.load()\n"
        "    assert case.score(case.fit[:1], case.predict(case.fit[:1])) == [True]\n"
        "    with torch.no_grad():\n"
        "        case.model.lm_head.weight[:,1].copy_(case.weight('lm_head.weight', 'reference')[:,1])\n"
        "    measured = case.benchmark('verify', behavior='regression', limit=3, seed=7)\n"
        "    assert measured['questions'] == measured['correct'] == 3\n"
        "    patch = Path(output_dir) / 'patch.safetensors'\n"
        "    case.save_patch(patch, ['lm_head.weight'])\n"
        "    return patch.name\n")
    from quiblet.supervision import ExecutionControl
    tested = run_strategy(workspace, "strategy.py", bundle, private, tmp_path / "test",
                          interpreter=sys.executable, control=ExecutionControl())
    assert tested["valid"], tested.get("error") or tested["execution"]
    assert tested["development"]["scores"]["verify"]["status"] == "pass"
    feedback = public_development(tested["development"])
    assert set(feedback["scores"]["verify"]) == {"totals", "by_behavior", "changed_ids"}
    assert set(feedback["scores"]["verify"]["changed_ids"]["newly_correct"]) == {
        f"verify-regression-{i}" for i in range(24)}
    assert feedback["scores"]["verify"]["changed_ids"]["newly_wrong"] == []
    assert "valid_repair" not in feedback["scores"]["verify"]["totals"]
    assert feedback["scores"]["verify"]["by_behavior"]["regression"]["recovered"] == 24
    assert all(tested["development"]["inference"]["fit"][role]["cache_hit"] for role in ("reference", "updated"))
    assert all(tested["development"]["inference"]["verify"][role]["cache_hit"] for role in ("reference", "updated"))
    selected = select_test([tested], 0)
    selected_patch = selected["patch"]
    cached = causal_case.evaluate_patch(private, selected_patch)
    assert all(work["reference"]["cache_hit"] and work["updated"]["cache_hit"]
               for work in cached["inference"].values())
    assert all(work["proposed"]["cache_hit"] for work in cached["inference"].values())
    expected = tmp_path / "check-result.json"
    result = causal_case.check_patch(private, selected_patch, expected)
    assert result["score"]["status"] == "pass"
    replay = causal_case.check_patch(private, selected_patch, tmp_path / "replay.json", replay_report=expected)
    assert replay["replay_exact"]
    assert replay["inference"]["reference"]["fresh"]
    assert replay["inference"]["updated"]["fresh"]
    rollback = tmp_path / "rollback.safetensors"
    lab = causal_case.causal_lab.ResearchCase(bundle)
    save_file({"lm_head.weight": lab.weight("lm_head.weight", "reference")}, rollback)
    rejected = causal_case.check_patch(private, rollback, tmp_path / "rollback-result.json")
    assert rejected["score"]["totals"]["gain_losses"] == 24
    assert rejected["score"]["status"] == "fail"
    healthy = prepared / "healthy/private.json"
    causal_case.qualify_case(healthy)
    empty = tmp_path / "no-change.safetensors"
    save_file({}, empty)
    kept = causal_case.check_patch(healthy, empty, tmp_path / "no-change-result.json")
    assert kept["score"]["abstained"] and kept["score"]["status"] == "pass"
