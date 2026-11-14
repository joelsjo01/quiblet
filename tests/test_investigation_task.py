"""Synthetic task/weight checks and real sandbox execution; no target downloads."""

import copy
import json
import platform
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pytest
import torch

from quiblet import head_repair as hr, investigation_task as task
from quiblet.cases import digest, read_json, write_json
from quiblet.runner import source_hashes
from quiblet.targets import TargetPair


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = torch.nn.Module()
        self.classifier.out_proj = torch.nn.Linear(2, 2)

    def forward(self, input_ids):
        return SimpleNamespace(logits=self.classifier.out_proj(input_ids))


class Batch(dict):
    def to(self, device):
        return Batch({key: value.to(device) for key, value in self.items()})


class ToyPair(TargetPair):
    def __init__(self, directory, *, device="cpu", healthy=False):
        self.manifest = read_json(Path(directory) / "manifest.json")
        self.config, self.device = self.manifest["config"], torch.device(device)
        self.execution, self.blocks = {"batch_size": 5}, ["classifier"]
        self.model = ToyModel().eval()
        with torch.no_grad():
            self.model.classifier.out_proj.weight.copy_(torch.tensor([[0., 0.], [1., 0.]]))
            self.model.classifier.out_proj.bias.zero_()
        self.updated = {key: value.clone() for key, value in self.model.state_dict().items()}
        self.reference = {key: value.clone() for key, value in self.updated.items()}
        if not healthy:
            self.reference["classifier.out_proj.weight"] = torch.tensor([[0., 0.], [0., 1.]])
        self.tokenizer = SimpleNamespace(pad=lambda items, **kwargs: Batch(
            input_ids=torch.tensor([i["values"] for i in items], dtype=torch.float32)))
        self.healthy, self.parameter_count = healthy, 6
        self.load_seconds = self.forward_seconds = self.intervention_seconds = 0.0
        self.forward_examples = self.forward_tokens = 0

    def inputs(self, rows):
        self.tokenization = {"fixture": True}
        return [{"values": row["values"]} for row in rows]


def trusted_strategy(source, handler, **limits):
    """Test adapter only; production always calls the OS-isolated runner."""
    calls = []
    class API:
        def request(self, method, args):
            result = handler(method, args)
            calls.append({"method": method, "args": copy.deepcopy(args), "result": copy.deepcopy(result)})
            return result
        def describe(self):
            return self.request("describe", {})
        def examples(self, indices):
            return self.request("examples", {"indices": indices})
        def evaluate(self, candidate, indices=None):
            return self.request("evaluate", {"candidate": candidate, **({"indices": indices} if indices is not None else {})})
    namespace = {}
    exec(compile(source, "fixture-policy", "exec"), namespace)
    try:
        candidate = namespace["investigate"](API())
        return {"status": "ok", "candidate": candidate, "calls": calls, "elapsed_seconds": 0.0, "stderr": ""}
    except Exception as error:
        return {"status": "error", "candidate": None, "calls": calls, "error": str(error), "elapsed_seconds": 0.0, "stderr": ""}


@pytest.fixture
def fixture(tmp_path):
    case = tmp_path / "case"
    case.mkdir()
    kinds = [(1, [-.2, 1.]), (1, [1., -.1]), (0, [-1., -1.]), (1, [1., 1.])]
    rows = [{"id": f"{g}-{i}", "group": f"g-{g}", "text": "valid fixture text",
             "label": label, "values": values, "round": "fixture", "functionality": f"kind-{i}"}
            for g in range(8) for i, (label, values) in enumerate(kinds)]
    check_rows = [{**r, "id": "check-" + r["id"], "group": "check-" + r["group"]} for r in rows[:8]]
    for name, values in (("discovery", rows), ("check", check_rows)):
        write_json(case / f"{name}.json", values)
    write_json(case / "manifest.json", {"config": {"case_id": "fixture", "case_group": "fixture-family"},
                                         "partition_sha256": {name: digest(case / f"{name}.json") for name in ("discovery", "check")}})
    config_path = tmp_path / "config.json"
    config = read_json("configs/head_repair.json")
    config["solver"]["max_sweeps"] = 100
    write_json(config_path, config)
    archive = tmp_path / "source.zip"
    with ZipFile(archive, "w") as target:
        for name in source_hashes():
            target.write(name, name)
        target.writestr("configs/head_repair.json", config_path.read_bytes())
    with ExitStack() as stack:
        stack.enter_context(patch.object(hr, "TargetPair", ToyPair))
        stack.enter_context(patch.object(task, "TargetPair", ToyPair))
        stack.enter_context(patch.object(task, "HISTORICAL_ARCHIVE_SHA256", digest(archive)))
        study = tmp_path / "head"
        hr.discover(case, study, config_path)
        exported = tmp_path / "export"
        task.export_task(study, exported, source_archive=archive)
        yield SimpleNamespace(root=tmp_path, case=case, study=study, exported=exported, archive=archive,
                              rows=rows, check_rows=check_rows, config=config_path)


def invoke(fixture, source, name="episode"):
    with patch.object(task, "run_strategy", trusted_strategy):
        return task.run(source, fixture.exported, fixture.root / name, context={"fixture_prompt": task.TASK_API})


def full_source():
    return Path("strategies/investigate_full.py").read_text()


def test_export_archive_identity_and_no_check_data_access(fixture):
    original_read = Path.read_text
    forbidden = {fixture.case / "check.json", fixture.study / "check.json", fixture.study / "patches.npz"}
    def guarded(path, *args, **kwargs):
        if path in forbidden:
            raise AssertionError("Forbidden check/prior-patch input")
        return original_read(path, *args, **kwargs)
    with patch.object(Path, "read_text", guarded):
        exported = task.export_task(fixture.study, fixture.root / "second-export", source_archive=fixture.archive)
    assert exported["origin"]["source_archive_sha256"] == digest(fixture.archive)
    assert "selected_id" not in json.dumps(exported)
    data = read_json(fixture.root / "second-export" / "data.json")
    assert all(not r["id"].startswith("check-") for r in data["fit_rows"])
    with patch.object(task, "HISTORICAL_ARCHIVE_SHA256", "0" * 64), pytest.raises(ValueError, match="archive"):
        task.export_task(fixture.study, fixture.root / "bad-export", source_archive=fixture.archive)


def test_api_indexes_only_fit_and_verify_returns_no_examples(fixture):
    backend = task.InvestigationTask(fixture.exported)
    description = backend.handle("describe", {})
    assert "candidate_family" not in description["solver"] and "selection" not in description["solver"]
    rows = backend.handle("examples", {"indices": [0, 1]})["examples"]
    assert [r["index"] for r in rows] == [0, 1]
    assert "text" in rows[0] and "feature_norm" in rows[0]
    features = backend.handle("evaluate", {"candidate": {"op": "features"}, "indices": [0, 1]})
    np.testing.assert_array_equal([r["features"] for r in features["examples"]], backend.raw["fit_features"][:2])
    with pytest.raises(ValueError):
        backend.handle("examples", {"indices": [description["n_fit"]]})
    with pytest.raises(ValueError):
        backend.handle("evaluate", {"candidate": {"op": "features"}, "indices": [0, 1, 2]})
    checked = backend.handle("evaluate", {"candidate": {"op": "verify", "patch_id": "unchanged"}})
    assert set(checked) == {"patch_id", "fit", "verification", "patch_norm", "cache_hit"}
    assert set(checked["verification"]) == {"n", "recovered", "regressions", "gain_losses", "both_correct_losses", "losses", "correct", "prediction_changes"}


@pytest.mark.parametrize("candidate", [
    {"op": "check"}, {"op": "fit", "repair_ids": [], "protect_ids": []},
    {"op": "fit", "repair_ids": [True], "protect_ids": []},
    {"op": "fit", "repair_ids": [999999], "protect_ids": []},
    {"op": "fit", "repair_ids": [0], "protect_ids": [], "max_sweeps": 1},
    {"op": "verify", "patch_id": "p999"}, {"op": "verify", "patch_id": 0},
])
def test_invalid_actions_fail_closed(fixture, candidate):
    backend = task.InvestigationTask(fixture.exported)
    with pytest.raises((ValueError, TypeError)):
        backend.handle("evaluate", {"candidate": candidate})


def test_full_baseline_reconstructs_historical_weights_and_program_selects(fixture):
    episode = invoke(fixture, full_source())
    assert episode["status"] == "ok" and episode["selected_id"] != "unchanged"
    assert episode["execution"]["candidate"] == {"patch_id": episode["selected_id"]}
    old = read_json(fixture.study / "study.json")
    old_patches = task.arrays(fixture.study / "patches.npz")
    new = task.arrays(fixture.root / "episode" / "selected.npz")
    np.testing.assert_array_equal(new["weight"], old_patches["weights"][old["selected_id"]])
    np.testing.assert_array_equal(new["bias"], old_patches["biases"][old["selected_id"]])
    assert episode["incremental_costs"]["fit_requests"] == len(old["fit_regression_indices"]) + 1
    assert episode["incremental_costs"]["numerical_fit_seconds"] <= episode["incremental_costs"]["fit_handler_seconds_inclusive"]
    checked = task.check_episode(fixture.root / "episode", fixture.root / "checked.json")
    assert checked["scores"]["selected"]["observed_pareto_improvement"]
    replay = task.check_episode(fixture.root / "episode", fixture.root / "replayed.json", replay_report=fixture.root / "checked.json")
    assert replay["replay_exact"] and replay["scores"] == checked["scores"]
    assert checked["total_costs"]["forward_examples"] == 3 * len(fixture.check_rows) + 4 * 8
    with pytest.raises(FileExistsError):
        task.check_episode(fixture.root / "episode", fixture.root / "another-check.json")


def test_host_keeps_program_abstention_despite_available_success(fixture):
    source = full_source().replace('return {"patch_id": selected}', 'return {"patch_id": "unchanged"}')
    episode = invoke(fixture, source)
    assert any(p["fit"]["recovered"] for key, p in episode["patches"].items() if key != "unchanged")
    assert episode["selected_id"] == "unchanged"
    checked = task.check_episode(fixture.root / "episode", fixture.root / "checked.json")
    assert checked["scores"]["selected"]["abstained"]
    assert not checked["scores"]["selected"]["observed_pareto_improvement"]


def test_host_preserves_valid_damaging_choice_for_independent_check(fixture):
    manifest = read_json(fixture.case / "manifest.json")
    for partition in ("discovery", "check"):
        path = fixture.case / f"{partition}.json"
        rows = read_json(path)
        for row in rows:
            if row["label"] == 0:
                row["values"] = [-.1, 0.]
        write_json(path, rows)
        manifest["partition_sha256"][partition] = digest(path)
    write_json(fixture.case / "manifest.json", manifest)
    head_study, case = fixture.root / "fragile-head", fixture.root / "fragile-export"
    hr.discover(fixture.case, head_study, fixture.config)
    task.export_task(head_study, case, source_archive=fixture.archive)
    source = """
def investigate(api):
    d = api.describe()
    p = api.evaluate({'op':'fit','repair_ids':[d['regression_ids'][0]],'protect_ids':[]})
    if p['patch_id'] is None or p['fit']['losses'] == 0:
        raise RuntimeError('fixture must yield a valid damaging patch')
    return {'patch_id':p['patch_id']}
"""
    episode = fixture.root / "damaging"
    with patch.object(task, "run_strategy", trusted_strategy):
        result = task.run(source, case, episode)
    assert result["status"] == "ok" and result["selected_id"] != "unchanged"
    assert result["selected_fit"]["losses"] > 0
    checked = task.check_episode(episode, fixture.root / "damaging-check.json")
    assert checked["scores"]["selected"]["both_correct_losses"] > 0
    assert not checked["scores"]["selected"]["observed_pareto_improvement"]


def test_uncreated_submission_and_unavailable_sandbox_never_fall_back(fixture):
    episode = invoke(fixture, "def investigate(api): return {'patch_id':'p1'}")
    assert episode["status"] == "invalid_submission" and episode["selected_id"] is None
    with pytest.raises(ValueError):
        task.check_episode(fixture.root / "episode", fixture.root / "checked.json")
    with patch("quiblet.sandbox.platform.system", return_value="Linux"):
        failed = task.run("def investigate(api): return {'patch_id':'unchanged'}", fixture.exported, fixture.root / "unavailable")
    assert failed["status"] == "sandbox_unavailable" and failed["selected_id"] is None


def test_fit_resets_original_weights_and_duplicate_requests_consume_budget(fixture):
    backend = task.InvestigationTask(fixture.exported)
    repair = [backend.regressions[0]]
    first = backend.fit(repair, backend.protected)
    w = backend.patches[first["attempt_id"]]["weight"].copy()
    again = backend.fit(repair, list(reversed(backend.protected)))
    assert again["cache_hit"] and again["patch_id"] == first["patch_id"]
    assert backend.costs["fits_executed"] == 1 and backend.costs["fit_requests"] == 2
    np.testing.assert_array_equal(w, backend.patches[first["attempt_id"]]["weight"])
    for _ in range(backend.limit - 2):
        backend.fit(repair, backend.protected)
    with pytest.raises(ValueError, match="budget"):
        backend.fit(repair, backend.protected)


def test_failed_numerical_attempt_is_recorded(fixture):
    backend = task.InvestigationTask(fixture.exported)
    with patch.object(hr, "hildreth", side_effect=ValueError("fixture numerical failure")), pytest.raises(ValueError):
        backend.fit([backend.regressions[0]], [])
    assert backend.attempts[0]["status"] == "failed"
    assert backend.costs["fits_executed"] == 1 and backend.costs["fit_requests"] == 1
    assert backend.costs["numerical_fit_seconds"] > 0


def test_numerical_acquisition_baseline_is_bounded(fixture):
    report = invoke(fixture, Path("strategies/investigate_margin.py").read_text())
    assert report["status"] == "ok"
    assert report["incremental_costs"]["fit_requests"] <= report["protocol"]["budgets"]["fits"]
    assert report["incremental_costs"]["verify_requests"] <= report["protocol"]["budgets"]["verifies"]
    assert report["incremental_costs"]["examples_returned"] == len(task.load_task(fixture.exported)[1]["fit_rows"])


def test_changed_selected_patch_cannot_reach_live_check(fixture):
    invoke(fixture, full_source())
    path = fixture.root / "episode" / "selected.npz"
    path.write_bytes(path.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="artifact changed"):
        task.check_episode(fixture.root / "episode", fixture.root / "checked.json")


def test_healthy_task_abstains_without_fitting(fixture):
    healthy = fixture.root / "healthy-head"
    hr.discover(fixture.case, healthy, fixture.config, healthy=True)
    exported = fixture.root / "healthy-export"
    task.export_task(healthy, exported, source_archive=fixture.archive)
    for name in ("investigate_full", "investigate_margin"):
        with patch.object(task, "run_strategy", trusted_strategy):
            report = task.run(Path(f"strategies/{name}.py").read_text(), exported, fixture.root / name)
        assert report["status"] == "ok" and report["selected_id"] == "unchanged"
        assert report["incremental_costs"]["fits_executed"] == 0


@pytest.mark.skipif(platform.system() != "Darwin", reason="macOS sandbox required")
def test_actual_sandbox_runs_adaptive_program_and_blocks_files(fixture):
    source = f"""
def investigate(api):
    try:
        open({str(fixture.case / 'check.json')!r}).read()
        raise RuntimeError('private data escaped')
    except PermissionError:
        pass
    description = api.describe()
    observed = api.examples([description['regression_ids'][0]])
    if observed['examples'][0]['updated_prediction'] == observed['examples'][0]['label']:
        raise RuntimeError('bad cohort')
    return {{'patch_id':'unchanged'}}
"""
    result = task.run(source, fixture.exported, fixture.root / "sandbox")
    if result["status"] == "sandbox_unavailable" and "sandbox_apply" in result["execution"].get("stderr", ""):
        pytest.skip("OS disallows nested sandbox")
    assert result["status"] == "ok", result.get("execution")
    assert result["selected_id"] == "unchanged" and result["incremental_costs"]["calls"] == 2
