"""Consequential numerical, isolation and live-patch checks; no checkpoints."""

from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from quiblet import head_repair as hr
from quiblet.cases import read_json, write_json, digest
from quiblet.contrast import partition
from quiblet.targets import TargetPair, tensor_digest


def config():
    result = read_json("configs/head_repair.json")
    result["solver"]["max_sweeps"] = 100
    return result


@pytest.mark.parametrize("a,b,expected", [
    ([[1, 0], [0, 1], [-1, 1]], [1, 2, .5], [1, 2]),
    ([[1, 0], [1, 1]], [1, 3], [1.5, 1.5]),
    ([[1, 0], [0, 1]], [-1, -2], [0, 0]),
])
def test_hildreth_known_minimum_and_independent_kkt(a, b, expected):
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    delta, dual, report = hr.hildreth(a, b, max_sweeps=1000, primal_tolerance=1e-9, kkt_tolerance=1e-8)
    assert report["status"] == "converged"
    np.testing.assert_allclose(delta, expected, atol=1e-7)
    assert (dual >= 0).all()
    assert (a @ delta - b).min() >= -1e-9
    np.testing.assert_allclose(delta, a.T @ dual, atol=1e-8)
    np.testing.assert_allclose(dual * (a @ delta - b), 0, atol=1e-7)
    assert report["coordinate_updates"] == report["sweeps"] * len(a)


def test_nonconvergence_is_unresolved_not_infeasibility():
    delta, dual, report = hr.hildreth([[1.], [-1.]], [1., 1.], max_sweeps=5,
                                     primal_tolerance=1e-8, kkt_tolerance=1e-7)
    assert report["status"] == "iteration_limit"
    assert report["primal_residual"] > 0
    assert report["sweeps"] == 5
    assert np.isfinite(delta).all() and np.isfinite(dual).all()


@pytest.mark.parametrize("a,b", [([[0.]], [1.]), ([[float('nan')]], [1.]), ([[1.]], [float('inf')]),
                                      ([[1., 2.]], [1., 2.]), ([], [])])
def test_solver_rejects_invalid_constraints(a, b):
    with pytest.raises(ValueError):
        hr.hildreth(a, b, max_sweeps=3, primal_tolerance=1e-8, kkt_tolerance=1e-7)


def logits(predictions):
    return np.array([[1., 0.] if p == 0 else [0., 1.] for p in predictions], dtype=np.float32)


def test_full_preservation_feature_rank_does_not_preclude_decision_repair():
    features = np.array([[1., 0.], [-1., -1.], [-.2, 1.]], dtype=np.float32)
    weight = np.array([[0., 0.], [1., 0.]], dtype=np.float32)
    bias = np.zeros(2, dtype=np.float32)
    labels = np.array([1, 0, 1])
    updated = hr.head_logits(features, weight, bias)
    candidates, patches, reg, protected = hr.fit_candidates(features, labels, logits(labels), updated, weight, bias, config())
    assert np.linalg.matrix_rank(features[protected]) == 2
    assert reg == [2]
    assert len(candidates) == 3  # unchanged, joint and the one single, all declared
    assert candidates[1]["fit_eligible"]
    assert candidates[1]["fit"]["observed_pareto_improvement"]
    assert not np.array_equal(patches["weights"][1], weight)


def test_single_repairs_survive_when_joint_problem_does_not_converge():
    features = np.array([[1.], [-1.], [2.]], dtype=np.float32)
    weight, bias = np.array([[0.], [1.]], dtype=np.float32), np.zeros(2, dtype=np.float32)
    labels = np.array([0, 1, 1])
    settings = config()
    settings["solver"]["max_sweeps"] = 1000
    candidates, patches, reg, protected = hr.fit_candidates(
        features, labels, logits(labels), hr.head_logits(features, weight, bias), weight, bias, settings)
    assert reg == [0, 1] and protected == [2]
    assert candidates[1]["solver"]["status"] == "iteration_limit"
    assert not candidates[1]["fit_eligible"]
    assert all(c["fit_eligible"] and c["fit"]["observed_pareto_improvement"] for c in candidates[2:])
    assert len(patches["weights"]) == 4


def test_feasible_at_limit_is_admitted_without_claiming_minimum_norm():
    settings = config()
    settings["solver"]["max_sweeps"] = 1
    features = np.array([[-2.], [2.], [1.]], dtype=np.float32)
    labels = np.array([0, 1, 1], dtype=np.uint8)
    weight, bias = np.zeros((2, 1), dtype=np.float32), np.zeros(2, dtype=np.float32)
    candidates, patches, _, _ = hr.fit_candidates(
        features, labels, logits(labels), hr.head_logits(features, weight, bias), weight, bias, settings)
    joint = candidates[1]
    assert joint["solver"]["status"] == "iteration_limit"
    assert joint["solver"]["complementarity_residual"] > settings["solver"]["kkt_tolerance"]
    assert joint["fit_status"] == "feasible_at_limit" and joint["fit_eligible"]
    assert joint["deployed_primal_residual"] <= settings["deployed_margin_tolerance"]
    values = hr.head_logits(features, patches["weights"][1], patches["biases"][1])
    np.testing.assert_array_equal(values.argmax(1), labels)


def test_selection_rejects_gain_losses_and_nonconvergence_and_abstains_at_zero():
    base = hr.score([1, 1], logits([1, 0]), logits([0, 1]), logits([0, 1]), False)
    recovery = hr.score([1, 1], logits([1, 0]), logits([0, 1]), logits([1, 1]))
    bad = hr.score([1, 1], logits([1, 0]), logits([0, 1]), logits([1, 0]))
    candidates = [dict(id=0, patch_norm=0, fit=base, verify=base, fit_eligible=True),
                  dict(id=1, patch_norm=.1, fit=recovery, verify=bad, fit_eligible=True),
                  dict(id=2, patch_norm=.01, fit=recovery, verify=recovery, fit_eligible=False),
                  dict(id=3, patch_norm=.3, fit=recovery, verify=recovery, fit_eligible=True),
                  dict(id=4, patch_norm=.2, fit=recovery, verify=recovery, fit_eligible=True),
                  dict(id=5, patch_norm=.2, fit=recovery, verify=recovery, fit_eligible=True)]
    assert hr.select_candidate(candidates) == 4
    assert hr.select_candidate([dict(c, fit=base, verify=base) for c in candidates]) == 0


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


class Tokenizer:
    def pad(self, items, **kwargs):
        return Batch(input_ids=torch.tensor([item["values"] for item in items], dtype=torch.float32))


class ToyPair(TargetPair):
    """Real Linear module and inherited accounting/intervention; no downloads."""
    def __init__(self, directory, *, device="cpu", healthy=False):
        self.manifest = read_json(Path(directory) / "manifest.json")
        self.config = self.manifest["config"]
        self.execution = {"batch_size": 5}
        self.device = torch.device(device)
        self.model = ToyModel().eval()
        with torch.no_grad():
            self.model.classifier.out_proj.weight.copy_(torch.tensor([[0., 0.], [1., 0.]]))
            self.model.classifier.out_proj.bias.zero_()
        self.updated = {k: v.clone() for k, v in self.model.state_dict().items()}
        self.reference = {k: v.clone() for k, v in self.updated.items()}
        if not healthy:
            self.reference["classifier.out_proj.weight"] = torch.tensor([[0., 0.], [0., 1.]])
        self.healthy = healthy
        self.blocks = ["classifier"]
        self.tokenizer = Tokenizer()
        self.load_seconds = self.forward_seconds = self.intervention_seconds = 0.0
        self.forward_examples = self.forward_tokens = 0
        self.parameter_count = 6

    def inputs(self, rows):
        self.tokenization = {"fixture": True}
        return [{"values": row["values"]} for row in rows]


@pytest.fixture
def fixture(tmp_path):
    directory = tmp_path / "case"
    directory.mkdir()
    kinds = [(1, [-.2, 1.]), (1, [1., -.1]), (0, [-1., -1.]), (1, [1., 1.])]
    rows = [{"id": f"{g}-{j}", "group": f"group-{g}", "text": "fixture",
             "label": label, "values": values, "round": "fixture"}
            for g in range(8) for j, (label, values) in enumerate(kinds)]
    check_rows = [{**r, "id": "check-" + r["id"], "group": "check-" + r["group"]} for r in rows[:8]]
    for name, values in (("discovery", rows), ("check", check_rows)):
        write_json(directory / f"{name}.json", values)
    write_json(directory / "manifest.json", {"config": {"case_id": "fixture", "case_group": "fixture-family"},
        "partition_sha256": {name: digest(directory / f"{name}.json") for name in ("discovery", "check")}})
    cfg = tmp_path / "config.json"
    write_json(cfg, config())
    with ExitStack() as stack:
        stack.enter_context(patch.object(hr, "TargetPair", ToyPair))
        stack.enter_context(patch.object(hr, "source_hashes", lambda: {"fixture": "frozen"}))
        stack.enter_context(patch.object(hr, "environment", lambda: {"fixture": "1"}))
        yield directory, tmp_path / "study", cfg, rows, check_rows


def test_patch_exception_restores_weights_rng_mode_and_endpoint_storage(fixture):
    directory, _, _, rows, _ = fixture
    pair = ToyPair(directory)
    original = tensor_digest(pair.model.state_dict())
    endpoint = tensor_digest(pair.updated)
    cpu_rng = torch.get_rng_state().clone()
    with pytest.raises(RuntimeError, match="intentional"):
        with hr.head_patch(pair, np.array([[0., 0.], [2., 3.]], dtype=np.float32), np.array([1., -1.], dtype=np.float32)):
            assert tensor_digest(pair.model.state_dict()) != original
            torch.rand(8)
            raise RuntimeError("intentional")
    assert tensor_digest(pair.model.state_dict()) == original == endpoint == tensor_digest(pair.updated)
    assert torch.equal(cpu_rng, torch.get_rng_state())
    assert not pair.model.training


def test_feature_hook_is_exact_and_removed_after_exception(fixture):
    directory, _, _, rows, _ = fixture
    pair = ToyPair(directory)
    features, values = hr.extract_features(pair, pair.inputs(rows))
    module = hr.head(pair)
    np.testing.assert_array_equal(values, hr.head_logits(features, module.weight.detach().numpy(), module.bias.detach().numpy()))
    assert not module._forward_pre_hooks
    with patch.object(pair, "ordinary", side_effect=RuntimeError("failed forward")):
        with pytest.raises(RuntimeError):
            hr.extract_features(pair, pair.inputs(rows))
    assert not module._forward_pre_hooks


def test_full_workflow_keeps_check_separate_freezes_fit_and_replays(fixture):
    directory, study, cfg, rows, check_rows = fixture
    original_read = Path.read_text
    seen_fit = []
    original_fit, original_select = hr.fit_candidates, hr.select_candidate
    def protected_read(path, *args, **kwargs):
        if path.resolve() == (directory / "check.json").resolve():
            raise AssertionError("Discovery read CHECK")
        return original_read(path, *args, **kwargs)
    def fitting(features, labels, *args):
        seen_fit.append((features.copy(), labels.copy()))
        return original_fit(features, labels, *args)
    def selecting(candidates):
        frozen = read_json(study / "fit-candidates.json")
        assert all("verify" not in c for c in frozen["candidates"])
        assert digest(study / "patches.npz") == frozen["patches_sha256"]
        return original_select(candidates)
    with patch.object(Path, "read_text", protected_read), patch.object(hr, "fit_candidates", fitting), patch.object(hr, "select_candidate", selecting):
        result = hr.discover(directory, study, cfg)
    fit, verify = partition(rows)
    np.testing.assert_array_equal(seen_fit[0][0], np.array([rows[i]["values"] for i in fit], dtype=np.float32))
    np.testing.assert_array_equal(seen_fit[0][1], [rows[i]["label"] for i in fit])
    assert result["phase"] == "complete" and result["selected_id"] > 0
    assert len(result["candidates"]) == result["candidate_bound"] == 2 + len(result["fit_regression_indices"])
    assert result["total_costs"]["forward_examples"] == 3 * len(rows) + 4 * 8
    assert sum(c["forward_examples"] for c in result["cost_phases"].values()) == result["total_costs"]["forward_examples"]
    assert result["selected_live_comparison"]["prediction_changes"] == 0
    checked = hr.check(study, study / "check.json")
    assert checked["scores"]["selected"]["observed_pareto_improvement"]
    assert checked["total_costs"]["forward_examples"] == 3 * len(check_rows) + 4 * 8
    replay = hr.check(study, study / "replay.json", replay_report=study / "check.json")
    assert replay["replay_exact"]
    assert replay["scores"] == checked["scores"]
    with pytest.raises(FileExistsError, match="CHECK already"):
        hr.check(study, study / "second-check.json")


def test_healthy_control_makes_no_candidates_or_false_claims(fixture):
    directory, study, cfg, _, _ = fixture
    result = hr.discover(directory, study, cfg, healthy=True)
    assert result["selected_id"] == 0 and len(result["candidates"]) == 1
    assert result["numerical_coordinate_updates"] == 0
    checked = hr.check(study, study / "check.json")
    assert checked["scores"]["selected"]["abstained"]
    assert not checked["scores"]["selected"]["observed_pareto_improvement"]
    assert checked["scores"]["selected"]["prediction_changes"] == 0


@pytest.mark.parametrize("filename", ["patches.npz", "features.npz", "selection.json", "fit-candidates.json", "protocol.json"])
def test_changed_artifact_is_rejected_before_check(fixture, filename):
    directory, study, cfg, _, _ = fixture
    hr.discover(directory, study, cfg)
    path = study / filename
    path.write_bytes(path.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="Changed study artifact"):
        hr.check(study, study / "check.json")
    assert not (study / "check-registration.json").exists()


def test_failed_execution_retains_attempted_costs(fixture):
    directory, study, cfg, _, _ = fixture
    old = ToyModel.forward
    calls = 0
    def failing(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("intentional target failure")
        return old(self, *args, **kwargs)
    with patch.object(ToyModel, "forward", failing), pytest.raises(RuntimeError):
        hr.discover(directory, study, cfg)
    result = read_json(study / "study.json")
    assert result["phase"] == "failed"
    assert result["total_costs"]["forward_examples"] == 10
    assert result["total_costs"]["padded_tokens"] == 20
