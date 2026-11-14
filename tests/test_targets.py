import hashlib
import shutil

import pytest
import torch

from quiblet.targets import TargetPair, validate_candidate


def tiny_pair():
    pair = TargetPair.__new__(TargetPair)
    pair.model = torch.nn.Linear(2, 1)
    pair.updated = {k: torch.ones_like(v) for k, v in pair.model.state_dict().items()}
    pair.reference = {k: torch.zeros_like(v) for k, v in pair.model.state_dict().items()}
    pair.model.load_state_dict(pair.updated)
    pair.device = torch.device("cpu")
    pair.blocks = ["classifier"]
    pair.intervention_seconds = 0
    return pair


def test_failure_restores_weights_rng_and_eval_mode():
    pair = tiny_pair()
    torch.manual_seed(17)
    rng = torch.get_rng_state().clone()
    with pytest.raises(RuntimeError, match="intentional"):
        with pair.intervention({"kind": "weights", "alpha": 0}):
            assert pair.model(torch.ones(1, 2)).item() == 0
            torch.rand(20)
            raise RuntimeError("intentional")
    assert torch.equal(rng, torch.get_rng_state())
    assert not pair.model.training
    for key, value in pair.model.state_dict().items():
        assert torch.equal(value, pair.updated[key])
    assert pair.model(torch.ones(1, 2)).item() == 3


def test_interpolation_never_changes_endpoint_storage():
    pair = tiny_pair()
    with pair.intervention({"kind": "weights", "alpha": 0.5}):
        assert pair.model(torch.ones(1, 2)).item() == 1.5
    assert all(torch.count_nonzero(v) == 0 for v in pair.reference.values())
    assert all(torch.equal(v, torch.ones_like(v)) for v in pair.updated.values())


@pytest.mark.parametrize("candidate", [
    {"kind": "weights", "alpha": float("nan")},
    {"kind": "weights", "alpha": float("inf")},
    {"kind": "weights", "alpha": True},
    {"kind": "weights", "alpha": 1, "blocks": {"unknown": 0}},
    {"kind": "weights", "alpha": 1, "path": "checker.json"},
    {"kind": "ensemble", "alpha": 1.5},
    {"kind": "ensemble", "alpha": 0.5, "blocks": {"classifier": 0}},
])
def test_invalid_interventions_fail_without_state_leak(candidate):
    pair = tiny_pair()
    with pytest.raises(ValueError):
        with pair.intervention(candidate):
            pytest.fail("invalid intervention executed")
    assert pair.model(torch.ones(1, 2)).item() == 3


def test_unknown_kind_rejected():
    with pytest.raises(ValueError):
        validate_candidate({"kind": "python", "alpha": 1}, ["classifier"])


def test_threshold_changes_decisions_without_fabricating_probabilities():
    from quiblet.runner import predictions, score_rows, intervened
    pair = tiny_pair()
    pair.healthy = False
    old = torch.tensor([[0.9, 0.1], [0.9, 0.1]])
    new = torch.tensor([[0.4, 0.6], [0.1, 0.9]])
    candidate = {"kind": "threshold", "threshold": 0.7}
    values = pair.predict(candidate, [], endpoints=(old, new))
    assert values is new
    assert predictions(values, candidate) == [0, 1]
    rows = [{"label": 0, "round": "1"}, {"label": 1, "round": "2"}]
    score = score_rows(rows, old, new, values, intervened=True, intervention=candidate)
    assert score["observed_pareto_improvement"]
    assert score["by_round"]["1"]["cohorts"]["regression"]["candidate_correct"] == 1
    pair.healthy = True
    assert intervened(pair, candidate)  # A serving change can affect a healthy model.


def test_half_threshold_preserves_argmax_despite_probability_roundoff():
    from quiblet.runner import predictions
    values = torch.tensor([[0.49999997, 0.5], [0.5, 0.49999997], [0.5, 0.5]])
    assert predictions(values, {"kind": "threshold", "threshold": 0.5}) == predictions(values)


@pytest.mark.parametrize("threshold", [True, 0, 1, -0.1, float("nan"), float("inf")])
def test_invalid_thresholds_rejected(threshold):
    with pytest.raises(ValueError):
        validate_candidate({"kind": "threshold", "threshold": threshold}, ["classifier"])


def test_failed_forward_work_is_counted():
    pair = tiny_pair()
    pair.execution = {"batch_size": 1}
    pair.forward_examples = pair.forward_tokens = 0
    pair.forward_seconds = 0

    class Batch(dict):
        def to(self, device):
            return self

    class Tokenizer:
        def pad(self, *args, **kwargs):
            return Batch(input_ids=torch.tensor([[0, 1]]))

    class FailingModel:
        def __call__(self, **kwargs):
            raise RuntimeError("failed target execution")

    pair.tokenizer, pair.model = Tokenizer(), FailingModel()
    with pytest.raises(RuntimeError, match="failed target"):
        pair.ordinary([{"input_ids": [0, 1]}])
    assert pair.forward_examples == 1
    assert pair.forward_tokens == 2


def relocated_artifacts(tmp_path):
    """Tiny opaque artifacts exercise identity checks without loading a model."""
    original = tmp_path / "original"
    original.mkdir()
    receipts = []
    models = {}
    for role in ("reference", "updated"):
        (original / role).mkdir()
        for filename, content in {
            "weights.bin": role.encode(),
            "config.json": b'{"model_type": "roberta"}',
            "vocab.json": b'{"token": 0}',
            "merges.txt": b"#version: 0.2\n",
        }.items():
            path = original / role / filename
            path.write_bytes(content)
            receipts.append({"file": str(path), "sha256": hashlib.sha256(content).hexdigest()})
        models[role] = {"weights": "weights.bin", "sha256": hashlib.sha256(role.encode()).hexdigest()}
    source = original / "source.csv"
    source.write_bytes(b"text,label\nfixture,nothate\n")
    receipts.append({"file": str(source), "sha256": hashlib.sha256(source.read_bytes()).hexdigest()})
    relocated = tmp_path / "relocated"
    shutil.copytree(original, relocated)
    pair = TargetPair.__new__(TargetPair)
    pair.directory = relocated
    pair.config = {"models": models}
    pair.manifest = {"acquisition": receipts}
    return pair, original


def test_valid_artifacts_verify_after_original_directory_is_removed(tmp_path):
    pair, original = relocated_artifacts(tmp_path)
    shutil.rmtree(original)
    pair._verify_artifacts()


@pytest.mark.parametrize("relative", ["updated/config.json", "source.csv"])
def test_changed_relocated_artifact_cannot_pass_via_valid_original(tmp_path, relative):
    pair, original = relocated_artifacts(tmp_path)
    (pair.directory / relative).write_bytes(b"changed after acquisition")
    assert (original / relative).is_file()
    with pytest.raises(ValueError, match="Artifact changed after preparation"):
        pair._verify_artifacts()


@pytest.mark.parametrize("relative", ["reference/config.json", "source.csv"])
def test_missing_relocated_artifact_cannot_pass_via_valid_original(tmp_path, relative):
    pair, original = relocated_artifacts(tmp_path)
    (pair.directory / relative).unlink()
    assert (original / relative).is_file()
    with pytest.raises(ValueError, match="Artifact changed after preparation"):
        pair._verify_artifacts()
