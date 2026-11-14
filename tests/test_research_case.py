"""Synthetic full-parameter research kits/checking; no real targets or downloads."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from quiblet import research_case as rc
from quiblet.cases import digest, read_json, write_json
from quiblet.contrast import partition
from quiblet.targets import TargetPair, tensor_digest


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.body = torch.nn.Linear(2, 2, bias=False)
        self.classifier = torch.nn.Module()
        self.classifier.out_proj = torch.nn.Linear(2, 2)
        self.register_buffer("fixed", torch.ones(1))
        self.register_buffer("positions", torch.arange(2), persistent=False)
        with torch.no_grad():
            self.body.weight.copy_(torch.eye(2))
            self.classifier.out_proj.weight.copy_(torch.tensor([[0., 0.], [1., 0.]]))
            self.classifier.out_proj.bias.zero_()

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(logits=self.classifier.out_proj(self.body(input_ids)))


class Pair(TargetPair):
    def __init__(self, directory, *, device="cpu", healthy=False):
        self.manifest = read_json(Path(directory) / "manifest.json")
        self.config = self.manifest["config"]
        self.device = torch.device(device)
        self.model = Model().eval()
        self.updated = {k: v.clone() for k, v in self.model.state_dict().items()}
        self.reference = {k: v.clone() for k, v in self.updated.items()}
        if not healthy:
            self.reference["classifier.out_proj.weight"] = torch.tensor([[0., 0.], [0., 1.]])
        self.healthy, self.blocks = healthy, ["classifier"]
        self.forward_examples = self.forward_tokens = 0
        self.forward_seconds = self.intervention_seconds = self.load_seconds = 0.
        self.parameter_count = sum(v.numel() for v in self.model.parameters())

    def inputs(self, rows):
        return [r["values"] for r in rows]

    def ordinary(self, inputs):
        self.forward_examples += len(inputs)
        with torch.no_grad():
            return self.model(torch.tensor(inputs, dtype=torch.float32)).logits


@pytest.fixture
def kit(tmp_path, monkeypatch):
    source, discovery = tmp_path / "source", tmp_path / "discovery"
    source.mkdir(); discovery.mkdir()
    kinds = [(1, [-.2, 1.]), (1, [1., -.1]), (0, [-1., -1.]), (1, [1., 1.])]
    rows = [{"id": f"{g}-{i}", "group": str(g), "text": json.dumps(values), "label": label,
             "values": values, "functionality": f"kind-{i}"}
            for g in range(12) for i, (label, values) in enumerate(kinds)]
    check = [{**r, "id": "check-" + r["id"], "group": "check-" + r["group"]} for r in rows[:8]]
    for name, values in (("discovery", rows), ("check", check)):
        write_json(source / (name + ".json"), values)
    models = {}
    for role in ("reference", "updated"):
        path = source / role
        path.mkdir()
        state = Model().state_dict()
        if role == "reference": state["classifier.out_proj.weight"] = torch.tensor([[0., 0.], [0., 1.]])
        torch.save(state, path / "pytorch_model.bin")
        write_json(path / "config.json", {"model_type": "fixture"})
        write_json(path / "tokenizer_config.json", {"fixture": True})
        models[role] = {"repo": "fixture/" + role, "revision": "a" * 40,
                        "weights": "pytorch_model.bin", "sha256": digest(path / "pytorch_model.bin")}
    manifest = {"config": {"case_id": "fixture", "models": models, "execution": {
        "seed": 1729, "batch_size": 8, "max_length": 512, "attention": "eager"}},
        "partition_sha256": {name: digest(source / (name + ".json")) for name in ("discovery", "check")}}
    write_json(source / "manifest.json", manifest)
    pair = Pair(source)
    fit, verify = partition(rows)
    raw = {part + "_labels": np.array([rows[i]["label"] for i in ids]) for part, ids in (("fit", fit), ("verify", verify))}
    raw["fixture"] = np.arange(3)
    np.savez(discovery / "assets.npz", **raw)
    task = {"data_directory": str(source), "manifest_sha256": digest(source / "manifest.json"),
            "updated_state_sha256": tensor_digest(pair.model.state_dict()), "healthy": False,
            "case_id": "fixture", "case_group": "fixture-lineage", "device": "cpu",
            "config": {"logit_tolerance": {"atol": 1e-6, "rtol": 1e-6}}, "shared_acquisition": {"seconds": 3.}}
    data = {"fit_rows": [rows[i] for i in fit], "verify_groups": [rows[i]["group"] for i in verify]}
    write_json(discovery / "task.json", task)
    monkeypatch.setattr(rc, "TargetPair", Pair)
    monkeypatch.setattr(rc, "load_task", lambda directory: (task, data, raw))
    prepared = rc.prepare_case(discovery, tmp_path / "kit")
    return SimpleNamespace(root=tmp_path, source=source, discovery=discovery, task=task, data=data,
                           raw=raw, prepared=prepared, bundle=Path(prepared["bundle"]),
                           private=Path(prepared["private_manifest"]), rows=rows, check=check)


def patch_file(kit, values=None, name="patch"):
    path = kit.root / (name + ".safetensors")
    save_file({} if values is None else values, path)
    return path


def test_bundle_only_development_and_copies(kit, monkeypatch):
    info = read_json(kit.bundle / "case.json")
    assert not any("check" in name.lower() for name in info["files"])
    assert "data_directory" not in info
    assert str(kit.source) not in (kit.bundle / "case.json").read_text()
    assert len(read_json(kit.bundle / "fit.json")) + len(read_json(kit.bundle / "verify.json")) == len(kit.rows)
    assert not {r["group"] for r in read_json(kit.bundle / "fit.json")} & {r["group"] for r in read_json(kit.bundle / "verify.json")}
    assert (kit.bundle / "updated/pytorch_model.bin").stat().st_ino != (kit.source / "updated/pytorch_model.bin").stat().st_ino
    original = rc.load_partition
    def guard(directory, part, manifest):
        assert part != "check"
        return original(directory, part, manifest)
    monkeypatch.setattr(rc, "load_partition", guard)
    rc.prepare_case(kit.discovery, kit.root / "second")
    with pytest.raises(FileExistsError): rc.prepare_case(kit.discovery, kit.root / "kit")


@pytest.mark.parametrize("values", [
    {"unknown": torch.zeros(1)}, {"fixed": torch.zeros(1)},
    {"body.weight": torch.zeros(3, 2)}, {"body.weight": torch.zeros(2, 2, dtype=torch.float64)},
    {"body.weight": torch.full((2, 2), float("nan"))},
    {"body.weight": torch.full((2, 2), float("inf"))},
])
def test_reject_invalid_parameter_data(kit, values):
    with pytest.raises(ValueError): rc.validate_patch(kit.bundle, patch_file(kit, values))


def test_empty_patch_healthy_unchanged_and_source_guard(kit):
    patch = patch_file(kit)
    assert rc.validate_patch(kit.bundle, patch)["empty"]
    report = rc.evaluate_patch(kit.private, patch)
    assert all(s["abstained"] and s["losses"] == s["recovered"] == 0 for s in report["scores"].values())
    private = read_json(kit.private)
    private["source_sha256"]["research_case.py"] = "bad"
    write_json(kit.private, private)
    with pytest.raises(ValueError, match="source changed"): rc.evaluate_patch(kit.private, patch)


def test_healthy_reference_is_the_updated_checkpoint(kit):
    kit.task["healthy"] = True
    prepared = rc.prepare_case(kit.discovery, kit.root / "healthy")
    bundle = Path(prepared["bundle"])
    assert digest(bundle / "reference/pytorch_model.bin") == digest(bundle / "updated/pytorch_model.bin")
    report = rc.evaluate_patch(prepared["private_manifest"], patch_file(kit))
    assert all(s["affected"] == s["recovered"] == s["losses"] == 0 for s in report["scores"].values())


def test_arbitrary_body_weight_repair_check_and_replay(kit, monkeypatch):
    patch = patch_file(kit, {"body.weight": torch.tensor([[1., .4], [0., 1.]])})
    original = rc.load_partition
    monkeypatch.setattr(rc, "load_partition", lambda directory, part, manifest: (_ for _ in ()).throw(AssertionError("CHECK read")) if part == "check" else original(directory, part, manifest))
    dev = rc.evaluate_patch(kit.private, patch)
    assert all(s["valid_repair"] for s in dev["scores"].values())
    monkeypatch.setattr(rc, "load_partition", original)
    report = rc.check_patch(kit.private, patch, kit.root / "check.json")
    assert report["score"]["valid_repair"] and report["score"]["recovered"] == 2
    assert report["reset"]["noop"]["prediction_changes"] == 0
    replay = rc.check_patch(kit.private, patch, kit.root / "replay.json", replay_report=kit.root / "check.json")
    assert replay["replay_exact"]
    with pytest.raises(FileExistsError): rc.check_patch(kit.private, patch, kit.root / "check.json")
    save_file({}, patch)
    with pytest.raises(ValueError, match="Replay differs"):
        rc.check_patch(kit.private, patch, kit.root / "changed.json", replay_report=kit.root / "check.json")


def test_damaging_valid_patch_is_not_hidden_by_abstention(kit):
    patch = patch_file(kit, {"body.weight": -torch.eye(2)})
    result = rc.evaluate_patch(kit.private, patch)
    assert all(s["losses"] > 0 and not s["valid_repair"] and not s["abstained"] for s in result["scores"].values())


def test_failed_development_forward_retains_costs(kit, monkeypatch):
    def broken(self, inputs):
        self.forward_examples += len(inputs)
        raise RuntimeError("fixture forward failed")
    monkeypatch.setattr(Pair, "ordinary", broken)
    with pytest.raises(RuntimeError, match="forward failed"):
        rc.evaluate_patch(kit.private, patch_file(kit), kit.root / "development.json")
    failure = read_json(kit.root / "development.failure.json")
    assert failure["costs"]["forward_examples"] > 0
    assert failure["wall_seconds"] > 0


def test_changed_check_report_rejected_by_replay_receipt(kit):
    patch = patch_file(kit)
    output = kit.root / "check.json"
    rc.check_patch(kit.private, patch, output)
    value = read_json(output)
    value["score"]["correct"] += 1
    write_json(output, value)
    with pytest.raises(ValueError, match="receipt changed"):
        rc.check_patch(kit.private, patch, kit.root / "replay.json", replay_report=output)


def test_patch_restores_buffers_modes_rng_on_failure(kit):
    pair = Pair(kit.source)
    pair.model.train(); pair.model.classifier.eval()
    modes = [m.training for m in pair.model.modules()]
    identity = tensor_digest(pair.model.state_dict())
    rng = torch.get_rng_state().clone()
    with pytest.raises(RuntimeError, match="intentional"):
        with rc.parameter_patch(pair, {"body.weight": torch.zeros(2, 2)}):
            pair.model.fixed.zero_(); pair.model.positions.zero_(); torch.rand(5)
            raise RuntimeError("intentional")
    assert identity == tensor_digest(pair.model.state_dict())
    assert torch.equal(rng, torch.get_rng_state())
    assert modes == [m.training for m in pair.model.modules()]
    assert torch.equal(pair.model.positions, torch.arange(2))


def test_changed_bundle_rejected(kit):
    patch = patch_file(kit)
    (kit.bundle / "fit.json").write_text("[]")
    with pytest.raises(ValueError, match="Changed research input"):
        rc.evaluate_patch(kit.private, patch)


def test_check_group_overlap_fails_and_preserves_failure_costs(kit):
    rows = [{**r, "group": kit.rows[0]["group"]} for r in kit.check]
    write_json(kit.source / "check.json", rows)
    manifest = read_json(kit.source / "manifest.json")
    manifest["partition_sha256"]["check"] = digest(kit.source / "check.json")
    write_json(kit.source / "manifest.json", manifest)
    private = read_json(kit.private)
    private["manifest_sha256"] = digest(kit.source / "manifest.json")
    write_json(kit.private, private)
    with pytest.raises(ValueError, match="groups overlap"):
        rc.check_patch(kit.private, patch_file(kit), kit.root / "check.json")
    assert (kit.root / "check.registration.json").exists()
    assert read_json(kit.root / "check.failure.json")["costs"] is not None


def test_standalone_lab_load_gradient_patch_and_reset(kit, monkeypatch):
    import transformers
    class Batch(dict):
        def to(self, device): return Batch({k: v.to(device) for k, v in self.items()})
    class Tokenizer:
        def __call__(self, texts, **kwargs):
            return Batch(input_ids=torch.tensor([json.loads(t) for t in texts], dtype=torch.float32))
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", lambda *a, **k: None)
    monkeypatch.setattr(transformers.AutoModelForSequenceClassification, "from_config", lambda *a, **k: Model())
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: Tokenizer())
    spec = importlib.util.spec_from_file_location("fixture_research_lab", kit.bundle / "lab.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    case = module.ResearchCase(kit.bundle)
    case.model(**case.batch(case.fit[:2])).logits.sum().backward()
    assert case.model.body.weight.grad is not None
    with torch.no_grad(): case.model.body.weight[0, 1] = .4
    path = kit.root / "saved.safetensors"
    case.save_patch(path)
    assert rc.validate_patch(kit.bundle, path)["names"] == ["body.weight"]
    edited = case.predict(case.fit)
    original = case.predict(case.fit, role="updated")
    assert not torch.equal(edited, original)
    assert torch.equal(edited, case.predict(case.fit))
    case.model.body.register_forward_hook(lambda m, a, o: o * 2)
    case.model.body.register_full_backward_pre_hook(lambda m, g: g)
    case.reset()
    assert not case.model.body._forward_hooks
    assert not case.model.body._backward_pre_hooks
    assert case.model.body.weight.grad is None
    assert torch.equal(original, case.predict(case.fit))
    case.save_patch(path)
    assert rc.validate_patch(kit.bundle, path)["empty"]
    case.model.positions.zero_()
    with pytest.raises(ValueError, match="buffer changes"):
        case.save_patch(path)
    case.reset()
    assert torch.equal(case.model.positions, torch.arange(2))


@pytest.mark.parametrize("healthy", [False, True])
def test_conventional_policy_uses_all_visible_rows_and_saves_only_parameters(kit, monkeypatch, healthy):
    monkeypatch.syspath_prepend(str(Path(rc.__file__).parent))
    path = Path("strategies/research_conventional.py")
    spec = importlib.util.spec_from_file_location("fixture_conventional", path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    raw = {}
    for part in ("fit", "verify"):
        rows = read_json(kit.bundle / (part + ".json"))
        x = np.array([r["values"] for r in rows], dtype=np.float32)
        raw[part + "_features"] = x
        raw[part + "_labels"] = np.array([r["label"] for r in rows])
        raw[part + "_updated"] = np.column_stack((np.zeros(len(x), dtype=np.float32), x[:, 0]))
        raw[part + "_reference"] = raw[part + "_updated"] if healthy else np.column_stack((np.zeros(len(x), dtype=np.float32), x[:, 1]))
    raw.update(weight=np.array([[0., 0.], [1., 0.]], dtype=np.float32), bias=np.zeros(2, dtype=np.float32))
    np.savez(kit.bundle / "assets.npz", **raw)
    info = read_json(kit.bundle / "case.json")
    info["files"]["assets.npz"] = digest(kit.bundle / "assets.npz")
    write_json(kit.bundle / "case.json", info)
    output = kit.root / "conventional"
    output.mkdir()
    result = module.investigate(kit.bundle, output)
    report = read_json(output / "conventional.json")
    assert report["fit_rows"] + report["verify_rows"] == len(kit.rows)
    validation = rc.validate_patch(kit.bundle, output / result)
    assert validation["empty"] == healthy
    assert set(validation["names"]) <= {"classifier.out_proj.weight", "classifier.out_proj.bias"}
    assert report["candidates"][report["selected"]]["losses"] == 0
    if healthy:
        assert report["selected"] == 0 and report["costs"]["numerical"]["attempts"] == 0
    else:
        assert report["candidates"][report["selected"]]["recovered"] > 0
        numerical = read_json(output / "numerical.json")
        assert set(numerical["methods"]) == {"full_capped", "full_guard"}
        assert len(read_json(output / "balanced.json")["attempts"]) == 18
