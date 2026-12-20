"""Regression checks for byte-pinned evaluator behavior that static checks cannot infer."""

import gc
import weakref
from decimal import Decimal

from quiblet import causal_answers, causal_evaluation


def test_json_grade_preserves_booleans_and_accepts_exact_decimal_numbers():
    assert causal_answers._same_json({"value": [1]}, {"value": [Decimal("1.0")]})
    assert not causal_answers._same_json([True], [1])
    assert not causal_answers._same_json([1], [True])
    assert not causal_answers._same_json(["a"], ["a", "b"])


def test_public_predictions_bind_current_model_then_release_before_grading(tmp_path, monkeypatch):
    loads, instances = [], []
    roles = {"reference": "weights-a", "updated": "weights-b"}

    class TinyCase:
        def __init__(self, bundle):
            self.info = {"execution": {"batch_size": 1}, "files": {"lab.py": "lab"}}
            self.role = None
            instances.append(weakref.ref(self))
            self.fit = [dict(id=k, prompt=k, behavior="task") for k in ("a", "b")]
            self.verify = [dict(id="c", prompt="c", behavior="task")]

        def load(self, role):
            self.role = role
            loads.append(role)

        def predict(self, batch):
            return [self.role + row["prompt"] for row in batch]

    def grade(rows, predictions, *, compare_endpoints):
        gc.collect()
        assert instances[-1]() is None
        assert compare_endpoints
        assert predictions == {role: {"a": role + "a", "b": role + "b"} for role in roles}
        return dict(grades={role: {row["id"]: True for row in rows} for role in roles}, changes=[])

    monkeypatch.setattr(causal_evaluation, "_runtime", lambda: {})
    monkeypatch.setattr(causal_evaluation.causal_lab, "ResearchCase", TinyCase)
    monkeypatch.setattr(causal_evaluation.benchmark, "grade_causal", grade)
    args = (tmp_path / "bundle", roles, tmp_path / "cache")
    report = causal_evaluation.prepare_public_report(*args)
    assert report["answers"]["verify"] == {role: {"c": role + "c"} for role in roles}
    assert causal_evaluation.prepare_public_report(*args) == report
    assert loads == list(roles)
