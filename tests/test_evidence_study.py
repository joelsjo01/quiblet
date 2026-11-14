"""Scientific contract checks independent of real target execution."""

from copy import deepcopy

import numpy as np
import pytest

from quiblet.evidence_study import score, select


def logits(predictions):
    return np.eye(2, dtype=np.float32)[predictions]


def test_update_and_shortcut_have_distinct_primary_cohorts():
    y = np.array([0, 1, 1, 0, 0])
    updated = logits([1, 0, 1, 0, 0])
    proposed = logits([0, 1, 1, 0, 0])
    reference = logits([0, 0, 0, 0, 1])
    update = score(y, updated, proposed, reference)
    shortcut = score(y, updated, proposed)
    assert update["affected"] == update["recovered"] == 1
    assert shortcut["affected"] == shortcut["recovered"] == 2
    assert update["corrected_errors"] == shortcut["corrected_errors"] == 2
    assert update["valid_repair"] and shortcut["valid_repair"]
    assert update["primary_kind"] != shortcut["primary_kind"]


def test_high_recovery_with_one_new_error_is_not_selective_repair():
    y = np.array([0, 1, 1, 0])
    result = score(y, logits([1, 0, 0, 0]), logits([0, 1, 1, 1]))
    assert result["recovered"] == 3
    assert result["losses"] == 1
    assert not result["valid_repair"]


def test_no_update_has_no_regression_repair_even_when_old_errors_corrected():
    y, original = np.array([0, 1]), logits([1, 1])
    result = score(y, original, logits([0, 1]), original)
    assert result["affected"] == result["recovered"] == 0
    assert result["corrected_errors"] == 1
    assert result["recovery_fraction"] is None
    assert not result["valid_repair"]


def test_group_accuracy_is_descriptive_not_preservation_override():
    result = score(np.array([0, 1, 1, 0]), logits([1, 1, 0, 0]),
                   logits([0, 1, 1, 1]), categories=["a", "a", "b", "b"])
    assert result["worst_group_accuracy"] == .5
    assert not result["valid_repair"]


def candidate(index, *, method="full_guard", fit_recovered=1, verify_recovered=0,
              fit_losses=0, verify_losses=0, norm=1., feasible=True):
    return {"id": index, "method": method, "patch_norm": norm, "deployed_feasible": feasible,
            "fit": {"recovered": fit_recovered, "losses": fit_losses},
            "verify": {"recovered": verify_recovered, "losses": verify_losses}}


def test_selection_gates_all_losses_and_preserves_abstention():
    values = [candidate(0, method="unchanged", fit_recovered=0, norm=0.),
              candidate(1, fit_recovered=20, fit_losses=1),
              candidate(2, fit_recovered=30, verify_losses=1),
              candidate(3, fit_recovered=40, feasible=False),
              candidate(4, method="adaptive_guard", fit_recovered=50)]
    assert select(values, "full_guard") == 0
    values.append(candidate(5))
    # The declared rule allows FIT recovery with zero VERIFY recovery, but never
    # permits a VERIFY loss. It is not silently upgraded to require both.
    assert select(values, "full_guard") == 5


def test_selection_uses_recovery_then_norm_then_stable_id_and_never_check():
    values = [candidate(0, method="unchanged", fit_recovered=0), candidate(1, norm=.5),
              candidate(2, verify_recovered=1, norm=3), candidate(3, verify_recovered=1, norm=2),
              candidate(4, verify_recovered=1, norm=2)]
    untouched = deepcopy(values)
    assert select(values, "full_guard") == 3
    assert values == untouched
    for v in values:
        v["check"] = {"recovered": 1000 if v["id"] == 1 else 0, "losses": 900}
    assert select(values, "full_guard") == 3


def test_invalid_check_values_rejected():
    with pytest.raises(ValueError):
        score(np.array([0, 1]), np.array([[0., np.nan], [1., 0.]]), logits([0, 1]))


def test_complete_discovery_saves_replayable_patch_without_check(tmp_path, monkeypatch):
    from quiblet import evidence_study as study, head_repair as hr
    from quiblet.cases import read_json, write_json
    from quiblet.evidence_selection import default_config
    x = np.array([[1., 0.], [-1., -1.], [-.2, 1.]], dtype=np.float32)
    y = np.array([1, 0, 1])
    w, b = np.array([[0., 0.], [1., 0.]], dtype=np.float32), np.zeros(2, dtype=np.float32)
    raw = {"weight": w, "bias": b}
    for part in ("fit", "verify"):
        raw.update({part + "_features": x, part + "_labels": y,
                    part + "_updated": hr.head_logits(x, w, b), part + "_reference": logits(y)})
    data = {"fit_rows": [{"label": int(label), "group": "fit" + str(i)} for i, label in enumerate(y)],
            "verify_groups": ["verify0", "verify1", "verify2"]}
    task = {"config": {"logit_tolerance": {"atol": 1e-5, "rtol": 1e-5}}}
    monkeypatch.setattr(study, "load_discovery", lambda case: (task, data, raw))
    source = tmp_path / "discovery"
    source.mkdir()
    write_json(source / "task.json", task)
    config = read_json("configs/evidence_study.json")
    config["solver"] = default_config()
    config["balanced_head"].update(C_values=[1.], penalties=["l2"])
    result = study.discover_case({"id": "fixture", "kind": "update", "discovery": str(source)}, config, tmp_path / "out")
    assert result["selected"]["full_guard"] > 0
    chosen = result["candidates"][result["selected"]["full_guard"]]
    assert chosen["fit"]["valid_repair"] and chosen["verify"]["valid_repair"]
    patches = study.arrays(tmp_path / "out" / "patches.npz")
    index = chosen["id"]
    np.testing.assert_array_equal(hr.head_logits(x, patches["weights"][index], patches["biases"][index]).argmax(1), y)
    assert not list((tmp_path / "out").glob("*check*"))


@pytest.mark.parametrize("freeze,requested", [
    ({"phase": "in_progress", "cases": {"a": {}, "b": {}}}, "a"),
    ({"phase": "selections_frozen", "cases": {"a": {}}}, "a"),
    ({"phase": "selections_frozen", "cases": {"a": {}, "b": {}}}, "other"),
])
def test_checker_rejects_incomplete_global_freeze_before_target_access(tmp_path, freeze, requested):
    from quiblet.cases import write_json
    from quiblet.evidence_study import _check
    write_json(tmp_path / "protocol.json", {"config": {"cases": [{"id": "a"}, {"id": "b"}]}})
    write_json(tmp_path / "selections.json", freeze)
    with pytest.raises(ValueError, match="Every configured case"):
        _check(tmp_path, requested)
    assert not list(tmp_path.glob("*/*registration*"))
