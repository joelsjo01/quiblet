"""Contract checks use synthetic outcomes. No model or label downloads."""
from collections import Counter, defaultdict
import json

import pytest

from quiblet.cases import digest, read_json, write_json
from quiblet.causal_answers import correct
from quiblet.learning.assessment import score_outcomes
from tools import json_specialization as spec


def test_task_types_and_package_balance():
    parts = spec.repair_actions.paired_tasks(spec.JSON_SIZES)
    packages = {}
    seen = set()
    for part, rows in parts.items():
        counts = defaultdict(Counter)
        assert Counter(r["behavior"] for r in rows) == dict.fromkeys(("record_copy", "tool_json"),
                                                                   spec.JSON_SIZES[part])
        for row in rows:
            package, obj = row["source"]["dataset"], row["check"]["answer"]
            assert packages.setdefault(package, part) == part
            assert row["family"] not in seen
            seen.add(row["family"])
            counts[package][row["behavior"]] += 1
            if row["behavior"] == "record_copy":
                assert correct(row["check"], row["prompt"].splitlines()[-1])
                assert isinstance(obj["limit"], str) and isinstance(obj["offset"], str)
                assert not correct(row["check"], json.dumps({**obj, "offset": int(obj["offset"])}))
            else:
                assert isinstance(obj["limit"], int) and isinstance(obj["offset"], int)
                assert not correct(row["check"], row["prompt"].splitlines()[-1])
        assert all(abs(c["record_copy"] - c["tool_json"]) <= 1 for c in counts.values())


def test_error_breakdown_uses_the_same_json_rules_as_the_grader():
    obj = {"offset": "12", "limit": "40"}
    row = {"source": {"dataset": "test"}, "behavior": "record_copy", "check": {"kind": "json", "answer": obj}}
    outputs = [json.dumps(obj), '{"offset":12,"limit":40}', '{"offset":"12","limit":40}',
               '{"offset":12,"offset":12,"limit":40}', "not JSON"]
    rows = [dict(row, id=str(i)) for i in range(len(outputs))]
    grades = spec._diagnose(rows, {"updated": {str(i): text for i, text in enumerate(outputs)}})
    assert grades["test/record_copy"]["updated"] == {
        "correct": 1, "both_strings_to_numbers": 1, "invalid_json": 2, "other_wrong_object": 1}


def test_selective_repair_ranks_ahead_of_better_product_missing_recovery_bound():
    def score(recovered, kept):
        rows = [{"id": f"{kind}-{i}", "family": f"{kind}-{i}", "behavior": kind,
                 "reference": kind != "tool_json", "updated": kind != "record_copy",
                 "proposed": i < n}
                for kind, n in (("tool_json", kept), ("record_copy", recovered), ("year_reading", 80))
                for i in range(80 if kind == "year_reading" else 128)]
        return score_outcomes(rows, spec.CONTRACT, max_stable_damage=spec.STABLE_LIMIT)

    passed, partial = score(51, 113), score(48, 128)
    assert passed["success"] and not partial["success"]
    assert passed["objective"]["utility"] < partial["objective"]["utility"]
    assert passed["reward"] > .5 > partial["reward"] > 0.
    assert score(128, 0)["reward"] == score(0, 128)["reward"] == 0.


@pytest.fixture
def registration(tmp_path, monkeypatch):
    manifest = {}
    for key in ("original", "updated"):
        directory = tmp_path / "models" / key
        write_json(directory / "model.json", {"key": key})
        data = directory / "model.json"
        pin = {"source": "test/" + key, "files": {"model.json": {"sha256": digest(data), "bytes": data.stat().st_size}}}
        write_json(directory / "quiblet-download.json", pin)
        manifest[key] = pin
    write_json(tmp_path / "pins.json", manifest)
    monkeypatch.setattr(spec, "PINS", tmp_path / "pins.json")
    monkeypatch.setattr(spec, "_version", lambda: {"v": "1"})
    monkeypatch.setattr(spec, "build", lambda path: ({"parts": {}}, []))
    monkeypatch.setattr(spec, "_check_rendering", lambda *args: None)
    monkeypatch.setattr(spec.investigator, "verify_model", lambda *args: None)
    output = tmp_path / "run"
    spec.register(output, tmp_path / "models", tmp_path / "unused")
    return output, digest(output / "registration.json")


@pytest.mark.parametrize("change", ["manifest", "data", "weights", "source", "receipt"])
def test_inputs_are_revalidated_before_any_work(registration, tmp_path, monkeypatch, change):
    output, checksum = registration
    checkpoint = tmp_path / "models/updated"
    if change == "source":
        monkeypatch.setattr(spec, "_version", lambda: {"v": "2"})
    else:
        file = {"manifest": output / "registration.json", "data": output / "train.json",
                "weights": checkpoint / "model.json", "receipt": checkpoint / "quiblet-download.json"}[change]
        write_json(file, {})
    with pytest.raises(ValueError):
        spec.execute(output, checksum)
    assert not (output / "started.json").exists()


def test_single_use_and_failed_qualification_stop_before_grading(registration, monkeypatch):
    output, checksum = registration
    write_json(output / "cases/update/qualification.json", [])
    monkeypatch.setattr(spec.causal_case, "prepare", lambda *args, **kwargs: None)
    def qualify(path):
        status = "inconclusive" if path.parent.name == "update" else "pass"
        return {"result": {"status": status}, "baselines": {}}
    monkeypatch.setattr(spec.causal_case, "qualify_case", qualify)
    result = spec.execute(output, checksum)
    assert result == {"qualification": {"update": "inconclusive", "healthy": "pass"}}
    assert read_json(output / "started.json")["registration_sha256"] == checksum
    with pytest.raises(FileExistsError):
        spec.execute(output, checksum)
    assert not (output / "panel.json").exists()


def test_no_publication_after_input_drift(registration, monkeypatch):
    output, checksum = registration
    def drift(folder, inputs):
        write_json(folder / "suite.json", {})
        return {"invalid": True}
    monkeypatch.setattr(spec, "_run", drift)
    with pytest.raises(ValueError, match="Registered"):
        spec.execute(output, checksum)
    assert not (output / "result.json").exists()
