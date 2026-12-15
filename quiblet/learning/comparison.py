"""Conventional controls selected on public questions, then independently assessed."""
import argparse
from pathlib import Path
import time

from ..cases import digest, publish_json, read_json
from ..supervision import ControlledInterrupt, ExecutionControl, fingerprint
from .assessment import _catalog, _check_weights, _require_endpoint, _write_blend, score_outcomes
from .cases import get_case, load_panel, require_screen_qualification


def _public(private, panel, pair, patch, path, endpoint, control):
    from ..research_case import validate_patch
    from ..research_investigator import development_process
    import sys

    if "screen" in private:
        identity = validate_patch(pair.directory, patch)
        rows, evidence = _catalog(panel, patch, public=private)
        if endpoint:
            _require_endpoint(evidence, endpoint)
        if digest(patch) != identity["sha256"]:
            raise ValueError("Public patch changed")
        publish_json(path, {"patch": identity, **evidence})
        return rows
    run = development_process(pair.directory.parent / "private.json", patch, path,
                              interpreter=sys.executable, control=control)
    if run.get("supervision"):
        raise ControlledInterrupt(run["supervision"])
    if run["status"] != "ok":
        raise RuntimeError(f"Public control failed. See {run['log']}")
    report = read_json(path)
    if report["patch"]["sha256"] != digest(patch):
        raise ValueError("Public patch changed")
    rows = []
    for split in ("fit", "verify"):
        scores = report["scores"][split]
        if endpoint:
            _require_endpoint({"inference": report["inference"][split], "original_score": scores}, endpoint)
        rows.extend({"id": r["id"], "family": r["family"], "behavior": r["behavior"],
                     "critical": r.get("critical", False),
                     **{role: values[r["id"]] for role, values in scores["grades"].items()}}
                    for r in getattr(pair, split))
    return rows


def _rank(score, fraction):
    # Rank by the stated rule on combined FIT and VERIFY. When evidence is
    # limited, prefer fewer broken constraints and fewer new losses.
    groups = score["families"]
    return (score["success"], score["reward"] or 0., -list(score["checks"].values()).count("fail"),
            -groups["newly_wrong"], groups["recovered"], -fraction)


def compare_controls(case, output, fractions=(.25, .5, .75), *, control=None):
    """Run nonempty identity, full rollback and a public-selected interpolation.

    A calibration mismatch on either public or private rows is fatal. All
    candidates use FP32 interpolation followed by a single FP16 rounding.
    """
    from .. import causal_case, causal_lab

    started = time.monotonic()
    fractions = list(fractions)
    if (not fractions or any(type(x) not in (int, float) or not 0 < x < 1 for x in fractions)
            or len(fractions) != len(set(fractions))):
        raise ValueError("Choose distinct interior reference fractions")
    panel = load_panel(case)
    path = Path(case["directory"]) / "private.json"
    private, _ = causal_case.load_private(path)
    qualification = (require_screen_qualification(case) if "screen" in private
                     else causal_case.require_qualification(path))
    output = Path(output).resolve()
    if output.is_relative_to(Path(private["bundle"]).resolve()):
        raise ValueError("Controls must be outside the public bundle")
    output.mkdir(parents=True, exist_ok=False)
    control = control or ExecutionControl(stop_path=output / "STOP")
    pair = causal_lab.ResearchCase(private["bundle"])
    publish_json(output / "registration.json", {"case": case, "fractions": fractions,
                                                 "qualification_sha256": qualification,
                                                 "source_sha256": digest(__file__)})
    public = []
    endpoints = {0.: "updated", 1.: "reference"}
    for index, fraction in enumerate([0., 1., *fractions]):
        if event := control.poll():
            raise ControlledInterrupt(event)
        directory = output / f"candidate-{index}"
        directory.mkdir()
        patch = directory / "patch.safetensors"
        _write_blend(pair, fraction, patch)
        evidence = directory / "public.json"
        rows = _public(private, panel, pair, patch, evidence, endpoints.get(fraction), control)
        score = score_outcomes(rows, panel["contract"], max_stable_damage=panel["max_stable_damage"])
        public.append({"index": index, "reference_fraction": fraction, "patch_sha256": digest(patch),
                       "public_sha256": digest(evidence), "rank": list(_rank(score, fraction)), "outcome": score})
    best = max(public[2:], key=lambda c: c["rank"])
    choices = {"unchanged": 0, "rollback": 1, "blend": best["index"]}
    selection = output / "selection.json"
    publish_json(selection, {"public": public, "choices": choices, "case_sha256": fingerprint(case),
                             "qualification_sha256": qualification})
    frozen = digest(selection)
    results = {}
    for method, index in choices.items():
        directory = output / f"candidate-{index}"
        patch = directory / "patch.safetensors"
        if digest(patch) != public[index]["patch_sha256"] or digest(selection) != frozen:
            raise ValueError("Control selection changed")
        score = _check_weights(case, patch, directory, control)
        if index < 2:
            _require_endpoint(read_json(directory / "evidence.json"), endpoints[float(index)])
        if case["split"] != "train":
            score["reward"] = None
        results[method] = {"reference_fraction": public[index]["reference_fraction"], **score}
    report = {"case_id": case["id"], "case_sha256": fingerprint(case), "split": case["split"],
              "qualification_sha256": qualification,
              "selection_sha256": frozen, "results": results, "wall_seconds": time.monotonic() - started}
    publish_json(output / "controls.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("case")
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=("train", "development"), default="train")
    parser.add_argument("--fractions", type=float, nargs="+", default=[.25, .5, .75])
    args = parser.parse_args()
    compare_controls(get_case(read_json(args.plan), args.case, split=args.split), args.output, args.fractions)
    print(args.output / "controls.json")
