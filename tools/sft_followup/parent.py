"""Verify the sealed one-step pilot without resuming or publishing any of its jobs."""

import json

from quiblet.cases import read_json, verified_bytes
from quiblet.learning import journal
from quiblet.supervision import fingerprint
from tools.paired_sft import checkpoint, evaluation, pilot, prepare

# These were already immutable when the follow-up was designed. The final
# comparison was still running, so authenticate it from the journal and grades.
RELEASE = "9ae9095cf904c402007256f23a33dc1fbc6f1cb137dcc4c4c8f7c6472540ff5f"
REGISTRATION = "f9d082e27872d7e25f0fe1a6cfba9c5ba8eae26b4bb69577d2ece1b981252163"
UPDATES = {
    "clean": "14ab75ad248fb25f494487d60ed4d3fe1ff8796a8ef1050bcd58c35956de67d0",
    "correction": "7fb3a95f77173d386883be812f268929d5e42aa1790addf209afd3e21aa9015d",
}


def check_pins():
    """Return the pinned registration. Safe while the pilot owns its lock."""
    root = pilot.OUTPUT
    if (
        root.resolve() != root
        or pilot.RELEASE.is_symlink()
        or pilot.RELEASE.read_bytes() != (RELEASE + "\n").encode("ascii")
        or fingerprint(pilot._sources()) != RELEASE
    ):
        raise ValueError("Pilot location or release changed")
    for arm, expected in UPDATES.items():
        path = root / "jobs" / arm / "result.json"
        if path.resolve() != path:
            raise ValueError("Linked pilot update")
        verified_bytes(path, expected)
    return json.loads(verified_bytes(root / "registration.json", REGISTRATION))


def verify():
    """Caller holds the pilot lock. Require a completed, independently verified comparison."""
    root = pilot.OUTPUT
    registration = check_pins()
    required = ("study.json", "report.json", "progress.json", "config.json")
    if (
        any((root / name).exists() for name in ("STOP", "PAUSE", "extensions.json"))
        or any(p.is_symlink() for p in root.iterdir())
        or not all((root / name).is_file() for name in required)
    ):
        raise ValueError("Incomplete, interrupted or modified pilot")
    report = read_json(root / "report.json")
    summary = json.loads(verified_bytes(root / "study.json", report["study_sha256"]))
    results = summary["results"]
    jobs = registration["plan"]["jobs"]
    names = [job["id"] for job in jobs]
    if set(results) != {"base", *names} or read_json(root / "progress.json")["current"] is not None:
        raise ValueError("Pilot comparison has not finished")
    journal._verify_history(root, registration, jobs)
    spec, manifest, inputs = pilot.preflight()
    if fingerprint(spec) != fingerprint(registration["plan"]):
        raise ValueError("Reconstructed pilot differs from registration")
    study = pilot.PairedStudy(spec, root, manifest, inputs)
    for arm in prepare.ARMS:
        study._accept(arm, results[arm])
    checkpoint.verify_pair(results["clean"], results["correction"])
    verified = evaluation.verify_evaluation(root, spec, results)
    fields = (
        "prepared_sha256",
        "policy",
        "history",
        "fit",
        "preparation_seconds",
        "worker_seconds",
        "elapsed_seconds",
        "mlx_peak_bytes",
    )
    verified.update(
        controls=spec["paired"]["controls"],
        study_sha256=report["study_sha256"],
        training={arm: {k: results[arm][k] for k in fields} for arm in prepare.ARMS},
    )
    if fingerprint(verified) != fingerprint(report):
        raise ValueError("Pilot report disagrees with the verified results")
    return spec, results, verified
