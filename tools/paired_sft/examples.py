"""Reproduce the selected teacher suffixes before starting either optimizer."""

import fcntl
from pathlib import Path

from quiblet.cases import digest, read_json
from quiblet.learning import batches
from quiblet.learning.teacher import native_answer
from quiblet.supervision import fingerprint
from tools import lesson_export
from tools.lesson_export import ARMS


def _decision(turn, call, action, tokenizer, config):
    protocol = read_json(turn["protocol"])
    generation = Path(turn["generation"])
    if (
        digest(turn["protocol"]) != turn["protocol_sha256"]
        or protocol["config"] != config
        or digest(generation) != turn["generation_sha256"]
        or read_json(generation) != call
        or call["status"] != "response_ready"
        or call["finish_reason"] != "stop"
        or not batches._usable(turn)
        or call["final_response"] != native_answer(action, protocol["tools"])
    ):
        raise ValueError("Changed teacher prompt, script or generation")
    example = batches.teacher_example(protocol, call["final_response"], tokenizer)
    # Check the label boundary independently of the exporter. Only the tool
    # action and end-of-turn token should receive loss, even on a correction.
    prefix = tokenizer.encode("\n</think>\n\n", add_special_tokens=False)
    labels = tokenizer.encode(call["final_response"] + "<|im_end|>", add_special_tokens=False)
    if (
        example["tokens"] != prefix + labels
        or example["mask"] != [False] * len(prefix) + [True] * len(labels)
        or read_json(generation.parent / "prompt-tokens.json") != example["prompt"]
        or read_json(generation.parent / "response-tokens.json") != example["tokens"]
    ):
        raise ValueError("Teacher tokens or loss mask differ from the recorded action")
    return dict(example, generation=turn["generation_sha256"], turn=turn["turn"])


def _choice(turn, action, example, tokenizer, case):
    """Find the single distinguishing label, without assuming a digit ID or offset."""
    tools = read_json(turn["protocol"])["tools"]
    other = native_answer(dict(action, test=1 - action["test"]), tools)
    alternative = tokenizer.encode(other + "<|im_end|>", add_special_tokens=False)
    labels = [t for t, keep in zip(example["tokens"], example["mask"], strict=True) if keep]
    (offset,) = (i for i, (a, b) in enumerate(zip(labels, alternative, strict=True)) if a != b)
    return dict(case=case, offset=offset, target=labels[offset], other=alternative[offset])


def _lesson(root, history, pair, arm, entry, tokenizer, n_cases):
    plan, jobs, study = history
    job = jobs[pair[arm]]
    attempt, record = lesson_export._lesson(root, jobs, study, job["id"], entry, arm == "correction")
    grade = attempt["grade"]
    session = Path(attempt["directory"])
    # Early lessons ran with a different source tree. Authenticate its bytes
    # against the pinned session without executing any archived code.
    archive = session / "source.zip"
    if (
        archive.is_symlink()
        or not archive.is_file()
        or digest(archive) != record.get("source_archive_sha256")
    ):
        raise ValueError("Missing or changed teacher source archive")
    script = job["teacher"]
    if (
        script["provider"] != "scripted"
        or record["phase"] != "finished"
        or record["pending"]
        or record["interruptions"]
        or record["learning"]["policy"] != study["results"]["base"]["policy"]
        or grade["session_sha256"] != digest(session / "session.json")
        or lesson_export._evidence(attempt, record) != pair["evidence_sha256"]
        or grade["test"] != pair["selected"]
    ):
        raise ValueError("Changed teacher, session or verified repair")
    batches._verify_assessment(session.parent / "grade", record, grade)
    start = grade["start_turn"]
    turns = record["turns"][start:]
    actions = [a for a in script["actions"] if a["action"] != "stop"]
    triples = zip(turns, record["generations"][start:], actions, strict=True)
    for i, (turn, call, action) in enumerate(triples):
        if call["teacher"]["index"] != i or call["teacher"]["script_sha256"] != fingerprint(script):
            raise ValueError("Different script or teacher offset")
        example = dict(
            _decision(turn, call, action, tokenizer, plan["config"]),
            case=fingerprint(entry),
            assessment=attempt["grade_sha256"],
            weight=1.0 / n_cases / len(turns),
        )
        choice = None
        if action["action"] == "finish" and len(record["tests"]) == 2:
            choice = _choice(turn, action, example, tokenizer, entry["id"])
        yield example, choice


def verify_examples(source, jobs):
    """Reconstruct both jobs from pinned study records without running another teacher."""
    summary = read_json(source / "summary.json")
    pool = source.parent / "matched/summary.json"
    if digest(pool) != summary["pool_sha256"] or set(jobs) != set(ARMS):
        raise ValueError("Expected both arms from the reviewed pool")
    studies = read_json(pool)["studies"]
    return verify_studies(summary, read_json(source / "registry.json"), studies, jobs)


def verify_studies(summary, registry, studies, jobs):
    """Compare every exported row with the pinned session that supplied it."""
    entries = [e for e in registry["cases"] if e["split"] == "train"]
    if {e["id"]: fingerprint(e) for e in entries} != {
        k: pair["case_sha256"] for k, pair in summary["pairs"].items()
    } or len(entries) != len(summary["pairs"]):
        raise ValueError("Unmatched cases in verified lessons")
    contract = summary["contract"]
    tokenizer = batches.tokenizer_for(contract["model"])
    rows = {arm: [] for arm in ARMS}
    choices = {arm: {} for arm in ARMS}
    # The first three cases predate the runtime change. Check their pinned journals
    # and re-render their actual protocols instead of claiming a new collection.
    for entry in sorted(entries, key=fingerprint):
        pair = summary["pairs"][entry["id"]]
        root = Path(pair["study"])
        with (root / "LOCK").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            history = lesson_export._history(root)
            plan, _, study = history
            if (
                digest(root / "study.json") != studies[str(root)]["study_sha256"]
                or plan["model"] != contract["model"]
                or fingerprint(plan["config"]) != contract["config_sha256"]
                or study["results"]["base"]["policy"] != contract["base"]
            ):
                raise ValueError("Changed source study or investigator")
            for arm in ARMS:
                for example, choice in _lesson(root, history, pair, arm, entry, tokenizer, len(entries)):
                    if choice:
                        choices[arm][str(len(rows[arm]))] = choice
                    rows[arm].append(example)
    for arm in ARMS:
        if not rows[arm] or fingerprint(rows[arm]) != fingerprint(jobs[arm]["items"]):
            raise ValueError(f"{arm} input differs from reconstructed teacher decisions")
    if choices["clean"] != choices["correction"]:
        raise ValueError("The paired lessons present different final choices")
    return choices["clean"]
