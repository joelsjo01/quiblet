"""Only admit audited decisions. Explicitly exclude shared work and external hints."""

import math
from collections import Counter
from pathlib import Path

from .. import investigator as gen
from ..supervision import fingerprint
from ..team_audit import verify_session
from .assessment import _attribution, score_outcomes
from .failures import require_healthy_workers
from .rollout import tokenizer_for
from .teacher import teacher_example


def _verify_assessment(directory, record, grade):
    """Reconstruct the training signal from the independently measured rows."""
    if any(grade[k] != v for k, v in _attribution(record).items()):
        raise ValueError("Training attribution differs from the verified session")
    selected = record["selection"]
    if grade["submitted"] != (selected is not None) or (
        selected is not None
        and (selected["test"] != grade["test"] or selected["patch_sha256"] != grade["patch_sha256"])
    ):
        raise ValueError("Selected training intervention changed")
    if not grade["replayed"]:
        if grade["status"] != "failed" or grade["success"] or grade["reward"] != 0:
            raise ValueError("A positive training outcome requires independent replay")
        return

    measurement = directory / "measurement.json"
    evidence = directory / "evidence.json"
    patch = directory / "patch.safetensors"
    if (
        selected is None
        or gen.sha(measurement) != grade["measurement_sha256"]
        or gen.sha(evidence) != grade["evidence_sha256"]
        or gen.sha(patch) != grade["patch_sha256"]
    ):
        raise ValueError("Independent training evidence changed")
    spec = gen.read(measurement)
    case = spec["case"]
    if (
        fingerprint(case) != grade["case_sha256"]
        or case["split"] != "train"
        or case["panel_sha256"] != grade["panel_sha256"]
        or gen.sha(case["panel"]) != grade["panel_sha256"]
        or spec["patch"] != str(patch)
        or spec["patch_sha256"] != grade["patch_sha256"]
    ):
        raise ValueError("Training measurement belongs to a different case or intervention")
    panel = gen.read(case["panel"])
    score = score_outcomes(
        gen.read(evidence)["rows"], panel["contract"], max_stable_damage=panel["max_stable_damage"]
    )
    if fingerprint(score) != fingerprint({k: grade[k] for k in score}):
        raise ValueError("Training outcome disagrees with independent evidence")


def admitted(attempt):
    session = Path(attempt["directory"])
    grade_path = session.parent / "grade/assessment.json"
    grade = gen.read(grade_path)
    if (
        attempt["grade_sha256"] != gen.sha(grade_path)
        or grade != attempt["grade"]
        or grade.get("session_sha256") != gen.sha(session / "session.json")
        or grade["split"] != "train"
    ):
        raise ValueError("Missing or altered training assessment")
    record = verify_session(session)
    require_healthy_workers(record)
    meta = record["learning"]
    if (
        meta["case_sha256"] != grade["case_sha256"]
        or meta["split"] != "train"
        or record["interruptions"]
        or record["pending"]
        or not record["turns"]
    ):
        raise ValueError("Uncommitted, interrupted or mismatched trajectory")
    _verify_assessment(grade_path.parent, record, grade)
    return record, grade


def _usable(row):
    # A sampled turn can contain several calls. Do not demonstrate a partial
    # success or a command that crashed before the later correction.
    return bool(row["actions"]) and not any(
        o.get("type") == "action_error"
        or o.get("valid") is False
        or o.get("status") in {"execution_error", "not_executed", "memory_exceeded", "timeout"}
        or (action["action"] in {"python", "run", "terminal"} and o.get("status") != "ok")
        for action, o in zip(row["actions"], row["observations"], strict=True)
    )


def supervised(attempts, model):
    """Equal total mass per case, then per distinct decision, then per retained token."""
    tokenizer = tokenizer_for(model)
    examples, rejected = {}, []
    for attempt in attempts:
        if not attempt["grade"]["success"]:
            rejected.append(attempt["directory"])
            continue
        record, grade = admitted(attempt)
        meta = record["learning"]
        if (
            not grade["replayed"]
            or not grade["assisted"]
            or meta["actor"] != "teacher"
            or grade["status"] != "graded"
            or record["phase"] != "finished"
        ):
            raise ValueError("Expected an independently successful demonstration")
        case = grade["case_sha256"]
        for row, generation in zip(
            record["turns"][meta["start_turn"] :], record["generations"][meta["start_turn"] :], strict=True
        ):
            if (
                "teacher" not in generation
                or generation.get("finish_reason") != "stop"
                or generation.get("status") != "response_ready"
            ):
                raise ValueError("Student action in teacher suffix")
            # Failed attempts remain in the history of later corrections.
            if not _usable(row):
                continue
            folder = Path(row["generation"]).parent
            example = teacher_example(gen.read(row["protocol"]), generation["final_response"], tokenizer)
            if example["prompt"] != gen.read(folder / "prompt-tokens.json") or example["tokens"] != gen.read(
                folder / "response-tokens.json"
            ):
                raise ValueError("Supervised token boundary changed")
            examples[(case, fingerprint(example))] = {
                **example,
                "generation": row["generation_sha256"],
                "case": case,
                "assessment": attempt["grade_sha256"],
                "turn": row["turn"],
            }
    counts = Counter(e["case"] for e in examples.values())
    for example in examples.values():
        example["weight"] = 1.0 / len(counts) / counts[example["case"]]
    return sorted(examples.values(), key=lambda e: e["case"]), rejected


def advantages(left, right):
    for grade in (left, right):
        reward = grade["reward"]
        if (
            not grade["eligible_for_rl"]
            or grade["assisted"]
            or grade["split"] != "train"
            or grade["status"] not in ("failed", "graded")
            or type(reward) not in (float, int)
            or not 0 <= reward <= 1
        ):
            raise ValueError("Unavailable or assisted reward")
    for field in (
        "case_sha256",
        "panel_sha256",
        "policy_sha256",
        "state",
        "start_turn",
        "config_sha256",
        "max_turns",
        "wall_seconds",
    ):
        if left[field] != right[field]:
            raise ValueError(f"Unmatched pair: {field}")
    if left["arm_seed"] == right["arm_seed"]:
        raise ValueError("Both arms used the same seed")
    delta = left["reward"] - right["reward"]
    return delta, -delta


def _decisions(record, policy, config, weight):
    meta = record["learning"]
    if (
        meta["actor"] != "student"
        or not meta["capture"]
        or meta["policy"] != policy
        or meta["assisted"]
        or record["model_manifest_sha256"] != policy["base"]
    ):
        raise ValueError("Stale behavior policy or mixed trajectory")
    start = meta["start_turn"]
    if not 0 <= start < len(record["turns"]):
        raise ValueError("Missing new student continuation")
    items = []
    for row, generation in zip(record["turns"][start:], record["generations"][start:], strict=True):
        folder = Path(row["generation"]).parent
        tokens = gen.read(folder / "response-tokens.json")
        request = gen.read(folder / "request.json")
        if (
            generation.get("learning") != {"policy": policy, "capture": True}
            or generation["learning"] != request["learning"]
            or request["protocol"]["config"] != config
            or generation["sampling_seed"] != request["sampling_seed"]
            or generation["status"] not in ("response_ready", "generated")
            or generation.get("finish_reason") not in ("stop", "length", "repetition")
            or not tokens
            or len(tokens) != generation["recorded_generation_tokens"]
            or generation["response_tokens_sha256"] != gen.sha(folder / "response-tokens.json")
            or generation["prompt_tokens_sha256"] != gen.sha(folder / "prompt-tokens.json")
            or generation.get("features_sha256") != gen.sha(folder / "features.safetensors")
        ):
            raise ValueError("Incomplete or changed on-policy decision")
        # Every sampled token, including thinking, rejected calls and EOS, is a
        # policy decision. There are no observation or prefix tokens in this file.
        items.append(
            {
                "file": str(folder / "features.safetensors"),
                "sha256": generation["features_sha256"],
                "tokens": tokens,
                "weight": weight,
                "turn": row["turn"],
                "generation": row["generation_sha256"],
                "seed": request["sampling_seed"],
                "prompt": row["prompt_tokens_sha256"],
            }
        )
    return items


def on_policy(pairs, policy, config, scale):
    if not pairs or type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("Expected pairs and a positive fixed normalization")
    items, stats, used = [], [], set()
    divisor = 2 * len(pairs) * scale
    if not math.isfinite(divisor):
        raise ValueError("On-policy normalization overflowed")
    for pair in pairs:
        (a, left), (b, right) = [admitted(attempt) for attempt in pair]
        delta, opposite = advantages(left, right)
        arms = []
        for record, grade, advantage in ((a, left, delta), (b, right, opposite)):
            identity = (grade["state"], grade["arm_seed"])
            if identity in used:
                raise ValueError("A rollout may only contribute once")
            used.add(identity)
            arms.append(_decisions(record, policy, config, advantage / divisor))
        if arms[0][0]["prompt"] != arms[1][0]["prompt"] or arms[0][0]["seed"] == arms[1][0]["seed"]:
            raise ValueError("Arms did not start at the same prompt with independent seeds")
        if delta and all([i[k] for i in arms[0]] == [i[k] for i in arms[1]] for k in ("tokens", "prompt")):
            raise ValueError("Identical decisions received different rewards. Check replay determinism")
        stats.append(
            {
                "state": left["state"],
                "case_sha256": left["case_sha256"],
                "rewards": [left["reward"], right["reward"]],
                "advantage": delta,
                "assessments": [p["grade_sha256"] for p in pair],
                "directories": [p["directory"] for p in pair],
            }
        )
        if delta:
            items.extend(arms[0] + arms[1])
    return items, stats, divisor


def refit(pairs, policy, config, model):
    """Success-only imitation control on exactly the student draws used by RLOO."""
    tokenizer = tokenizer_for(model)
    tool, end, eot = tokenizer.convert_tokens_to_ids(["<tool_call>", "<|im_end|>", "<|endoftext|>"])
    examples = {}
    for pair in pairs:
        for session, checksum in zip(pair["directories"], pair["assessments"], strict=True):
            grade = gen.read(Path(session).parent / "grade/assessment.json")
            record, _ = admitted({"directory": session, "grade": grade, "grade_sha256": checksum})
            if not grade["success"]:
                continue
            if not (
                grade["eligible_for_rl"]
                and not grade["assisted"]
                and grade["replayed"]
                and grade["status"] == "graded"
            ):
                raise ValueError("Refit requires verified, unassisted student successes")
            case = grade["case_sha256"]
            for item in _decisions(record, policy, config, 0.0):
                turn, tokens = item["turn"], item["tokens"]
                if not _usable(record["turns"][turn]):
                    continue
                # The native parser ends reasoning at the first tool call even
                # without </think>. Keep the sampled call through either Bonsai EOS.
                if (
                    tokens[-1] not in (end, eot)
                    or any(t in (end, eot) for t in tokens[:-1])
                    or tool not in tokens
                ):
                    raise ValueError("Missing or ambiguous sampled tool-call boundary")
                offset = tokens.index(tool)
                key = (case, item["prompt"], fingerprint(tokens))
                examples[key] = {**item, "case": case, "offset": offset, "assessment": checksum}
    counts = Counter(e["case"] for e in examples.values())
    for e in examples.values():
        e["weight"] = 1.0 / len(counts) / counts[e["case"]] / (len(e["tokens"]) - e["offset"])
    return list(examples.values())
