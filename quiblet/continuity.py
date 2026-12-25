"""Small public projections. Never infer a historical file version from today's workspace."""

import json
import re
from pathlib import Path

from . import investigator as gen

WRITERS = {"python", "run", "terminal", "write", "edit", "research"}


def edit_history(turns, query, offset):
    """Search public calls in order. Retrieving evidence must not create new search hits."""
    needle = query.casefold()
    hits = []
    for row in turns:
        for action, obs in zip(row["actions"], row["observations"], strict=False):
            tool = action["action"]
            if tool in {"search", "recall"}:
                continue
            if needle and needle not in json.dumps([action, obs], ensure_ascii=False).casefold():
                continue
            hit = dict(turn=row["turn"] + 1, tool=tool, recall=obs["evidence_artifact"]["id"])
            for key in ("test", "command", "status", "valid"):
                if key in obs:
                    hit[key] = obs[key]
            hits.append(hit)
    end = offset + 10
    return dict(matches=hits[offset:end], total=len(hits), next_offset=end if end < len(hits) else None)


def changes(before, after, call):
    """Bind each changed patch to the precise call that created, replaced or deleted it."""
    return [
        {"path": name, "before": before.get(name), "after": after.get(name), "call": call}
        for name in sorted(before.keys() | after.keys())
        if name.endswith(".safetensors") and before.get(name) != after.get(name)
    ]


def _source(action, observation, directory):
    command = observation.get("command")
    if type(command) is not int or action["action"] not in ("python", "run"):
        return {}
    if action["action"] == "run":
        script = Path(directory) / f"command-{command:03d}-script.py"
        if script.is_symlink() or gen.sha(script) != observation["script"]["sha256"]:
            raise ValueError("Archived patch source changed")
        text = script.read_text()
    else:
        text = action["code"]
    # Show actual assignment lines rather than inferring the scientific method.
    # This is explicitly an excerpt, never proof that a line was reached.
    lines = [line.strip() for line in text.splitlines() if not line.lstrip().startswith("#")]
    relevant = [line for line in lines if re.search(r"\]\s*[-+*/]?=|\.(?:copy_|add_|lerp_)\(", line)]
    snippet = " ".join((relevant or [line for line in lines if "=" in line])[-2:])
    return {"inspect_source": command, "source_excerpt": snippet[:240]}


def _origin(turns, path, digest, directory, historical):
    for row in reversed(turns):
        if historical:
            # Old sessions have no per-call file hashes. A mentioned filename
            # is useful for lookup but cannot establish which bytes were measured.
            for action, obs in reversed(list(zip(row["actions"], row["observations"], strict=False))):
                if (
                    action["action"] == "python"
                    and path in action["code"]
                    and "save" in action["code"]
                    and obs.get("status") == "ok"
                ):
                    return {"possible_source_unverified": _source(action, obs, directory)}
        else:
            for delta in reversed(row["patch_changes"]):
                if delta["path"] == path:
                    if delta["after"] != digest:
                        return {}
                    i = delta["call"]
                    if i is None:
                        return {}
                    return {
                        "written_at_turn": row["turn"],
                        **_source(row["actions"][i], row["observations"][i], directory),
                    }
    return {}


def measurement(directory, turns, action, observation, *, historical=False):
    """Use only the immutable public rows of this benchmark and strictly earlier calls."""
    number = observation["result"]
    if number != len(turns) or observation["rows_file"] != f"result-{number}.json":
        raise ValueError("Invalid benchmark ordering or public result path")
    report = Path(directory) / "benchmarks" / str(number) / "result.json"
    if report.is_symlink() or gen.sha(report) != observation["report_sha256"]:
        raise ValueError("Measured benchmark report changed")
    request = gen.read(report)["request"]
    path = request["patch"]
    rows_file = Path(directory) / "public-scores" / observation["rows_file"]
    if rows_file.is_symlink():
        raise ValueError("Published patch score rows changed")
    rows = gen.read(rows_file)
    result = {
        "result": number,
        "file": path,
        "sha256": observation["patch_sha256"],
        "split": observation["split"],
        "questions": len(rows),
        "sample": "selected IDs" if "ids" in request else "benchmark selection",
        "rows": observation["rows_file"],
    }
    if "split_questions" in observation:
        result.update(split_questions=observation["split_questions"], coverage=observation["coverage"])
        if "ids" not in request:
            result.pop("sample")
    if "method" in action:
        result["method_unverified"] = action["method"][:240]
    result.update(_origin(turns, path, result["sha256"], directory, historical))
    binary = [r for r in rows if "candidate_correct" in r]
    if binary:
        result["correct"] = [sum(r["candidate_correct"] for r in binary), len(binary)]
    if changes := observation.get("metric_delta_vs_updated"):
        result["metric_delta_vs_updated"] = changes
    elif metrics := observation.get("totals", {}).get("continuous_metrics"):
        result["continuous_metrics"] = metrics
    if binary and "reference_correct" in binary[0]:
        losses = [r for r in binary if r["reference_correct"] and not r["updated_correct"]]
        gains = [r for r in binary if not r["reference_correct"] and r["updated_correct"]]
        stable = [r for r in binary if r["reference_correct"] and r["updated_correct"]]
        result.update(
            recovered=[sum(r["candidate_correct"] for r in losses), len(losses)],
            gains_kept=[sum(r["candidate_correct"] for r in gains), len(gains)],
            stable_broken=[sum(not r["candidate_correct"] for r in stable), len(stable)],
        )
        for label, group in (("unrecovered", losses), ("lost_gain", gains), ("new_damage", stable)):
            ids = [r["id"] for r in group if not r["candidate_correct"]]
            if ids:
                result[label] = ids
    return result


def _file_status(sample, versions):
    current = versions.get(sample["file"]) if versions is not None else None
    return (
        "unrecorded"
        if versions is None
        else "missing"
        if current is None
        else "matches"
        if current == sample["sha256"]
        else "replaced"
    )


def summarize(sample, versions):
    """Attach current status separately from the historical measurement."""
    row = {**sample, "file_now": _file_status(sample, versions)}
    for key in ("unrecovered", "lost_gain", "new_damage"):
        if key in row:
            ids = row[key]
            row[key] = [s[:80] for s in ids[:4]]
            if len(ids) > 4:
                row[key + "_more"] = len(ids) - 4
    return row


def _test_result(turn):
    """A completed test is exclusive. A rejected call has no test number."""
    if turn["actions"] and turn["actions"][0]["action"] == "test":
        observation = turn["observations"][0]
        if "test" in observation:
            return observation
    return None


def rebuild_after_test(policy, last_turn):
    return bool(policy and policy.get("rebuild_after_test") and last_turn and _test_result(last_turn))


def test_memory_policy(policy, record, turn):
    """A scripted fork changes only the student's reconstructed evidence."""
    diagnostic = record.get("harness_diagnostic")
    if diagnostic and turn >= diagnostic["turns"]:
        return diagnostic["test_memory"]
    return policy.get("test_memory", "current")


def _test_counts(counts):
    """Project the ordinary and catalog public score formats onto the same denominators."""
    row = {"questions": counts["questions"]}
    if "regressed_in_update" in counts:
        losses, gains = counts["regressed_in_update"], counts["gained_in_update"]
        lost_gains = counts["gains_lost_by_patch"]
        newly_wrong = counts["previously_correct_lost_by_patch"]
    elif "losses" in counts:
        losses, gains = counts["losses"], counts["gains"]
        lost_gains = gains - counts["gains_kept"]
        newly_wrong = counts["newly_wrong"]
    else:
        losses = None  # Continuous-only scores have no binary controls.
    if losses is not None:
        row.update(
            recovered=[counts["recovered"], losses],
            gains_kept=[gains - lost_gains, gains],
            stable_broken=[newly_wrong - lost_gains, counts["updated_correct"] - gains],
        )
    if metrics := counts.get("continuous_metrics"):
        row["metric_delta_vs_updated"] = {
            name: {
                "questions": values["questions"],
                "delta": values["candidate_mean"] - values["updated_mean"],
            }
            for name, values in metrics.items()
        }
    return row


def _edit_counts(row):
    """Distinguish retained counts from their denominators on the rendered copy."""
    for key in ("recovered", "gains_kept", "stable_broken"):
        if key in row:
            observed, eligible = row[key]
            row[key] = f"{observed} of {eligible}" if eligible else "none eligible"
    return row


def _display_counts(counts, *, inline_edit):
    row = _test_counts(counts)
    return _edit_counts(row) if inline_edit else row


def _test_memory(observation, *, detailed, inline_edit):
    """Use only the committed public tool response. The archive retains all omitted rows."""
    memory = {"recall": observation["evidence_artifact"]["id"]}
    if not observation["valid"]:
        memory["failure"] = (observation.get("error") or observation["execution"]["status"])[:240]
        return memory
    result = observation["development"]
    memory["public_limit_per_split"] = result.get("public_limit_per_split", "all")
    for split in ("fit", "verify"):
        scores = result["scores"][split]
        row = _display_counts(scores["totals"], inline_edit=inline_edit)
        if detailed:
            groups = scores["by_behavior"]
            row["by_behavior"] = {
                name: _display_counts(groups[name], inline_edit=inline_edit) for name in sorted(groups)[:4]
            }
            if len(groups) > 4:
                row["more_behaviors"] = len(groups) - 4
            if changes := scores.get("changed_ids"):
                row["changed_id_examples"] = {
                    kind: [key[:80] for key in ids[:3]] for kind, ids in changes.items()
                }
        memory[split] = row
    return memory


def _edit_budget(limit, attempts, valid):
    return {"test_attempts_left": limit - attempts, "available_for_finish": list(valid)}


def _workspace(briefing, turns, tests, *, edit_limit):
    """Compare entire Python trees, including helpers. Never read a live file during replay."""
    sources = turns[-1]["python_sources"] if turns else {}
    briefing["python_files"] = [name[:160] for name in sorted(sources)[:8]]
    if len(sources) > 8:
        briefing["more_python_files"] = len(sources) - 8
    valid = [i for i, t in enumerate(tests) if t["valid"]]
    briefing["valid_tests"] = len(valid)
    if edit_limit and tests:
        briefing.update(_edit_budget(edit_limit, len(tests), valid))
    # Keep two measured versions in view even after a string of failed revisions.
    recent = set(valid[-2:])
    for i in reversed(range(len(tests))):
        if len(recent) >= 12:
            break
        recent.add(i)
    briefing["tested_candidates"] = [
        {"test": i, "strategy": tests[i]["strategy"][:160], "valid": tests[i]["valid"]}
        for i in sorted(recent)
    ]
    for candidate in briefing["tested_candidates"]:
        if not candidate["valid"]:
            continue
        test = tests[candidate["test"]]
        files = test["files"]
        candidate.update(
            strategy_sha256_prefix=files[test["strategy"]][:12],
            patch_sha256_prefix=test["patch_sha256"][:12],
        )
        if edit_limit:
            candidate["self_contained"] = True
            continue
        tested = {name: digest for name, digest in files.items() if name.endswith(".py")}
        candidate.update(
            strategy_matches=sources.get(test["strategy"]) == files[test["strategy"]],
            python_files_match=tested == sources,
        )


def compact_briefing(
    briefing,
    turns,
    versions,
    *,
    track_patches,
    test_memory="current",
    workspace_tests=None,
    edit_limit=None,
):
    """Keep immutable IDs in the archive and use command/result numbers in the live window."""
    # Guided turns are one-based in search and host updates. Test and command IDs stay zero-based.
    offset = 1 if edit_limit else 0
    briefing["activity"] = [[r["turn"] + offset, r["action"]] for r in briefing["activity"][-4:]]
    if edit_limit and "loop_notice" in briefing:
        briefing["loop_notice"]["turn"] += 1
    briefing["command_index"] = [{k: r[k] for k in ("command", "status")} for r in briefing["command_index"]]
    briefing["public_artifact_index_page"] = {
        "retrieval": "search(query) finds older evidence. recall(id) pages an archived result."
    }
    if note := briefing["memory"]:
        briefing["memory"] = {
            "excerpt": note["excerpt"],
            "status": note["status"],
            "recall": note["artifact"]["id"],
        }
    for test in briefing["tested_candidates"]:
        test.pop("evidence")
    if workspace_tests is not None:
        _workspace(briefing, turns, workspace_tests, edit_limit=edit_limit)
    if test_memory != "current" and briefing["tested_candidates"]:
        candidates = briefing["tested_candidates"]
        # A failed revision should not evict useful measurements. The bounded
        # edit workspace has room for every attempt, including the first one.
        if not edit_limit:
            measured = [test for test in candidates if test.get("valid")][-2:]
            candidates = [*measured, candidates[-1]]
        recent = {test["test"]: test for test in candidates}
        for turn in reversed(turns):
            obs = _test_result(turn)
            if obs and obs["test"] in recent:
                candidate = recent.pop(obs["test"])
                candidate.update(
                    _test_memory(obs, detailed=test_memory == "detailed", inline_edit=bool(edit_limit))
                )
                if "patch_tensors" in obs:
                    candidate["patch_tensors"] = obs["patch_tensors"]
            if not recent:
                break
    if track_patches:
        samples = [r["measurement"] for r in turns if r.get("measurement")]
        briefing["public_experiments"] = [summarize(s, versions) for s in samples[-3:]]
        briefing["earlier_results"] = [s["result"] for s in samples[:-3][-12:]]


def history_view(history, turns, policy, now, deadline, *, max_turns=None, workspace=False, edit_limit=None):
    """Annotate the rendered copy, never the canonical exchanges or action targets.

    Append one immutable time update per exchange. Reusing the *recorded* clocks
    is essential for preserving exact prompt prefixes on subsequent turns.
    """
    if len(history) != len(turns):
        raise ValueError("Continuity requires one committed exchange per turn")
    rendered, seen, measurements = [], set(), []
    probe_outputs = {}
    selectable = []
    attempts = 0
    has_valid_test = reminded = False
    for i, exchange in enumerate(history):
        row = turns[i]
        stamp = now if i + 1 == len(turns) else turns[i + 1]["context"]["presented_at"]
        update = {"turn": i + 1, "seconds_left": max(0, int(deadline - stamp))}
        if max_turns is not None:
            update["turns_left"] = max_turns - i - 1
            if edit_limit and update["turns_left"] == 1:
                update["notice"] = "One call left. A new test cannot be submitted on the same turn."
        if workspace:
            before = turns[i - 1]["python_sources"] if i else {}
            after = row["python_sources"]
            if before != after:
                changed = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
                update["python_files_changed"] = [k[:160] for k in changed[:8]]
                if len(changed) > 8:
                    update["more_changes"] = len(changed) - 8
                if has_valid_test:
                    update["version_note"] = (
                        "Earlier tests still select their frozen files. Test revisions separately."
                    )
            if result := _test_result(row):
                has_valid_test = has_valid_test or result["valid"]
                if edit_limit:
                    attempts = result["test"] + 1
                    if result["valid"]:
                        selectable.append(result["test"])
            elif edit_limit and row["actions"] and row["actions"][0]["action"] == "python":
                # Disposable inspections use a turn, never a numbered attempt.
                obs = row["observations"][0]
                stdout = obs.get("stdout", {})
                if obs.get("status") == "ok" and stdout.get("characters") and stdout.get("sha256"):
                    prior = probe_outputs.setdefault(stdout["sha256"], obs["command"])
                    if prior != obs["command"]:
                        update["stdout_identical_to_command"] = prior
            if edit_limit:
                update.update(_edit_budget(edit_limit, attempts, selectable))
        if policy["track_patches"]:
            if row.get("patch_changes"):
                changes = {d["path"]: d["after"] for d in row["patch_changes"]}
                update["changed_files"] = list(changes.items())[-4:]
                affected = [s for s in measurements if s["file"] in changes]
                if affected:
                    update["result_files"] = [[s["result"], _file_status(s, changes)] for s in affected[-12:]]
            if row.get("measurement"):
                measurements.append(row["measurement"])
                sample = summarize(row["measurement"], row.get("patch_versions"))
                if "split_questions" in sample:
                    # The adjacent tool response already shows the scores. Keep provenance
                    # and failure IDs here. A fresh briefing restores the complete summary.
                    for key in (
                        "split",
                        "questions",
                        "coverage",
                        "split_questions",
                        "correct",
                        "recovered",
                        "gains_kept",
                        "stable_broken",
                        "metric_delta_vs_updated",
                    ):
                        sample.pop(key, None)
                update["public_experiment"] = sample
        repeated = []
        for j, (action, obs) in enumerate(zip(row["actions"], row["observations"], strict=False)):
            if action["action"] == "read" and "text" in obs:
                # Match bytes as well as coordinates, so a revised file is always fresh.
                key = (action["path"], action["offset"], obs.get("sha256"), obs["text"])
                if key in seen:
                    repeated.append(j)
                seen.add(key)
        if workspace and repeated and not reminded and not has_valid_test and row["python_sources"]:
            update["reminder"] = (
                "You revisited an unchanged page. No valid strategy test yet. "
                "Use test on a saved investigate function when ready."
            )
            reminded = True
        rendered.append(
            {
                **exchange,
                "update": update,
                "keep_reasoning": policy["keep_reasoning"],
                "workspace": workspace,
                "repeated_reads": repeated,
            }
        )
    return rendered


def compact_result(message, *, repeated, workspace=False, inline_edit=False):
    """Leave every full receipt in the evidence store, including any omitted text."""
    try:
        page = json.loads(message["content"])
    except ValueError:
        return
    if not isinstance(page, dict) or not isinstance(page.get("evidence_artifact"), dict):
        return
    reference = page.pop("evidence_artifact")["id"]
    page["recall"] = reference
    page.pop("execution_working_directory", None)
    if inline_edit and message.get("name") == "scores" and "test" in page:
        _edit_counts(page)
    if workspace and message.get("name") == "test" and page.get("valid"):
        # Preserve both splits, support and metric deltas. The saved observation
        # still contains every behavior, and scores can page through the rows.
        development = page["development"]
        development["scores"] = {
            split: _display_counts(result["totals"], inline_edit=inline_edit)
            for split, result in development["scores"].items()
        }
        if inline_edit:
            # Keep the model's prints. Successful load warnings and snapshot
            # metadata remain available through inspect and recall.
            execution = page.pop("execution")
            for key in ("stdout", "stdout_tail"):
                if execution.get(key, {}).get("text"):
                    page[key] = execution[key]
            page.pop("tested_snapshot", None)
        page["details"] = f'Use scores(test={page["test"]}, split="fit") or split="verify" for details.'
    if message.get("name") == "benchmark" and "split_questions" in page:
        # The full receipt is recallable. Keep one set of paired effects in view.
        page.pop("report_sha256", None)
        page.pop("comparison", None)
        if totals := page.pop("totals", None):
            page["totals"] = {
                key: totals[key]
                for key in (
                    "binary_questions",
                    "reference_correct",
                    "updated_correct",
                    "candidate_correct",
                    "fixes",
                    "newly_wrong",
                )
                if key in totals
            }
    if "command" in page:
        for key in ("stdout", "stderr", "stdout_tail", "stderr_tail"):
            if isinstance(page.get(key), dict):
                page[key].pop("sha256", None)
                if not page[key].get("more") and page[key].get("text") == "":
                    page.pop(key)
        if workspace and not inline_edit and page.get("status") == "execution_error":
            stream = page.get("stderr_tail") or page.get("stderr") or {}
            error = stream.get("text", stream.get("excerpt_end", "")).rstrip().splitlines()
            last = error[-1] if error else ""
            if last.startswith("FileNotFoundError:"):
                page["path_help"] = (
                    'In Python use CASE_DIR / "case.json" for inputs. The working directory '
                    'is already WORKSPACE_DIR. Use "file.py" for a workspace file.'
                )
            elif any(
                key in last for key in ("builtins.safe_open", "builtins.PySafeSlice", "SafetensorError:")
            ):
                page["weight_help"] = (
                    "For checkpoint tensors use case = ResearchCase(CASE_DIR) from lab. "
                    'Iterate names in case.indices["updated"] and call case.weight(name, "updated").'
                )
    if repeated and len(page.get("text", "")) > 1600:
        text = page.pop("text")
        page.update(
            repeated_page=True,
            excerpt_start=text[:800],
            excerpt_end=text[-800:],
            omitted_characters=len(text) - 1600,
            retrieve_full_observation=reference,
        )
    message["content"] = json.dumps(page, separators=(",", ":"), ensure_ascii=False)
