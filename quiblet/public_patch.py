"""Measure a saved, data-only patch on the investigator's public questions."""

import os
import time
from pathlib import Path

from .cases import digest, publish_json, read_json
from .research_investigator import ROOT, controlled_process, relative_file
from .research_workspace import DEFAULT_RSS_LIMIT
from .supervision import ControlledInterrupt


class InvalidBenchmarkInput(ValueError):
    """A rejected patch or question selection that the investigator can correct."""


def run_patch_benchmark(
    bundle, workspace, action, output, *, interpreter, control, private_manifest=None, episode_cache=False
):
    """Run one public measurement; output is a new host-owned directory per call."""
    try:
        return _run(bundle, workspace, action, output, interpreter, control, private_manifest, episode_cache)
    except FileExistsError as error:
        raise FileExistsError("A public benchmark record already exists for this call") from error
    except OSError as error:
        # Paths on host-side I/O errors can identify the private study.
        raise ValueError("The host could not read, execute or save the public benchmark") from error


def _run(bundle, workspace, action, output, interpreter, control, private_manifest, episode_cache):
    bundle, workspace, output = (Path(p).resolve() for p in (bundle, workspace, output))
    if any(output.is_relative_to(root) for root in (bundle, workspace)):
        raise ValueError("Benchmark records and answer cache must be outside the public case and workspace")
    if (
        not {"patch"}
        <= action.keys()
        <= {"action", "patch", "split", "behavior", "limit", "seed", "ids", "size"}
        or action.get("action", "benchmark") != "benchmark"
    ):
        raise ValueError("Invalid public benchmark request")
    if action.get("split", "fit") not in ("fit", "verify"):
        raise ValueError("Public benchmark splits are fit and verify")
    if "size" in action and (action["size"] not in ("half", "full") or {"limit", "ids"} & action.keys()):
        raise ValueError("Use size (half or full), a question limit, or explicit question IDs")
    patch = relative_file(workspace, action["patch"])
    if patch.suffix != ".safetensors":
        raise ValueError("Patch must be a regular safetensors file")
    output.mkdir(parents=True, exist_ok=False)
    publish_json(output / "request.json", action)
    # -I excludes cwd, PYTHONPATH and user packages. Only the trusted repository
    # is added, even if workspace code is named quiblet, torch or sitecustomize.
    command = [
        str(Path(interpreter).absolute()),
        "-I",
        "-c",
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "from quiblet.public_patch import _worker; _worker(*sys.argv[2:])",
        str(ROOT),
        str(bundle),
        str(workspace),
        str(output),
    ]
    if private_manifest is not None:
        command.append(str(Path(private_manifest).resolve()))
    if episode_cache:
        if private_manifest is None:
            raise ValueError("An episode needs a registered case")
        command.append("episode")
    report = output / "result.json"
    process = controlled_process(command, report, control=control, rss_limit_bytes=DEFAULT_RSS_LIMIT)
    if event := process.get("supervision"):
        raise ControlledInterrupt(event)
    if process["status"] != "ok" or not report.is_file():
        error = output / "error.json"
        if process["status"] == "memory_exceeded":
            message = f"worker exceeded its {DEFAULT_RSS_LIMIT:,}-byte resident-memory safeguard"
        elif process["status"] == "monitor_failed":
            message = "worker memory usage could not be monitored"
        else:
            message = (
                read_json(error)["message"]
                if error.is_file()
                else f"worker exited with code {process['returncode']}"
            )
        raise ValueError(f"Public benchmark failed: {message}")
    return read_json(report)


def _worker(bundle, workspace, output, private_manifest=None, scope=None):
    """Entered only by the isolated trusted child; model-written files are data."""
    output = Path(output)
    # ResearchCase caches complete canonical generation batches beneath this
    # root. Python experiments have a separate, investigator-writable cache.
    os.environ["WORKSPACE_DIR"] = str(output.parent)
    try:
        result = _measure(
            Path(bundle),
            Path(workspace),
            read_json(output / "request.json"),
            private_manifest,
            episode_cache=scope == "episode",
        )
        publish_json(output / "result.json", result)
    except Exception as error:
        # Native/library tracebacks may include host paths. Forward the public
        # patch/selection diagnostic only; the complete exception goes to the
        # host-owned process log.
        invalid_input = isinstance(error, InvalidBenchmarkInput)
        message = (
            str(error)
            if invalid_input
            else "The measurement could not be completed; the host recorded the error"
        )
        publish_json(
            output / "error.json",
            {"type": type(error).__name__, "message": message, "invalid_input": invalid_input},
        )
        raise


def measure_screen_rows(bundle, private, patch, identity, split, ids):
    """Run the same frozen catalog graders on an explicitly public selection."""
    from .public_scores import score_rows, screen_summary
    from .screen_selection import measure_selection

    screen = private["screen"]
    directory = Path(screen["directory"])
    if (
        digest(bundle / "case.json") != private["bundle_sha256"]
        or digest(directory / "manifest.json") != screen["manifest_sha256"]
    ):
        raise ValueError("Public case has a different registered benchmark")
    if (
        split not in ("fit", "verify")
        or not ids
        or len(ids) != len(set(ids))
        or not set(ids) <= set(screen["public_ids"][split])
        or set(ids) & set(screen["heldout_ids"])
    ):
        raise ValueError("Unexpected question outside this public selection")
    cache = Path(private["bundle"]).parent / ".screen-measurements"
    measured = measure_selection(directory, Path(patch), ids, cache)
    if measured.keys() != set(ids) or any(measured[key]["id"] != key for key in ids):
        raise ValueError("Catalog measurement returned different questions")
    answers = {key: measured[key]["answer"] for key in ids}
    grades = {key: measured[key]["grade"] for key in ids}
    rows = score_rows(bundle, split, candidate_answers=answers, candidate_grades=grades)
    return {
        "format": "screen",
        "split": split,
        "questions": len(ids),
        "summary": screen_summary(rows),
        "patch_sha256": identity["sha256"],
        "baseline_reused": identity["empty"],
        "generated_questions": sum(measured[key]["generated_questions"] for key in ids),
        "examples": [{"id": key, "answer": answers[key], "grade": grades[key]} for key in ids],
    }


def _episode_case(private, bundle):
    """Use the verified session copy. Both public evaluators cache beside their bundle."""
    bundle = Path(bundle).resolve()
    if (
        bundle.name != "case"
        or bundle.parent == Path(private["bundle"]).resolve().parent
        or digest(bundle / "case.json") != private["bundle_sha256"]
    ):
        raise ValueError("Expected the episode's copy of the registered public bundle")
    return {**private, "bundle": str(bundle)}


def evaluate_public_test(private_manifest, patch, output, *, limit=None, episode_bundle=None):
    """Keep candidate work local to this episode, including across benchmark and test calls."""
    from . import causal_case, causal_evaluation, causal_lab
    from .research_case import validate_patch

    if episode_bundle is None:
        return causal_case.evaluate_patch(private_manifest, patch, output, limit=limit)
    started = time.monotonic()
    private, info = causal_case.load_private(private_manifest)
    private = _episode_case(private, episode_bundle)
    bundle = Path(private["bundle"])
    identity = validate_patch(bundle, patch)
    case = causal_lab.ResearchCase(bundle)
    # Seed only the public answers shipped with this case. The global cache can
    # also contain candidate results from controls, earlier arms and other studies.
    if not info.get("screen_benchmark") and "development-benchmark.json" in info["files"]:
        answers = read_json(bundle / "development-benchmark.json")["answers"]
        for split in ("fit", "verify"):
            causal_evaluation.seed_public_cache(
                bundle.parent, private, info, split, getattr(case, split), answers[split]
            )
    scores, receipts = causal_evaluation.measure_public(private, info, case, patch, identity, limit)
    report = {
        "phase": "complete",
        "private_sha256": digest(private_manifest),
        "patch": identity,
        "case_id": info["case_id"],
        "scores": scores,
        "inference": receipts,
        "wall_seconds": time.monotonic() - started,
    }
    if limit is not None:
        report["public_limit_per_split"] = limit
    publish_json(output, report)
    return report


def _measure(bundle, workspace, request, private_manifest=None, *, episode_cache=False):
    from safetensors import SafetensorError

    from .causal_lab import ResearchCase
    from .research_case import _verify_bundle, validate_patch

    patch = relative_file(workspace, request["patch"])
    # Workspace actions are serialized. Bind validation, including finite
    # values, to the exact file that supplied the answers if an external editor
    # touches it while the benchmark is running.
    initial = patch.stat()
    try:
        identity = validate_patch(bundle, patch)
    except SafetensorError as error:
        # A corrupt user patch is distinct from a corrupt host model shard.
        raise InvalidBenchmarkInput("Patch must be a readable safetensors file") from error
    except ValueError as error:
        # validate_patch verifies the host bundle first. Recheck on rejection
        # so a changed host input cannot be attributed to the investigator.
        _verify_bundle(bundle)
        raise InvalidBenchmarkInput(str(error)) from error
    case = ResearchCase(bundle)
    options = {key: request[key] for key in ("behavior", "limit", "seed", "ids") if key in request}
    split = request.get("split", "fit")
    try:
        # Validate against the freshly loaded public rows. File reads, inference
        # and grading below this boundary belong to the host.
        _, eligible = case._selection(
            split, options.get("behavior"), options.get("limit"), options.get("seed", 0), options.get("ids")
        )
    except ValueError as error:
        raise InvalidBenchmarkInput(str(error)) from error
    if request.get("size") == "half":
        options["limit"] = (len(eligible) + 1) // 2
    report_name = "development-benchmark.json"
    has_baseline = report_name in case.info["files"]
    if not has_baseline and (bundle / report_name).exists():
        raise ValueError("Unregistered public baseline report")
    saved_endpoint = identity["empty"] and has_baseline
    if case.info.get("screen_benchmark"):
        if private_manifest is None:
            raise ValueError("Catalog benchmark requires its registered host case")
        rows, indices = case._selection(
            split,
            options.get("behavior"),
            options.get("limit"),
            options.get("seed", 0),
            options.get("ids"),
            frozen=True,
        )
        private = read_json(private_manifest)
        if episode_cache:
            private = _episode_case(private, bundle)
        report = measure_screen_rows(
            bundle, private, patch, identity, split, [rows[i]["id"] for i in indices]
        )
    elif saved_endpoint:
        # No replacements means exactly the same weights and generation
        # protocol as the recorded updated endpoint, even for a partial slice.
        before = case.baseline(split, **options)
        examples = [
            dict(row, answer=row["updated_answer"], correct=row["updated_correct"])
            for row in before["examples"]
        ]
        gains = sum(not r["reference_correct"] and r["updated_correct"] for r in examples)
        report = {
            "split": split,
            "behavior": options.get("behavior"),
            "limit": options.get("limit"),
            "seed": options.get("seed", 0),
            "checkpoint": "patched",
            "patch_sha256": identity["sha256"],
            "max_new_tokens": case.info["execution"]["max_new_tokens"],
            "correct": before["correct"]["updated"],
            "questions": len(examples),
            "examples": examples,
            "generated_questions": 0,
            "comparison": {
                "regressions": sum(r["reference_correct"] and not r["updated_correct"] for r in examples),
                "recovered": 0,
                "gains": gains,
                "gains_kept": gains,
                "newly_wrong": 0,
            },
        }
    else:
        report = case.benchmark(split, patch=patch, **options)
    final = relative_file(workspace, request["patch"]).stat()
    if (
        not os.path.samestat(initial, final)
        or initial.st_ctime_ns != final.st_ctime_ns
        or identity["sha256"] != report["patch_sha256"]
    ):
        raise ValueError("The patch changed during measurement; retry with the saved file")
    return {
        **report,
        "request": request,
        "split_questions": len(getattr(case, split)),
        "case_sha256": digest(bundle / "case.json"),
        "baseline_reused": saved_endpoint,
    }
