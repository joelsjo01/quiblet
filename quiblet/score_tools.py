"""Read-only projections of public baselines, patch benchmarks and strategy tests."""

from pathlib import Path

from . import investigator as gen
from .public_scores import score_rows, score_view, screen_summary


def baseline_exports(bundle, directory):
    directory.mkdir()
    for split in ("fit", "verify"):
        gen.write(directory / f"{split}.json", score_rows(bundle, split))


def candidate_rows(bundle, report):
    examples = report["examples"]
    answers = {item["id"]: item["answer"] for item in examples}
    if not answers or len(answers) != len(examples) or len(answers) != report["questions"]:
        raise ValueError("Public benchmark returned missing or duplicate answers")
    if "split_questions" in report:
        split = report["split"]
        if (
            split not in ("fit", "verify")
            or type(report["split_questions"]) is not int
            or report["split_questions"] != len(gen.read(Path(bundle) / f"{split}.json"))
        ):
            raise ValueError("Benchmark coverage differs from the public split")
        request = report["request"]
        if (
            not {"ids", "behavior", "limit"} & request.keys()
            and request.get("size") != "half"
            and len(answers) != report["split_questions"]
        ):
            raise ValueError("Incomplete benchmark of the full public split")
    if report.get("format") == "screen":
        rows = score_rows(
            bundle,
            report["split"],
            candidate_answers=answers,
            candidate_grades={item["id"]: item["grade"] for item in examples},
        )
        if report["summary"] != screen_summary(rows):
            raise ValueError("Recorded catalog summary disagrees with its individual grades")
        return rows
    rows = score_rows(bundle, report["split"], candidate_answers=answers)
    grades = {row["id"]: row["candidate_correct"] for row in rows}
    if (
        grades != {item["id"]: item["correct"] for item in examples}
        or sum(grades.values()) != report["correct"]
    ):
        raise ValueError("Saved patch scores disagree with the public grader")
    summary = score_view(rows, split=report["split"])
    if summary["baseline_available"]:
        counts = summary["totals"]
        expected = {
            "regressions": counts["losses"],
            "recovered": counts["recovered"],
            "gains": counts["gains"],
            "gains_kept": counts["gains_kept"],
            "newly_wrong": counts["newly_wrong"],
        }
        if expected != report.get("comparison") or any(
            item[key] != row[key]
            for item, row in zip(examples, rows, strict=True)
            for key in ("reference_correct", "updated_correct")
        ):
            raise ValueError("Reported patch comparison disagrees with its individual grades")
    elif "comparison" in report:
        raise ValueError("Patch comparison requires saved baseline answers")
    return rows


def candidate_file(result):
    return f"result-{result}.json"


def _effects(report, before):
    """Keep row counts separate from metric means and from generated batch size."""
    split_questions = report["split_questions"]
    effects = {
        "split_questions": split_questions,
        "coverage": "full" if report["questions"] == split_questions else "partial",
    }
    counts = before.get("totals", report.get("comparison", {}))
    if "gains" in counts:
        gains, kept = counts["gains"], counts["gains_kept"]
        lost = counts["losses"] if "losses" in counts else counts["regressions"]
        # A newly wrong answer was either a gain or correct at both endpoints.
        stable = (
            counts["updated_correct"] if "updated_correct" in counts else before["updated_correct"]
        ) - gains
        effects.update(
            recovered=[counts["recovered"], lost],
            gains_kept=[kept, gains],
            stable_broken=[counts["newly_wrong"] - (gains - kept), stable],
        )
    if metrics := counts.get("continuous_metrics"):
        effects["metric_delta_vs_updated"] = {
            metric: {
                "questions": scores["questions"],
                "delta": scores["candidate_mean"] - scores["updated_mean"],
            }
            for metric, scores in metrics.items()
        }
    return effects


def benchmark_observation(report, result, report_path):
    fields = (
        "split",
        "questions",
        "correct",
        "comparison",
        "generated_questions",
        "baseline_reused",
        "patch_sha256",
    )
    before = {}
    if report.get("format") == "screen":
        before["totals"] = report["summary"]["totals"]
    if "comparison" in report:
        for role in ("reference", "updated"):
            field = role + "_correct"
            before[field] = sum(row[field] for row in report["examples"])
    # Older immutable session receipts predate split sizes and must replay byte for byte.
    effects = _effects(report, before) if "split_questions" in report else {}
    return {
        **effects,
        **{k: report[k] for k in fields if k in report},
        **before,
        "result": result,
        "report_sha256": gen.sha(report_path),
        "rows_file": candidate_file(result),
    }


def _test_rows(bundle, test, split):
    """Reconstruct only the measured prefix of a public split from the host's test receipt."""
    report = test["development"]
    limit = test.get("public_limit_per_split")
    info = gen.read(bundle / "case.json")
    if (
        report["phase"] != "complete"
        or report["case_id"] != info["case_id"]
        or report["patch"]["sha256"] != test["patch_sha256"]
        or report.get("public_limit_per_split") != limit
        or limit is not None
        and (type(limit) is not int or limit <= 0)
    ):
        raise ValueError("Public test receipt differs from the measured case, patch or limit")
    scores = report["scores"][split]
    if info.get("screen_benchmark"):
        measurement = report["inference"][split]
        rows = candidate_rows(
            bundle,
            {
                "split": split,
                "format": "screen",
                "summary": scores["summary"],
                "examples": measurement["examples"],
                "questions": measurement["questions"],
            },
        )
        questions = gen.read(bundle / f"{split}.json")
        if [row["id"] for row in rows] != [q["id"] for q in questions[:limit]]:
            raise ValueError("Public test answers differ from the requested question IDs")
        return rows, len(questions)

    # Ordinary tests retain grades, not answer text. Never reconstruct an answer
    # from a cache or expose endpoint grades that a blind case did not publish.
    questions = score_rows(bundle, split)
    rows = questions[:limit]
    proposed = scores["grades"]["proposed"]
    if (
        proposed.keys() != {r["id"] for r in rows}
        or not all(type(v) is bool for v in proposed.values())
        or scores["totals"]["n"] != len(rows)
        or scores["totals"]["correct"] != sum(proposed.values())
    ):
        raise ValueError("Public test grades differ from the measured questions")
    for row in rows:
        row["candidate_correct"] = proposed[row["id"]]
        for role in ("reference", "updated"):
            field = role + "_correct"
            if field in row and scores["grades"][role][row["id"]] is not row[field]:
                raise ValueError("Public test grades differ from the saved baselines")
    return rows, len(questions)


def lookup(directory, action, previous, tests=()):
    options = {
        k: action[k] for k in ("view", "behavior", "id", "row", "field", "offset", "limit") if k in action
    }
    split = action.get("split", "fit")
    if split not in ("fit", "verify"):
        raise ValueError("Public scores are available for fit and verify")
    if "test" in action:
        if "result" in action:
            raise ValueError(
                "Use scores(test=N) for a strategy or scores(result=N) for a benchmark, separately."
            )
        index = action["test"]
        if type(index) is not int or not 0 <= index < len(tests) or tests[index]["valid"] is not True:
            raise ValueError("Use the number of a valid strategy test. For a benchmark use scores(result=N).")
        test = tests[index]
        rows, size = _test_rows(Path(directory).parent / "case", test, split)
        page = score_view(rows, split=split, **options)
        before = {"totals": page["totals"]} if "totals" in page and "behavior" not in options else {}
        effects = _effects({"questions": len(rows), "split_questions": size}, before)
        return {
            **page,
            **effects,
            "test": index,
            "strategy": test["strategy"],
            "strategy_sha256": test["files"][test["strategy"]],
            "patch_sha256": test["patch_sha256"],
            "questions": len(rows),
            "candidate_answers_available": "candidate_answer" in rows[0],
        }
    result = action.get("result")
    if "result" not in action:
        filename = f"{split}.json"
    else:
        if type(result) is not int or result not in previous:
            raise ValueError("Unknown benchmark result. For a strategy test use scores(test=N).")
        split = previous[result]["split"]
        if action.get("split", split) != split:
            raise ValueError(f"Result {result} measured {split}. Omit split or use {split}.")
        filename = candidate_file(result)
    if split not in ("fit", "verify"):
        raise ValueError("Public scores are available for fit and verify")
    page = score_view(gen.read(Path(directory) / filename), split=split, **options)
    return {**page, "rows_file": filename, **({"result": result} if result is not None else {})}
