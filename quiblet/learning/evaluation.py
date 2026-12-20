"""Compare complete, matched, unaided starts. Training results are descriptive only."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from ..cases import digest, publish_json, read_json


def _summary(rows):
    measured = [r for r in rows if r["status"] == "graded"]
    # Historical assessments reported pooled transitions only.
    targeted = measured and all("objective" in r for r in measured)
    return {
        "attempts": len(rows),
        "statuses": dict(Counter(r["status"] for r in rows)),
        "successes": sum(r["success"] for r in rows),
        "success_rate": fmean(r["success"] for r in rows),
        "submissions": sum(r["submitted"] for r in rows),
        "unchanged": sum(r.get("unchanged", False) for r in rows),
        "replayed": sum(r["replayed"] for r in rows),
        "graded_repair_means": {
            k: fmean(r["families"][k] for r in measured) if measured else None
            for k in ("R", "G", "D", "recovered", "retained", "damaged", "newly_wrong")
        },
        "graded_objective_means": {
            k: fmean(r["objective"][k] for r in measured) if targeted else None
            for k in ("R", "G", "D", "recovered", "retained", "damaged")
        },
        "totals": {
            k: sum(r[k] for r in rows)
            for k in (
                "investigation_seconds",
                "assessment_seconds",
                "paid_usd",
                "paid_eur",
                "turns",
                "tests",
                "output_tokens",
            )
        },
    }


def _groups(cases):
    """Treat related lineages, variants and target families as a single sensitivity unit."""
    components = []
    for key, case in cases.items():
        labels = {(k, case[k].casefold()) for k in ("lineage", "mechanism", "family")}
        members = {key}
        for old_labels, group in components.copy():
            if labels.intersection(old_labels):
                components.remove((old_labels, group))
                labels.update(old_labels)
                members.update(group)
        components.append((labels, members))
    return [sorted(group) for _, group in components]


def compare_attempts(arms, *, baseline):
    """Map named policies to assessment records. A missing arm is never a loss or a tie."""
    if len(arms) < 2 or baseline not in arms:
        raise ValueError("Provide a named baseline and at least one other policy")
    expected = None
    policies, comparison, cases, splits = {}, {}, {}, set()
    for name, attempts in arms.items():
        by_start = {}
        for row in attempts:
            if (
                row["actor"] != "student"
                or row["assisted"]
                or row["start_turn"] != 0
                or row["split"] not in ("train", "development")
                or not row["policy_sha256"]
                or row["status"] not in ("graded", "failed", "inconclusive", "infra_error")
                or (row["status"] == "graded" and not (row["submitted"] and row["replayed"]))
                or (row["success"] and row["status"] != "graded")
            ):
                raise ValueError("Only complete, auditable unaided starts can be compared")
            key = row["case_id"], row["arm_seed"]
            if key in by_start:
                raise ValueError("Repeated attempt on the same case and seed")
            if policies.setdefault(name, row["policy_sha256"]) != row["policy_sha256"]:
                raise ValueError("Policy changed within one comparison arm")
            splits.add(row["split"])
            labels = {
                k: row[k] for k in ("case_sha256", "panel_sha256", "kind", "lineage", "family", "mechanism")
            }
            if cases.setdefault(row["case_id"], labels) != labels:
                raise ValueError("Different case or panel under one case ID")
            by_start[key] = row
        if not by_start or (expected is not None and by_start.keys() != expected.keys()):
            raise ValueError("Unmatched case/seed coverage")
        if expected is not None:
            for start, row in by_start.items():
                for field in (
                    "config_sha256",
                    "model_sha256",
                    "sources_sha256",
                    "max_turns",
                    "wall_seconds",
                    "first_prompt_sha256",
                ):
                    if row[field] != expected[start][field]:
                        raise ValueError(f"Unmatched start or budget: {field}")
        expected = by_start
        comparison[name] = by_start
    if len(splits) != 1 or len(set(policies.values())) != len(policies):
        raise ValueError("Use one split and distinct policies")
    report = {"baseline": baseline, "policies": policies, "split": splits.pop(), "strata": {}}
    for kind in sorted({c["kind"] for c in cases.values()}):
        selected = {k: c for k, c in cases.items() if c["kind"] == kind}
        groups = _groups(selected)
        summaries, rates = {}, defaultdict(dict)
        for name, attempts in comparison.items():
            rows = defaultdict(list)
            for (key, _), attempt in attempts.items():
                if key in selected:
                    rows[key].append(attempt)
            per_case = {k: _summary(v) for k, v in rows.items()}
            rates[name] = {k: v["success_rate"] for k, v in per_case.items()}
            summaries[name] = {
                **_summary([r for rs in rows.values() for r in rs]),
                "by_case": per_case,
                "case_mean_success_rate": fmean(rates[name].values()),
            }
        paired = {}
        for name in arms.keys() - {baseline}:
            deltas = {key: rates[name][key] - rates[baseline][key] for key in selected}
            leave_out = [
                fmean(v for k, v in deltas.items() if k not in group)
                for group in groups
                if len(group) < len(deltas)
            ]
            paired[name] = {
                "success_rate_differences": deltas,
                "case_mean_difference": fmean(deltas.values()),
                "leave_one_group_out_range": [min(leave_out), max(leave_out)] if leave_out else None,
            }
        report["strata"][kind] = {
            "cases": selected,
            "related_groups": groups,
            "arms": summaries,
            "paired": paired,
        }
    report["interpretation"] = (
        "All audited attempts count. Repair means condition on graded submissions. "
        "Group deletion measures sensitivity, not a population confidence interval. "
        "Costs cover these attempts and checking only."
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", type=Path, help="JSON mapping policy names to lists of assessment.json paths")
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", required=True)
    args = parser.parse_args()
    files = read_json(args.arms)
    data = {name: [read_json(p) for p in paths] for name, paths in files.items()}
    result = compare_attempts(data, baseline=args.baseline)
    result["assessments"] = {
        name: [{"path": p, "sha256": digest(p)} for p in paths] for name, paths in files.items()
    }
    publish_json(args.output, result)
    print(args.output)
