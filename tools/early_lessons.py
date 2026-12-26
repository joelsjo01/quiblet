"""Re-execute observed early actions as unlabelled context before a verified edit."""

from pathlib import Path

from quiblet.learning import batches
from quiblet.supervision import fingerprint
from tools import lesson_trials, repair_candidates, teaching_queue
from tools.edit_study import inputs

# One example per usable opening. The other two starts had execution errors.
# Use public-supported methods. Do not copy the student's unsuccessful actions
# into the supervised targets, or repeatedly teach an obvious finish(test=0).
OPENINGS = (
    ("trial-136", 1, "channels"),
    ("trial-138", 1, "spectral"),
    ("trial-140", 1, "margin"),
    ("trial-144", 1, "sparse"),
    ("trial-146", 1, "distill"),
    ("trial-148", 2, "residual"),
    ("trial-150", 1, "contrast"),
    ("trial-152", 1, "blend-75"),
    ("trial-154", 1, "attention"),
)


def _observed(original, source, count, name):
    snapshot = original._prefix(source)
    if snapshot:
        digest = snapshot["session_sha256"]
        record = inputs._read(Path(snapshot["directory"]) / "session.json", digest)
    else:
        # A terminated attempt cannot be resumed. Its earlier actions are
        # still useful as a script to rerun from a clean workspace.
        record, grade = batches.admitted(original.results[source])
        digest = grade["session_sha256"]
        if record["termination"] != "repeated_stagnation" or grade["submitted"]:
            raise ValueError("Unexpected student termination")
    job = next(j for j in original.plan["jobs"] if j["id"] == source)
    case = job["case"]
    if (
        job["kind"] != "prefix"
        or record["learning"] != original._meta(job, {}, student=True)
        or not 0 < count < len(record["turns"])
    ):
        raise ValueError("Wrong student opening")
    opening = []
    for row in record["turns"][:count]:
        if not batches._usable(row) or len(row["actions"]) != 1:
            raise ValueError("Expected a complete observed action")
        [action] = row["actions"]
        if action["action"] not in ("scores", "python", "search"):
            raise ValueError("Only replay public observations before any tests")
        opening.append(action)
    origin = dict(
        job=source,
        session=digest,
        seed=job["seed"],
        actions=fingerprint(opening),
    )
    return lesson_trials.lesson(case, name, repair_candidates.PROGRAMS[name], opening, origin=origin)


def detailed_choices(case, winner, other):
    """Rebuild two comparisons where pooled recovery and preservation disagree."""
    for selected in (0, 1):
        order = [other, winner] if selected else [winner, other]
        job = teaching_queue.script(
            case,
            f"order-{selected}",
            order,
            selected,
            pair="details",
            teach_edit=False,
            gains=teaching_queue.GAINS[case, winner],
        )
        steps = job["teacher"]["actions"]
        steps[2:2] = [dict(action="scores", view="summary", test=i, split="verify", limit=8) for i in (0, 1)]
        job.update(labels=[4], exclude=[0, 1, 2, 3, 5], origin=None)
        yield job


def jobs(original):
    return [
        lesson_trials.lesson("train-enjp", "spectral", repair_candidates.PROGRAMS["spectral"]),
        *[_observed(original, *spec) for spec in OPENINGS],
        *detailed_choices("banking", "margin", "distill"),
        *detailed_choices("orders", "sparse", "blend-50"),
    ]


if __name__ == "__main__":
    lesson_trials.collect("early", 5201, jobs, [__file__])
