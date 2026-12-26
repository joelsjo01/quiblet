"""Proposed corrections for the frozen guided workspace. No grade enters the scripts."""

from quiblet.learning.teacher import make_teacher
from quiblet.supervision import fingerprint
from quiblet.team_investigator import ROOT
from quiblet.workspace_tools import team_tools
from tools import teaching_edits, teaching_transfer
from tools.edit_study import collection, data, design, programs
from tools.teaching_histories import history

EDITS = {**programs.PROGRAMS, **teaching_edits.PROGRAMS, **teaching_transfer.PROGRAMS}

# Additional *training* panels qualified for investigation. None of their old
# candidate submissions qualified as demonstrations. Keep all original rules.
EXTRA = {
    "voice-position": "fb0307bcd4c36e824dfb09215a884d5bbf34f50cdff93823c2b4f95b01f19764",
    "weather-digits": "dcd06c63310ff905b16086575242cd1171b3169323a489f93b39c2d74629f6f8",
    "evidence-judge-360": "c7dee37f2fe30fedb10f4653791fdfa79ad554f5e108eb5b81f373964c55f0ae",
    "enjp": "a7d166fb41796a1f4a56d843ab85e02361a90800654efed633b7e2a4dbb866d7",
    "search-query-gen-360": "006b05bfd21f2556760269f4e6194afdb0d679f5b30173d3ec4745738d92d5e3",
}

_ROWS = """w = model.get_input_embeddings().weight
name = next(n for n, p in model.named_parameters() if p is w)
ref = case.weight(name, "reference")
delta = torch.cat([(a.float()-b.float()).norm(dim=1) for a,b in
                   zip(w.split(512),ref.split(512),strict=True)])
ids = delta.topk(min(32,len(delta))).indices
changed = ids[delta[ids] > 0]
old = {ref[i].detach().numpy().tobytes() for i in changed}
matches = sum(w[i].detach().numpy().tobytes() in old for i in changed)
print("changed rows", (delta>0).sum().item(), "largest changes matching old rows", matches, "of", len(changed))
"""


def _context(profile):
    if profile == "rows":
        return [dict(action="scores", view="losses", split="fit", limit=4), dict(action="python", code=_ROWS)]
    if profile == "compare":
        return [dict(action="scores", view=v, split="verify", limit=3) for v in ("losses", "gains")]
    if profile == "strength":
        return [dict(action="scores", view="gains", split="fit", limit=5)]
    if profile == "fraction":
        return [dict(action="scores", view="losses", split="verify", limit=4)]
    if profile == "diagnose":
        return [dict(action="scores", view="losses", split="fit", limit=5)]
    if profile == "recheck":
        return history("short") + [dict(action="scores", view="gains", split="fit", limit=4)]
    if profile == "variant":
        return history("medium") + [dict(action="scores", view="losses", split="verify", limit=3)]
    if profile == "last":
        return history("late") + [
            dict(action="scores", split="verify", view="losses", offset=2, limit=2),
            dict(action="scores", split="verify", view="gains", offset=2, limit=2),
            dict(action="search", query="delta"),
            dict(
                action="python",
                code="print(model.get_output_embeddings().weight.dtype, case.tokenizer.eos_token_id)",
            ),
        ]
    return history(profile) if profile else []


def script(
    case,
    scenario,
    methods,
    chosen,
    *,
    profile=None,
    gains=None,
    teach_edit=True,
    inspect=None,
    check=None,
    pair=None,
):
    """Only a successful selected edit, its useful evidence requests and the final choice get labels."""
    actions = _context(profile)
    labels = []

    def scores(view, test=None):
        page = dict(action="scores", view=view, limit=2)
        if test is not None:
            page.update(test=test, split="verify")
        labels.append(len(actions))
        actions.append(page)

    for i, method in enumerate(methods):
        if i == chosen:
            if inspect:
                scores(inspect, i - 1 if i else None)
            if teach_edit:
                labels.append(len(actions))
        actions.append(dict(action="test", code=EDITS[method]))
    if check:
        scores(check, len(methods) - 1)
    if chosen is None:
        labels.clear()
        actions.append(
            dict(action="stop", reason="Every tested edit loses too much recovery or preservation.")
        )
    else:
        finish = dict(action="finish", test=chosen)
        if gains:
            finish["reason"] = collection.retention_reason(*gains)
        actions.append(finish)
    labels.append(len(actions) - 1)
    if chosen is not None and len(actions) < design.TURNS:
        actions.append(dict(action="stop"))  # only reached if the finish is invalid
    return dict(
        case=f"train-{case}",
        kind="teach",
        scenario=scenario,
        pair=pair,
        teacher=dict(provider="scripted", actions=actions),
        methods=list(methods),
        profile=profile,
        labels=labels,
        exclude=[i for i in range(len(actions)) if i not in labels],
        initial_error="NameError: name 're' is not defined" if methods[0] == "missing-import" else None,
    )


# Same method pair in both orders. The shared lead-in is intentionally the
# same for opposing winners. Each order-pair must survive admission together.
CONTESTS = (
    ("fewnerd", "columns", "sparse", "short"),
    ("jp-fields", "sparse", "columns", "short"),
    ("search-query-gen-135", "depth", "contrast", "medium"),
    ("trace-localizer-135", "contrast", "depth", "medium"),
    ("fewnerd", "columns", "blend-50", "medium"),
    ("sql", "blend-50", "columns", "medium"),
    ("search-query-gen-135", "blend-50", "contrast", "short"),
    ("action-router-135", "contrast", "blend-50", "short"),
    ("orders", "sparse", "blend-50", "short"),
    ("sql", "blend-50", "sparse", "short"),
    ("trace-localizer-135", "attention", "depth", "short"),
    ("granite-json", "columns", "sparse", "short"),
    ("search-query-gen-135", "blend-50", "blend-75", "strength"),
    ("action-router-135", "blend-75", "blend-50", "strength"),
    ("fewnerd", "blend-25", "sparse", "fraction"),
    ("orders", "sparse", "blend-25", "fraction"),
    ("search-query-gen-135", "depth", "blend-75", "fraction"),
    ("trace-localizer-135", "blend-75", "depth", "fraction"),
)

# Compare viable alternatives as well as a weaker foil for a runner-up.
# A fixed good/bad code label cannot express that distinction.
UPGRADES = (
    ("fewnerd", "residual", "columns"),
    ("search-query-gen-135", "contrast", "sparse"),
    ("evidence-judge-135", "attention", "blend-25"),
    ("granite-json", "depth", "columns"),
    ("sql", "residual", "blend-50"),
    ("jp-fields", "sparse", "depth"),
)

# A few clear one-shot openings, including a fitted intervention. Preserve
# fresh corrective states separately, so a failed alternative isn't imitated.
OPENINGS = (
    ("search-query-gen-135", "depth", None),
    ("banking", "margin", "losses"),
    ("action-router-135", "contrast", "gains"),
    ("trace-localizer-135", "attention", None),
    ("evidence-judge-135", "attention", "losses"),
    ("granite-json", "blend-50", None),
    ("jp-fields", "sparse", "gains"),
    ("sql", "depth", None),
    ("fewnerd", "columns", "losses"),
    ("trace", "contrast", None),
    ("orders", "sparse", "gains"),
)

REVISIONS = (
    ("trace", ("blend-25", "blend-50", "blend-75", "contrast"), "newly_wrong"),
    ("banking", ("blend-50", "blend-75", "margin"), "newly_wrong"),
    ("action-router-135", ("blend-25", "blend-50", "contrast"), "newly_wrong"),
    ("trace-localizer-135", ("blend-25", "blend-50", "contrast"), "failures"),
    ("search-query-gen-135", ("sparse", "contrast"), "newly_wrong"),
    ("granite-json", ("sparse", "depth"), "newly_wrong"),
    ("jp-fields", ("missing-import", "depth", "blend-75"), "newly_wrong"),
    ("sql", ("blend-25", "blend-75", "residual"), "newly_wrong"),
    ("fewnerd", ("depth", "residual"), "newly_wrong"),
    ("orders", ("attention", "sparse"), "failures"),
    ("evidence-judge-135", ("blend-100", "blend-50"), "newly_wrong"),
)

LIVE = (
    ("search-query-gen-135", 5, "depth"),
    ("granite-json", 8, "blend-50"),
    ("jp-fields", 10, "blend-75"),
    ("banking", 7, "margin"),
    ("trace", 12, "contrast"),
    ("orders", 6, "sparse"),
    ("fewnerd", 14, "residual"),
    ("sql", 16, "depth"),
    ("trace-localizer-135", 9, "attention"),
    ("action-router-135", 18, "contrast"),
    ("evidence-judge-135", 6, "blend-50"),
)

RECOVERY = (
    ("search-query-gen-135", "last", ("sparse", "blend-50"), 1),
    ("granite-json", "last", ("blend-50", "sparse"), 0),
    ("trace-localizer-135", "late", ("depth", "blend-75", "blend-25"), 1),
    ("action-router-135", "late", ("contrast", "sparse", "columns"), 0),
    ("jp-fields", "late", ("columns", "attention", "blend-75"), 2),
    ("evidence-judge-135", "late", ("blend-100", "blend-50"), 1),
    ("sql", "late", ("blend-75", "residual", "columns"), 1),
    ("banking", "late", ("blend-75", "margin"), 1),
    ("fewnerd", "late", ("residual", "depth"), 0),
    ("orders", "medium", ("attention", "sparse"), 1),
    ("trace", "medium", ("blend-25", "blend-50", "blend-75", "contrast"), 3),
    ("granite-json", "medium", ("sparse", "depth", "blend-100"), 1),
    ("evidence-judge-135", "medium", ("blend-50", "blend-100"), 0),
)

EXHAUSTION = (
    ("trace", ("blend-10", "blend-25", "blend-50", "blend-75", "blend-90", "blend-100"), 4, "contrast"),
    ("sql", ("attention", "blend-25", "columns", "blend-10", "blend-100", "blend-75"), 2, "depth"),
    (
        "trace-localizer-135",
        ("depth", "blend-10", "blend-25", "blend-50", "blend-100", "blend-90"),
        5,
        "attention",
    ),
    (
        "action-router-135",
        ("blend-25", "columns", "sparse", "blend-50", "blend-10", "blend-100"),
        2,
        "blend-75",
    ),
)

# These are hypotheses. No policy receives extra credit for novelty or
# complexity. Each method gets its own fresh state, and the same checker.
CHALLENGERS = {
    "weather-digits": ("cycles", "calibrated"),
    "voice-position": ("cycles", "calibrated"),
    "evidence-judge-360": ("margin", "distill", "regmean"),
    "enjp": ("calibrated", "distill", "regmean"),
    "search-query-gen-360": ("calibrated", "regmean", "depth"),
    "jp-fields": ("first", "regmean", "channels"),
    "trace": ("anchored", "distill", "shrink"),
    "granite-json": ("channels", "regmean", "shrink"),
    "fewnerd": ("shrink", "distill", "protected"),
    "action-router-135": ("protected", "calibrated"),
    "search-query-gen-135": ("mlp", "regmean"),
    "sql": ("regmean", "mlp"),
    "banking": ("distill", "anchored"),
}

# A small set of explicit, independently re-counted public comparisons.
# Give the same explanation with either test order. A changed count rejects
# the lesson instead of labelling an unsupported numerical statement.
GAINS = {
    ("fewnerd", "columns"): ((88, 96), (85, 96)),
    ("fewnerd", "residual"): ((96, 96), (96, 96)),
    ("jp-fields", "sparse"): ((94, 94), (94, 94)),
    ("jp-fields", "blend-75"): ((93, 94), (94, 94)),
    ("orders", "sparse"): ((72, 80), (76, 80)),
    ("banking", "margin"): ((57, 61), (52, 54)),
    ("trace", "contrast"): ((58, 59), (61, 61)),
    ("granite-json", "depth"): ((36, 36), (31, 31)),
    ("trace-localizer-135", "attention"): ((95, 96), (96, 96)),
}


def jobs():
    queue = []

    def add(job):
        # Opaque paths prevent a traceback or diagnostic from leaking the task
        # or the intended decision. Seeds are separate from prior collections.
        number = len(queue)
        name = f"trial-{number:03}"
        queue.append(dict(job, id=name, seed=3517 + number))
        return name

    def compare(case, winner, other, profile, pair, *, accept=False):
        for index in (1, 0):
            order = (other, winner) if index else (winner, other)
            gains = GAINS.get((case, winner)) if profile != "medium" else None
            add(script(case, f"order-{index}", order, index, profile=profile, pair=pair, gains=gains))
        if accept:
            add(script(case, "accept", [winner], 0, profile=profile, teach_edit=False))

    def correction(case, turns, method):
        prefix = add(dict(kind="prefix", case=f"train-{case}", turns=turns))
        add(dict(script(case, "correction", [method], 0), prefix=prefix))

    # Exercise selection, replay, and a real takeover early in the run.
    compare(*CONTESTS[0], "contest", accept=True)
    correction(*LIVE[0])
    # Show the same public diagnostic when rows are and aren't the issue.
    # Do not reward further inspection. Teach how to act on its output.
    add(script("fewnerd", "alternative", ["residual"], 0, profile="rows"))
    compare("voice-position", "cycles", "blend-25", "rows", "alignment")
    for case, method, view in OPENINGS:
        add(script(case, "open", [method], 0, inspect=view))
    for case, methods, view in REVISIONS:
        add(
            script(
                case, "switch", methods, len(methods) - 1, inspect=view, gains=GAINS.get((case, methods[-1]))
            )
        )
    for k, (case, winner, other, profile) in enumerate(CONTESTS[1:], 1):
        compare(case, winner, other, profile, "contest-" + str(k), accept=k in (1, 2, 3, 7, 8, 11))
    for case, winner, other in UPGRADES:
        compare(case, winner, other, "compare", "upgrade")
    for case, methods, index, better in EXHAUSTION:
        add(script(case, "decline", methods, None, profile="short"))
        add(
            script(
                case, "reconsider", (*methods[:index], better, *methods[index + 1 :]), index, profile="short"
            )
        )
    for case, profile, methods, choice in RECOVERY:
        check = (
            "newly_wrong"
            if profile != "last"
            and case in {"action-router-135", "granite-json", "banking", "fewnerd", "trace"}
            else None
        )
        add(script(case, profile, methods, choice, profile=profile, check=check))
    for case, methods in CHALLENGERS.items():
        for method, profile in zip(methods, ("diagnose", "recheck", "variant")[: len(methods)], strict=True):
            if case == "voice-position" and method == "cycles":
                # Another trajectory that tests a different solution first.
                add(script(case, "alternative", ["blend-50", method], 1, profile="recheck"))
            else:
                add(
                    script(
                        case, "alternative", [method], 0, profile="rows" if method == "cycles" else profile
                    )
                )
    for live in LIVE[1:]:
        correction(*live)
    return queue


def validate(queue, cfg):
    tools = team_tools(config=cfg)
    seen, prefixes = set(), {}
    for j in queue:
        if j["kind"] == "prefix":
            prefixes[j["id"]] = j
            continue
        make_teacher(j["teacher"], ROOT / "artifacts/teacher-ledger.jsonl", tools=tools)
        actions = data.lesson_actions(j["teacher"])
        prefix = j.get("prefix")
        if prefix and prefixes[prefix]["case"] != j["case"]:
            raise ValueError("Wrong student prefix")
        start = prefixes[prefix]["turns"] if prefix else 0
        if start + len(j["teacher"]["actions"]) > design.TURNS or len(j["methods"]) > cfg["edit_tests"]:
            raise ValueError(f"Budget exceeded in {j['id']}")
        for i in j["labels"]:
            key = fingerprint([j["case"], prefix, actions[:i]])
            if key in seen:
                raise ValueError(f"Duplicate or conflicting target in {j['id']} at {i}")
            seen.add(key)
    if len({j["id"] for j in queue}) != len(queue):
        raise ValueError("Duplicate registration ID")
