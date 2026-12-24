"""Measure progress at committed boundaries. Keep automatic and chosen actions separate."""


def _progress(turns):
    strategies = {}
    incomplete_scans = 0
    automatic, voluntary = [], []
    for row in turns:
        turn = row["turn"] + 1
        if scan := row.get("strategy_scan"):
            incomplete_scans += bool(scan["skipped"])
            if scan["strategies"]:
                strategies.setdefault(tuple(sorted(row["python_sources"].items())), turn)
        if feedback := row.get("automatic_test"):
            automatic.append((turn, feedback["observation"]))
        if row["actions"] and row["actions"][0]["action"] == "test":
            voluntary.append((turn, row["observations"][0]))
    valid = [i for i, observation in automatic + voluntary if observation.get("valid")]
    return dict(
        turns=len(turns),
        candidate_versions=len(strategies),
        first_candidate_turn=next(iter(strategies.values()), None),
        incomplete_scans=incomplete_scans,
        first_valid_test_turn=min(valid, default=None),
        automatic_tests=len(automatic),
        automatic_valid=sum(bool(obs.get("valid")) for _, obs in automatic),
        voluntary_test_calls=len(voluntary),
        voluntary_valid=sum(bool(obs.get("valid")) for _, obs in voluntary),
        malformed_turns=sum(
            not row["actions"] and any(obs.get("type") == "action_error" for obs in row["observations"])
            for row in turns
        ),
        submitted=any(
            row["actions"]
            and row["actions"][0]["action"] == "finish"
            and row["observations"][0].get("status") == "finished"
            for row in turns
        ),
    )


def summarize(session, grade):
    turns = session["turns"]
    end = _progress(turns)
    auto = {row["automatic_test"]["observation"]["test"] for row in turns if "automatic_test" in row}
    tests = session["tests"]
    if (
        end["submitted"] != grade["submitted"]
        or end["automatic_tests"] != len(auto)
        or sum(t["valid"] for t in tests) != end["automatic_valid"] + end["voluntary_valid"]
        or any(i < 0 or i >= len(tests) for i in auto)
    ):
        raise ValueError("Inconsistent test or submission counts")
    # Use the next presented clock as a conservative bound for an exchange.
    # An unfinished generation or a late automatic measurement cannot count early.
    meta = session["learning"]
    start = meta["deadline"] - meta["wall_seconds"]
    boundaries = [row["context"]["presented_at"] - start for row in turns[1:]]
    if turns:
        boundaries.append(session["active_wall_seconds"])
    n = next((i for i, seconds in enumerate(boundaries) if seconds > 7200), len(turns))
    outcome = {
        key: grade.get(key)
        for key in (
            "session_sha256",
            "first_prompt_sha256",
            "arm_seed",
            "assisted",
            "status",
            "reason",
            "termination",
            "test",
            "patch_sha256",
            "replayed",
            "success",
            "objective",
            "investigation_seconds",
            "assessment_seconds",
            "output_tokens",
            "paid_usd",
            "paid_eur",
        )
    }
    return dict(
        **outcome,
        **end,
        selected_automatic=grade["test"] in auto if grade["submitted"] else None,
        automatic_seconds=sum(tests[i]["wall_seconds"] for i in sorted(auto)),
        voluntary_seconds=sum(t["wall_seconds"] for i, t in enumerate(tests) if i not in auto),
        generation_seconds=sum(g.get("total_seconds", 0) for g in session["generations"]),
        peak_mlx_bytes=max((g.get("mlx_peak_bytes", 0) for g in session["generations"]), default=0),
        by_turn_12=_progress(turns[:12]),
        by_two_hours=_progress(turns[:n]),
    )
