from quiblet.checkpoint_screen import answerfile, read, save, summarize


def test_repair_report_shows_collateral_damage_on_unseen_questions(tmp_path):
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    rows = []
    for task, grades in {"math": (True, False, True), "coding": (False, True, False)}.items():
        for split in ("development", "heldout"):
            row = {"id": task + split, "task": task, "family": task + split, "split": split}
            rows.append(row)
            for role, grade in zip(("original", "updated", "repaired"), grades, strict=True):
                path = answerfile(candidate if role == "repaired" else tmp_path, role, row)
                path.parent.mkdir(exist_ok=True)
                save(path, {**row, "grade": {"correct": grade}, "finish": "stop"})
    summarize(tmp_path, candidate, ("repaired",), rows, final=True)
    report = read(candidate / "status.json")
    assert report["tasks"]["math"]["heldout"]["update_losses_recovered"] == 1
    assert report["tasks"]["coding"]["heldout"]["newly_wrong"] == 1
    assert report["tasks"]["coding"]["heldout"]["update_gains_lost"] == 1


def test_text_metrics_and_zero_observed_losses_keep_their_meaning(tmp_path):
    rows = []
    for task in ("translation", "reading"):
        for i in range(5):
            row = {"id": f"{task}/{i}", "task": task, "family": str(i), "split": "heldout"}
            rows.append(row)
            for role, score in (("original", 0.37), ("updated", 0.42)):
                grade = {"metric": "chrF++", "score": score} if task == "translation" else {"correct": True}
                path = answerfile(tmp_path, role, row)
                path.parent.mkdir(exist_ok=True)
                save(path, {**row, "grade": grade, "finish": "stop"})
    summarize(tmp_path, tmp_path, ("original", "updated"), rows, final=True)
    tasks = read(tmp_path / "status.json")["tasks"]
    assert abs(tasks["translation"]["difference"] - 0.05) < 1e-9
    assert "newly_wrong" not in tasks["translation"]
    assert tasks["reading"]["newly_wrong"] == 0
    assert tasks["reading"]["newly_wrong_fraction_upper_95"] > 0.4
