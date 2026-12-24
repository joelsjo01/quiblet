from tools.sft_followup.workflow import summarize


def test_exploration_then_rejected_test_then_valid_program_without_submission():
    turns = []

    def record(action, files, **observation):
        turns.append(
            dict(
                turn=len(turns),
                actions=[dict(action=action)],
                observations=[observation],
                python_sources=files,
            )
        )

    initial = {"explore.py": "a"}
    final = {**initial, "method.py": "b"}
    record("write", initial, status="saved", path="explore.py")
    record("test", initial, type="action_error")
    record("write", final, status="saved", path="method.py")
    record("test", final, test=0, valid=True)
    session = dict(
        turns=turns,
        commands=[dict(status="execution_error")],
        tests=[dict(valid=True, execution={}, strategy="method.py", files=final, patch_sha256="p")],
        generations=[dict(recorded_generation_tokens=4, total_seconds=0.25) for _ in turns],
    )
    grade = dict(submitted=False, replayed=False, success=False, status="failed", termination="turn_limit")
    result = summarize(session, grade)
    assert (result["turns_before_first_python"], result["turns_before_first_tested_program"]) == (0, 2)
    assert (result["first_test_turn"], result["first_valid_test_turn"]) == (2, 4)
    assert result["tests"] == result["valid_tests"] == result["execution_errors"] == 1
    assert not result["submitted"] and not result["independent_success"]
    assert result["output_tokens"] == 16 and result["generation_seconds"] == 1


def test_no_milestones_or_complete_generation_cost():
    turns = [dict(turn=i, actions=[], observations=[]) for i in range(2)]
    session = dict(turns=turns, commands=[], tests=[], generations=[dict(total_seconds=5), {}])
    grade = dict(submitted=False, replayed=False, success=False, status="failed", termination="turn_limit")
    result = summarize(session, grade)
    assert result["first_test_turn"] is result["first_valid_test_turn"] is None
    assert result["turns_before_first_tested_program"] is None
    assert result["output_tokens"] is result["generation_seconds"] is None
