import json
from pathlib import Path

import pytest

from quiblet import interactive_investigator as flow
from quiblet import investigator as gen


def program(n):
    return f"def investigate(api):\n    # revision {n}\n    return {{'patch_id': 'unchanged'}}\n"


@pytest.fixture
def session(tmp_path, monkeypatch):
    origin = tmp_path / 'origin'
    origin.mkdir()
    (origin / 'program.py').write_text(program(0))
    gen.write(origin / 'generation.json', {'status': 'program_ready', 'program_sha256': gen.sha(origin / 'program.py')})
    config = tmp_path / 'config.json'
    gen.write(config, {'response_mode': 'interactive', 'generation_policy': 'native_context'})
    cases = {}
    for case in flow.CASES:
        path = tmp_path / case
        path.mkdir()
        gen.write(path / 'task.json', {'case': case})
        cases[case] = path
    monkeypatch.setattr(flow, 'source_hashes', lambda: {'fixed.py': 'fixed'})
    executions, prompts = [], []

    def execute(source, case, output, **kwargs):
        output = Path(output)
        output.mkdir()
        executions.append((source, str(case)))
        record = {'phase': 'complete', 'status': 'error', 'selected_id': None,
                  'execution': {'status': 'error', 'error': 'Deliberate fixture failure', 'calls': []},
                  'incremental_costs': {'fits_executed': 0}, 'wall_seconds': .1,
                  'check': {'secret': 'DO_NOT_READ_CHECK'}}
        gen.write(output / 'episode.json', record)
        return record

    def prepare(config_path, messages, output):
        prompts.append(json.loads(json.dumps(messages)))
        gen.write(output, {'messages': messages})

    monkeypatch.setattr(flow, 'run', execute)
    monkeypatch.setattr(gen, 'prepare_messages', prepare, raising=False)

    def launch(actions):
        actions = iter(actions)

        def generate(protocol, model, kind, seed, directory, interpreter):
            directory.mkdir()
            action = next(actions)
            if type(action) is int:
                source = program(action)
                (directory / 'program.py').write_text(source)
                result = {'status': 'program_ready', 'program_sha256': gen.sha(directory / 'program.py'),
                          'final_response': '```python\n' + source + '```', 'finish_reason': 'stop'}
            else:
                result = action
            gen.write(directory / 'generation.json', result)
            return result

        monkeypatch.setattr(gen, 'generate', generate)
        result = flow.run_session(config, tmp_path / 'model', 'gemma', 1, cases, origin, tmp_path / 'session')
        return result, executions, prompts

    return launch


def test_multiple_errors_allow_revisions_then_explicit_earlier_finish(session):
    finish = {'status': 'finished', 'action': {'action': 'finish', 'revision': 1},
              'final_response': '{"action":"finish","revision":1}', 'finish_reason': 'stop'}
    result, executions, prompts = session([1, 2, 3, 4, finish])
    assert result['phase'] == 'finished'
    assert result['selection']['revision'] == 1  # Not latest and not a host-selected best.
    assert len(result['revisions']) == 5 and len(executions) == 15
    assert all(row['status'] == 'error' for row in result['selection']['episodes'].values())
    assert [len(p) for p in prompts] == [3, 5, 7, 9, 11]
    assert all('Deliberate fixture failure' in json.dumps(p) for p in prompts)
    assert 'DO_NOT_READ_CHECK' not in json.dumps(prompts)
    assert result['selection']['program_sha256'] == result['revisions'][1]['program_sha256']


def test_repeating_same_program_and_observation_is_not_successful_finish(session):
    result, executions, _ = session([0])
    assert result['phase'] == 'stopped'
    assert result['termination'] == 'repeated_action_and_observation'
    assert result['selection'] is None
    assert len(executions) == 6  # Both incurred executions remain recorded.


def test_invalid_finish_index_gets_feedback_then_can_finish(session):
    result, _, prompts = session([
        {'status': 'finished', 'action': {'action': 'finish', 'revision': -1},
         'final_response': '{"action":"finish","revision":-1}', 'finish_reason': 'stop'},
        {'status': 'finished', 'action': {'action': 'finish'}, 'final_response': 'FINISH', 'finish_reason': 'stop'},
    ])
    assert result['selection']['revision'] == 0
    assert 'existing tested revision' in prompts[1][-1]['content']


def test_repetition_stops_immediately_with_no_hidden_fallback(session):
    result, executions, _ = session([{'status': 'generated', 'finish_reason': 'repetition'}])
    assert result['phase'] == 'stopped' and result['termination'] == 'exact_output_repetition'
    assert result['selection'] is None and len(executions) == 3


def test_revisiting_observation_after_new_work_is_not_a_cycle(session):
    inspect = {'status': 'inspection_requested', 'action': {'action': 'inspect', 'revision': 0,
               'case': 'hatecheck', 'call': 0}, 'final_response': '{"action":"inspect"}',
               'finish_reason': 'stop'}
    finish = {'status': 'finished', 'action': {'action': 'finish'},
              'final_response': 'FINISH', 'finish_reason': 'stop'}
    result, _, _ = session([inspect, 1, inspect, finish])
    assert result['phase'] == 'finished' and result['selection']['revision'] == 1


@pytest.mark.parametrize('action', [
    {'revision': -1, 'case': 'hatecheck', 'call': 0},
    {'revision': True, 'case': 'hatecheck', 'call': 0},
    {'revision': 0, 'case': '../check', 'call': 0},
    {'revision': 0, 'case': 'hatecheck', 'call': -1},
    {'revision': 0, 'case': 'hatecheck', 'call': False},
])
def test_inspection_rejects_out_of_scope_identifiers(action):
    with pytest.raises(ValueError):
        flow.inspection([{'episodes': {}}], action)
