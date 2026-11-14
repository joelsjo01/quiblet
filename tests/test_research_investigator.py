import json
from pathlib import Path
import sys
import types

import pytest

from quiblet import investigator as gen
from quiblet import research_investigator as flow


@pytest.mark.parametrize('text', [
    '{"action":"finish","test":true}',
    '{"action":"finish","test":-1}',
    '{"action":"stop","reason":"x","extra":1}',
    '{"action":"research","query":"x","query":"y"}',
    '{"action":"read","path":"x","offset":0,"length":20000}',
    '{"action":"inspect","command":0,"stream":"private","offset":0,"length":10}',
    '```python\nx =\n```',
    'Narrative\n```python\nprint(1)\n```',
])
def test_invalid_actions_receive_errors(text):
    with pytest.raises((ValueError, SyntaxError)):
        flow.parse_action(text)


def test_workspace_code_is_not_forced_into_old_tool_api():
    action = flow.parse_action('```python\nfrom pathlib import Path\nPath("tool.py").write_text("def diagnostic(): return 1")\n```')
    assert action['action'] == 'python'
    assert 'def investigate(api)' not in action['code']


def test_paths_cannot_escape_or_follow_symlinks(tmp_path):
    root = tmp_path / 'workspace'
    root.mkdir()
    (root / 'file').write_text('safe')
    (tmp_path / 'private').write_text('secret')
    (root / 'link').symlink_to(tmp_path / 'private')
    assert flow.relative_file(root, 'file').read_text() == 'safe'
    for name in ('../private', str(tmp_path / 'private'), 'link', '.'):
        with pytest.raises(ValueError):
            flow.relative_file(root, name)
    with pytest.raises(ValueError):
        flow.tree_identity(root)


def test_finish_selects_exact_tested_code_and_patch(tmp_path):
    workspace = tmp_path / 'snapshot'
    workspace.mkdir()
    (workspace / 'strategy.py').write_text('original')
    patch = tmp_path / 'patch.safetensors'
    patch.write_bytes(b'patch')
    row = dict(valid=True, strategy='strategy.py', snapshot=str(workspace),
               files=flow.tree_identity(workspace), patch=str(patch), patch_sha256=gen.sha(patch))
    assert flow.select_test([row], 0)['patch_sha256'] == gen.sha(patch)
    (workspace / 'strategy.py').write_text('changed after test')
    with pytest.raises(ValueError, match='changed'):
        flow.select_test([row], 0)
    with pytest.raises(ValueError):
        flow.select_test([dict(row, valid=False)], 0)


def test_paged_output_preserves_full_original(tmp_path):
    path = tmp_path / 'log'
    text = 'data' * 10000 + 'END'
    path.write_text(text)
    first = flow.read_page(path, 0, 12000)
    last = flow.read_page(path, 40000, 20)
    assert first['more'] and first['characters'] == len(text)
    assert last['text'] == 'END' and not last['more']
    assert path.read_text() == text


def test_missing_strategy_does_not_consume_or_poison_attempt_path(tmp_path):
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    output = tmp_path / 'test-000'
    with pytest.raises(ValueError, match='No such'):
        flow.test_strategy(workspace, 'missing.py', tmp_path / 'bundle', tmp_path / 'private', output)
    assert not output.exists()


def test_failed_test_setup_is_preserved_and_next_test_can_run(tmp_path, monkeypatch):
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    (workspace / 'strategy.py').write_text('pass')
    def fail(*args, **kwargs):
        raise ValueError('fixture sandbox setup failed')
    monkeypatch.setattr(flow, 'run_strategy', fail)
    first = flow.test_strategy(workspace, 'strategy.py', tmp_path / 'bundle', tmp_path / 'private', tmp_path / 'test-000')
    second = flow.test_strategy(workspace, 'strategy.py', tmp_path / 'bundle', tmp_path / 'private', tmp_path / 'test-001')
    assert not first['valid'] and not second['valid']
    assert first['execution']['status'] == 'not_executed'
    assert 'setup failed' in first['error']
    assert gen.read(tmp_path / 'test-000/test.json') == first


def test_test_interruption_retains_durable_executor_costs(tmp_path, monkeypatch):
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    (workspace / 'strategy.py').write_text('pass')
    def interrupt(snapshot, strategy, bundle, output, **kwargs):
        receipt = output / 'execution'
        receipt.mkdir(parents=True)
        gen.write(receipt / 'execution.json', {'status': 'interrupted', 'wall_seconds': 2.5, 'cpu_user_seconds': .3})
        raise KeyboardInterrupt('fixture stop')
    monkeypatch.setattr(flow, 'run_strategy', interrupt)
    output = tmp_path / 'test-000'
    with pytest.raises(KeyboardInterrupt):
        flow.test_strategy(workspace, 'strategy.py', tmp_path / 'bundle', tmp_path / 'private', output)
    result = gen.read(output / 'test.json')
    assert result['valid'] is False
    assert result['execution']['status'] == 'interrupted' and result['execution']['wall_seconds'] == 2.5
    assert result['execution']['receipt_sha256']


def test_loop_fingerprint_ignores_changing_controller_ordinals():
    a = {'command': 1, 'stdout': {'text': 'same', 'sha256': 'x'}, 'status': 'ok'}
    b = {'command': 2, 'stdout': {'text': 'same', 'sha256': 'x'}, 'status': 'ok'}
    assert flow.cycle_observation(a) == flow.cycle_observation(b)
    b['stdout']['text'] = 'new evidence'
    assert flow.cycle_observation(a) != flow.cycle_observation(b)


@pytest.fixture
def session(tmp_path, monkeypatch):
    case = tmp_path / 'case'
    bundle = case / 'bundle'
    bundle.mkdir(parents=True)
    (bundle / 'lab.py').write_text('public kit')
    (case / 'private.json').write_text('{"hidden":"DO_NOT_RETURN_PRIVATE"}')
    config = tmp_path / 'config.json'
    gen.write(config, {'response_mode': 'workspace', 'generation_policy': 'native_context'})
    prompts = []

    def generate(protocol, model, kind, seed, output, interpreter):
        prompts.append(gen.read(protocol)['messages'])
        result = next(actions)
        output.mkdir()
        gen.write(output / 'generation.json', result)
        return result

    def execute(code, workspace, readonly, output, **kwargs):
        output.mkdir()
        for stream in ('stdout', 'stderr'):
            (output / stream).write_text('an experiment observation' if stream == 'stdout' else '')
        return {'status': 'ok', 'returncode': 0,
                'stdout': {'path': str(output / 'stdout')}, 'stderr': {'path': str(output / 'stderr')}}

    monkeypatch.setattr(gen, 'generate', generate)
    module = types.ModuleType('quiblet.research_workspace')
    module.execute = execute
    monkeypatch.setitem(sys.modules, 'quiblet.research_workspace', module)

    def launch(responses):
        nonlocal actions
        actions = iter([{'status': 'response_ready', 'final_response': text,
                         'finish_reason': 'stop'} if isinstance(text, str) else text for text in responses])
        return flow.run_session(config, tmp_path / 'model', case, tmp_path / 'session'), prompts

    actions = iter(())
    return launch


def test_broken_actions_can_be_corrected_and_no_private_feedback(session):
    result, prompts = session(['{"action":"finish","test":0}', '```python\nprint("experiment")\n```',
                              '{"action":"stop","reason":"No valid repair established"}'])
    assert result['termination'] == 'model_stop' and result['selection'] is None
    assert len(result['commands']) == 1
    assert 'successfully executed' in json.dumps(prompts[1])
    assert 'an experiment observation' in json.dumps(prompts[2])
    assert 'DO_NOT_RETURN_PRIVATE' not in json.dumps(prompts)


def test_identical_action_and_observation_stops_without_fallback(session):
    text = '```python\nprint("experiment")\n```'
    result, _ = session([text, text])
    assert result['termination'] == 'repeated_action_and_observation'
    assert result['selection'] is None and len(result['commands']) == 2


def test_exact_output_repetition_never_executes_incomplete_code(session):
    result, _ = session([{'status': 'generated', 'finish_reason': 'repetition'}])
    assert result['termination'] == 'exact_output_repetition'
    assert not result['commands'] and result['selection'] is None
