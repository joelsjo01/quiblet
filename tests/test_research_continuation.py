"""Continuation and protocol tests use synthetic artifacts, never target execution."""
import ast
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import sys
import types
import zipfile

import pytest

from quiblet import investigator as gen
from quiblet import research_investigator as flow


def call(name, **arguments):
    params = ''.join(f'<parameter={k}>\n{v}\n</parameter>\n' for k, v in arguments.items())
    return f'<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>'


@pytest.mark.parametrize('finish', ['length', 'repetition', None])
def test_implicit_transition_requires_natural_eos(finish):
    with pytest.raises(ValueError, match='end-of-turn'):
        gen.extract_final(call('python', code='print(1)'), 'qwen', finish, action_protocol='qwen3_coder')


def test_native_transition_excludes_reasoning_and_preserves_strict_text_default():
    raw = 'I should inspect the model.\n' + call('read', path='x.py', offset=0, length=500) + '<|im_end|>'
    final = gen.extract_final(raw, 'qwen', 'stop', action_protocol='qwen3_coder')
    assert final == call('read', path='x.py', offset=0, length=500)
    assert flow.parse_native_calls(final)[1][0]['action'] == 'read'
    with pytest.raises(ValueError, match='reasoning'):
        gen.extract_final(raw, 'qwen', 'stop')
    assert gen.extract_final('reason</think>answer<|im_end|>', 'qwen', 'stop') == 'answer'


@pytest.mark.parametrize('separator', ['', '</think>\n'])
def test_native_reasoning_exact_whitespace_and_opaque_arguments(separator):
    reasoning = '  Exact reasoning.\n\n'
    action = call('python', code='print("</think>", "<think>", "<tool_call>")')
    final, retained = gen.extract_native_response(reasoning + separator + action + '<|im_end|>', 'stop')
    assert retained == reasoning
    assert final == action
    assert flow.parse_native_calls(final)[1][0]['code'] == 'print("</think>", "<think>", "<tool_call>")'


def test_native_non_thinking_mode_does_not_invent_reasoning():
    final, reasoning = gen.extract_native_response('An action.\n' + call('stop', reason='done') + '<|im_end|>', 'stop', False)
    assert reasoning == '' and final.startswith('An action.')


@pytest.mark.parametrize('suffix', ['<tool_call><function=python>', call('python', code='print(1)') + '<tool_call>',
    call('python', code='print(1)') + ' afterthought', call('unknown', code='print(1)')])
def test_implicit_boundary_never_bypasses_complete_batch_validation(suffix):
    final = gen.extract_final('thinking\n' + suffix + '<|im_end|>', 'qwen', 'stop', action_protocol='qwen3_coder')
    with pytest.raises(ValueError):
        flow.parse_native_calls(final)


def test_quoted_fenced_call_is_not_promoted_to_action():
    final = gen.extract_final('Example:\n```xml\n' + call('python', code='print(1)') + '\n```<|im_end|>',
                              'qwen', 'stop', action_protocol='qwen3_coder')
    with pytest.raises(ValueError, match='suffix'):
        flow.parse_native_calls(final)


def test_completed_code_in_reasoning_does_not_forbid_a_later_native_action():
    raw = 'Possible experiment:\n```python\nprint("<function=example>")\n```\nNow inspect.\n' + call('read', path='lab.py', offset=0, length=500)
    final = gen.extract_final(raw, 'qwen', 'stop', action_protocol='qwen3_coder')
    assert flow.parse_native_calls(final)[1] == [{'action': 'read', 'path': 'lab.py', 'offset': 0, 'length': 500}]


def test_final_prefix_code_is_preserved_but_never_executed_as_a_call():
    prefix = 'Example:\n```python\nprint("example")\n```\n'
    message, actions = flow.parse_native_calls(prefix + call('read', path='lab.py', offset=0, length=500))
    assert message['content'] == prefix.strip()
    assert [a['action'] for a in actions] == ['read']


@pytest.mark.parametrize('prefix', ['thought\n', 'thought</think>final prose\n'])
def test_channel_and_opening_tool_markers_inside_python_are_literal(prefix):
    code = 'print("</think>", "<think>", "<tool_call>", "<parameter=code>", "</function>")'
    final = gen.extract_final(prefix + call('python', code=code) + '<|im_end|>', 'qwen', 'stop', action_protocol='qwen3_coder')
    assert flow.parse_native_calls(final)[1] == [{'action': 'python', 'code': code}]


@pytest.mark.parametrize('value', ['NaN', 'Infinity', '-Infinity', 'true', '1.1', '-1'])
def test_native_integer_conversion_keeps_schema_validation(value):
    with pytest.raises(ValueError):
        flow.parse_native_calls(call('finish', test=value))


def test_safe_public_read_accepts_both_roots_and_rejects_private_links_traversal(tmp_path):
    workspace, bundle = tmp_path / 'workspace', tmp_path / 'case/bundle'
    workspace.mkdir(); bundle.mkdir(parents=True)
    (workspace / 'code.py').write_text('public code')
    (bundle / 'lab.py').write_text('public bundle')
    secret = bundle.parent / 'private.json'; secret.write_text('hidden')
    (workspace / 'link').symlink_to(bundle / 'lab.py')
    assert flow.public_file(workspace, bundle, 'code.py') == workspace / 'code.py'
    assert flow.public_file(workspace, bundle, str(bundle / 'lab.py')) == bundle / 'lab.py'
    assert flow.public_file(workspace, bundle, str(workspace / 'code.py')) == workspace / 'code.py'
    for path in (str(secret), '../case/private.json', str(bundle / '../private.json'), 'link', str(bundle), '/etc/passwd'):
        with pytest.raises(ValueError):
            flow.public_file(workspace, bundle, path)


def _reference():
    return Path(os.environ.get('QUIBLET_REFERENCE_ROOT', '/Users/joel/Desktop/quiblet'))


@pytest.mark.parametrize('turn', [1, 4])
def test_preserved_real_native_strings_match_installed_state_machine(turn):
    # Parse stored text only: none of the contained Python is executed.
    directory = _reference() / 'artifacts/research-investigator-qwen-native' / f'turn-{turn:03d}'
    installed = list((_reference() / '.venv-mlx/lib').glob('python*/site-packages/mlx_lm/generate.py'))
    if not directory.is_dir() or not installed:
        pytest.skip('Pinned local protocol evidence is unavailable')
    old = gen.read(directory / 'generation.json')
    raw = (directory / 'raw-response.txt').read_text()
    assert gen.sha(directory / 'raw-response.txt') == old['raw_sha256']
    assert old['finish_reason'] == 'stop' and old['extraction_error'] == 'Missing or ambiguous completed Qwen reasoning'
    assert '</think>' not in raw
    final = gen.extract_final(raw, 'qwen', 'stop', action_protocol='qwen3_coder')
    assistant, actions = flow.parse_native_calls(final)
    assert len(actions) == 1 and actions[0]['action'] == ('python' if turn == 1 else 'read')
    assert assistant['content'] == ''
    # Extract only the installed pure text-state implementation; do not import
    # MLX or load a model to test protocol transitions.
    parsed = ast.parse(installed[0].read_text())
    selected = [n for n in parsed.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                and n.name in {'_build_trie', 'TextStateMachine', 'make_text_state_machine'}]
    namespace = {'deque': deque}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(installed[0]), 'exec'), namespace)
    tokenizer = types.SimpleNamespace(has_thinking=True, think_start='<think>', think_end='</think>',
        has_tool_calling=True, tool_call_start='<tool_call>', tool_call_end='</tool_call>',
        response_transitions={}, structural_markers=[])
    state_machine = namespace['make_text_state_machine'](tokenizer)
    state, segments = state_machine.split(state_machine.make_state('reasoning'), raw)
    body = ''.join(text for state, text in segments if state == 'tool').strip()
    assert body == final[len('<tool_call>'):-len('</tool_call>')].strip()
    assert ''.join(text for state, text in segments if state == 'reasoning') == raw.split('<tool_call>')[0]


@pytest.fixture
def parent(tmp_path):
    directory = tmp_path / 'parent'; directory.mkdir()
    workspace = directory / 'workspace'; workspace.mkdir()
    (workspace / 'method.py').write_text('created by parent')
    case = tmp_path / 'case'; (case / 'bundle').mkdir(parents=True)
    (case / 'bundle/lab.py').write_text('public')
    gen.write(case / 'private.json', {'secret': 'NO_CHECK_IN_HISTORY'})
    model = tmp_path / 'model'; model.mkdir()
    gen.write(model / 'quiblet-manifest.json', {'repository': 'fixture', 'revision': 'pinned'})
    config = tmp_path / 'config.json'
    gen.write(config, {'action_protocol': 'qwen3_coder', 'response_mode': 'workspace', 'generation_policy': 'native_context',
                       'enable_thinking': True})
    old_source = b'old frozen generator, never executed'
    old_sha = hashlib.sha256(old_source).hexdigest()
    with zipfile.ZipFile(directory / 'source.zip', 'w') as archive:
        archive.writestr('quiblet/investigator.py', old_source)
        archive.write(config, 'config.json')
    assistant, _ = flow.parse_native_calls(call('python', code='already performed'), 0)
    history = [{'role': 'user', 'content': 'original task'}, assistant,
        {'role': 'tool', 'tool_call_id': assistant['tool_calls'][0]['id'], 'name': 'python', 'content': '{"observation":"old"}'},
        {'role': 'user', 'content': '{"type":"action_error","executed_calls":0}'}]
    gen.write(directory / 'messages.json', history)
    command = directory / 'command-000'; command.mkdir()
    for stream in ('stdout', 'stderr'):
        (command / stream).write_text('old observation' if stream == 'stdout' else '')
    protocol = {'config': gen.read(config), 'config_sha256': gen.sha(config), 'tools_sha256': 'old schema',
                'messages': history[:1]}
    gen.write(directory / 'turn-000-protocol.json', protocol)
    generation = directory / 'turn-000'; generation.mkdir()
    gen.write(generation / 'request.json', {'protocol': protocol, 'protocol_sha256': gen.sha(directory / 'turn-000-protocol.json'),
        'model_directory': str(model), 'model_manifest': gen.read(model / 'quiblet-manifest.json'),
        'model_manifest_sha256': gen.sha(model / 'quiblet-manifest.json'), 'kind': 'qwen', 'seed': 1,
        'generator_sha256': old_sha})
    raw = 'Parent reasoning.\n</think>\n' + call('python', code='already performed') + '<|im_end|>'
    (generation / 'raw-response.txt').write_text(raw)
    generated = {'request_sha256': gen.sha(generation / 'request.json'), 'recorded_generation_tokens': 20, 'total_seconds': 8,
                 'finish_reason': 'stop', 'raw_sha256': gen.sha(generation / 'raw-response.txt')}
    gen.write(generation / 'generation.json', generated)
    record = {'phase': 'stopped', 'termination': 'host_stop', 'action_protocol': 'qwen3_coder', 'kind': 'qwen', 'seed': 1,
        'sources': {'quiblet/investigator.py': old_sha}, 'source_archive_sha256': gen.sha(directory / 'source.zip'),
        'config_sha256': gen.sha(config), 'tools_sha256': 'old schema', 'messages_sha256': gen.sha(directory / 'messages.json'),
        'tests': [], 'selection': None, 'research': [], 'case_directory': str(case), 'bundle_files': flow.tree_identity(case / 'bundle'),
        'private_sha256': gen.sha(case / 'private.json'), 'generations': [generated],
        'commands': [{'status': 'ok', 'wall_seconds': 2, **{stream: {'path': str(command / stream)} for stream in ('stdout','stderr')}}],
        'tool_turns': [{'turn': 0, 'calls': [{'id': assistant['tool_calls'][0]['id'], 'name': 'python', 'status': 'returned'}]}],
        'wall_seconds': 12, 'cpu': {'parent_user_seconds': .1}}
    gen.write(directory / 'session.json', record)
    return types.SimpleNamespace(directory=directory, config=config, model=model, case=case, record=record, history=history)


def test_continuation_retains_work_history_indices_and_counts_only_new_work(parent, tmp_path, monkeypatch):
    before = flow.tree_identity(parent.directory)
    output = tmp_path / 'continued'
    responses = iter([call('inspect', command=0, stream='stdout', offset=0, length=500),
                      call('read', path=str(parent.case / 'bundle/lab.py'), offset=0, length=500),
                      call('stop', reason='not submitting')])
    prompts = []
    def generate(protocol, model, kind, seed, directory, interpreter):
        prompts.append(gen.read(protocol))
        directory.mkdir()
        result = {'status': 'response_ready', 'finish_reason': 'stop', 'final_response': next(responses)}
        gen.write(directory / 'generation.json', result)
        return result
    def forbidden(*a, **kw):
        raise AssertionError('No old action should execute')
    monkeypatch.setattr(gen, 'generate', generate)
    monkeypatch.setitem(sys.modules, 'quiblet.research_workspace', types.SimpleNamespace(execute=forbidden))
    result = flow.run_session(parent.config, parent.model, parent.case, output, resume_from=parent.directory)
    history = gen.read(output / 'messages.json')
    expected = [dict(row) for row in parent.history]
    expected[1]['reasoning_content'] = 'Parent reasoning.\n'
    assert history[:len(parent.history)] == expected
    assert prompts[0]['messages'] == history[:len(parent.history)+1]
    assert result['commands'] == [] and result['tests'] == [] and len(result['generations']) == 3
    assert (output / 'workspace/method.py').read_text() == 'created by parent'
    assert (output / 'turn-001').is_dir() and not (output / 'turn-000').exists()
    assert result['tool_turns'][0]['calls'][0]['id'] == 'turn-001-call-000'
    tool_results = [json.loads(m['content']) for m in history[len(parent.history):] if m['role'] == 'tool']
    assert tool_results[0]['text'] == 'old observation' and tool_results[1]['text'] == 'public'
    assert result['continuation']['inherited_costs']['wall_seconds'] == 12
    assert result['continuation']['inherited_costs']['recorded_generation_tokens'] == 20
    assert 'NO_CHECK_IN_HISTORY' not in json.dumps(history)
    assert flow.tree_identity(parent.directory) == before
    flow.verify_continuation(result, output)
    (parent.directory / 'workspace/method.py').write_text('altered')
    with pytest.raises(ValueError, match='parent artifacts changed'):
        flow.verify_continuation(result, output)


@pytest.mark.parametrize('mutation', ['tests','selection','unfinished_call','model','source','messages','config','seed'])
def test_unsafe_or_changed_parent_is_rejected_before_generation(parent, tmp_path, mutation):
    record = parent.record
    if mutation == 'tests': record['tests'] = [{'valid': False}]
    elif mutation == 'selection': record['selection'] = {'test': 0}
    elif mutation == 'unfinished_call': record['tool_turns'][0]['calls'][0]['status'] = 'not_executed'
    elif mutation == 'model': gen.write(parent.model / 'quiblet-manifest.json', {'revision': 'changed'})
    elif mutation == 'source': (parent.directory / 'source.zip').write_bytes(b'changed')
    elif mutation == 'messages': gen.write(parent.directory / 'messages.json', [])
    elif mutation == 'config': gen.write(parent.config, {'action_protocol': 'text'})
    elif mutation == 'seed': record['seed'] = 2
    gen.write(parent.directory / 'session.json', record)
    output = tmp_path / 'new'; output.mkdir()
    with pytest.raises(ValueError):
        flow.prepare_continuation(parent.directory, output, parent.config, parent.model, parent.case, 'qwen', 1)
    assert not (output / 'workspace').exists()


def test_new_research_keeps_inherited_source_and_uses_next_ordinal(parent, tmp_path, monkeypatch):
    old = parent.directory / 'workspace/research'; old.mkdir()
    gen.write(old / 'source-000.json', {'query': 'earlier', 'sources': []})
    parent.record['research'] = [{'query': 'earlier'}]
    gen.write(parent.directory / 'session.json', parent.record)
    output = tmp_path / 'continued'
    responses = iter([call('research', query='new method'), call('stop', reason='done')])
    def generate(protocol, model, kind, seed, directory, interpreter):
        directory.mkdir()
        result = {'status': 'response_ready', 'finish_reason': 'stop', 'final_response': next(responses)}
        gen.write(directory / 'generation.json', result)
        return result
    def deliver(_seconds):
        gen.write(output / 'research-001/response.json', {'query': 'new method', 'sources': []})
    monkeypatch.setattr(gen, 'generate', generate)
    monkeypatch.setattr(flow.time, 'sleep', deliver)
    monkeypatch.setitem(sys.modules, 'quiblet.research_workspace', types.SimpleNamespace(execute=lambda *a, **kw: None))
    result = flow.run_session(parent.config, parent.model, parent.case, output, resume_from=parent.directory)
    assert gen.read(output / 'workspace/research/source-000.json') == {'query': 'earlier', 'sources': []}
    assert gen.read(output / 'workspace/research/source-001.json') == {'query': 'new method', 'sources': []}
    assert len(result['research']) == 1 and result['research'][0]['request'].endswith('research-001/request.json')
