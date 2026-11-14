import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import types

import pytest

from quiblet import investigator as gen
from quiblet import research_investigator as flow


def call(name, **arguments):
    fields = ''.join(f'<parameter={key}>\n{value}\n</parameter>\n' for key, value in arguments.items())
    return f'<tool_call>\n<function={name}>\n{fields}</function>\n</tool_call>'


def test_native_multiline_code_is_preserved_and_calls_are_ordered():
    code = 'from pathlib import Path\n\nif True:\n    Path("method.py").write_text("new tool")\n'
    message, actions = flow.parse_native_calls('I will run these experiments.\n' + call('python', code=code) + '\n' + call('read', path='method.py', offset=0, length=400), 7)
    assert actions == [{'action': 'python', 'code': code}, {'action': 'read', 'path': 'method.py', 'offset': 0, 'length': 400}]
    assert [c['id'] for c in message['tool_calls']] == ['turn-007-call-000', 'turn-007-call-001']
    assert message['tool_calls'][0]['function']['arguments']['code'] == code
    assert message['content'] == 'I will run these experiments.'


@pytest.mark.parametrize('text', [
    call('python', code='print(1)') + 'trailing draft',
    call('python', code='print(1)') + '<tool_call><function=python>',
    call('python', code='print(1)').replace('</function>', ''),
    call('unknown', code='print(1)'),
    call('finish', test='true'), call('finish', test='1.5'), call('finish', test='-1'),
    call('finish', test='NaN'), call('finish', test=0, extra=1),
    call('finish'), call('python', code=''),
    call('inspect', command=0, stream='private', offset=0, length=10),
    call('read', path='x', offset=0, length=16001),
    call('python', code='print(1)').replace('</function>', '<parameter=code>\nprint(2)\n</parameter>\n</function>'),
    call('finish', test=0) + '\n' + call('python', code='print(1)'),
    call('python', code='print(1)') + '\n' + call('stop', reason='done'),
])
def test_native_ambiguous_incomplete_or_invalid_turns_are_rejected(text):
    with pytest.raises(ValueError):
        flow.parse_native_calls(text)


def test_native_code_syntax_errors_are_not_silently_rewritten():
    _, actions = flow.parse_native_calls(call('python', code='bad Python ='))
    assert actions == [{'action': 'python', 'code': 'bad Python ='}]


def test_tools_are_frozen_and_textual_protocol_remains_unchanged(tmp_path):
    messages = [{'role': 'user', 'content': 'task'}]
    config = tmp_path / 'config.json'
    gen.write(config, {'response_mode': 'workspace', 'generation_policy': 'native_context', 'enable_thinking': True,
                       'action_protocol': 'qwen3_coder'})
    schemas = flow.native_tools()
    gen.prepare_messages(config, messages, tmp_path / 'protocol.json', tools=schemas)
    protocol = gen.read(tmp_path / 'protocol.json')
    assert gen.template_options(protocol, 'qwen')['tools'] == schemas
    schemas[0]['function']['description'] = 'mutable outside the frozen protocol'
    assert gen.read(tmp_path / 'protocol.json')['tools'] != schemas
    with pytest.raises(ValueError):
        gen.template_options(protocol, 'gemma')
    protocol['tools'][0]['function']['name'] = 'unexpected'
    with pytest.raises(ValueError, match='changed'):
        gen.template_options(protocol, 'qwen')
    with pytest.raises(ValueError, match='schemas'):
        gen.prepare_messages(config, messages, tmp_path / 'missing.json')
    text = {'config': {'response_mode': 'workspace', 'enable_thinking': True}}
    assert gen.template_options(text, 'qwen') == {'add_generation_prompt': True, 'enable_thinking': True, 'tokenize': True}
    assert 'tools' not in gen.template_options(text, 'gemma')


@pytest.fixture
def native_session(tmp_path, monkeypatch):
    directory = tmp_path / 'case'
    bundle = directory / 'bundle'
    bundle.mkdir(parents=True)
    (bundle / 'lab.py').write_text('PUBLIC_BUNDLE_ONLY')
    (directory / 'private.json').write_text('{"secret":"PRIVATE_CHECK_DATA"}')
    config = tmp_path / 'native.json'
    gen.write(config, {'response_mode': 'workspace', 'generation_policy': 'native_context',
                      'enable_thinking': True, 'action_protocol': 'qwen3_coder'})
    prompts, executions, phases = [], [], []

    def generate(protocol, model, kind, seed, output, interpreter):
        frozen = gen.read(protocol)
        assert gen.template_options(frozen, kind)['tools'] == flow.native_tools()
        prompts.append(frozen)
        phases.append(gen.read(output.parent / 'session.json')['phase'])
        final = next(responses)
        result = final if isinstance(final, dict) else {'status': 'response_ready', 'final_response': final, 'finish_reason': 'stop'}
        output.mkdir()
        gen.write(output / 'generation.json', result)
        return result

    def execute(code, workspace, *, readonly, output, **kwargs):
        assert readonly == [bundle]
        executions.append(code)
        output.mkdir()
        stdout, stderr = output / 'stdout.txt', output / 'stderr.txt'
        stdout.write_text('observation:' + code)
        stderr.write_text('SyntaxError: actual bad code' if code == 'bad Python =' else '')
        if code == 'interrupt':
            gen.write(output / 'execution.json', {'status': 'interrupted', 'wall_seconds': 2,
                      'cpu_user_seconds': .25, 'stdout': {'path': str(stdout)}, 'stderr': {'path': str(stderr)}})
            raise KeyboardInterrupt('fixture interruption')
        return {'status': 'execution_error' if code == 'bad Python =' else 'ok',
                'returncode': 1 if code == 'bad Python =' else 0,
                'workspace': str(workspace), 'wall_seconds': 1,
                'stdout': {'path': str(stdout)}, 'stderr': {'path': str(stderr)}}

    def test(workspace, strategy, bundle, private, output, **kwargs):
        output.mkdir()
        snap = output / 'snapshot'
        snap.mkdir()
        (snap / 'strategy.py').write_text('saved strategy bytes')
        patch = output / 'patch.safetensors'
        patch.write_bytes(b'fixture data; never loaded by a real checker')
        row = {'valid': True, 'strategy': strategy, 'snapshot': str(snap), 'files': flow.tree_identity(snap),
               'patch': str(patch), 'patch_sha256': gen.sha(patch), 'execution': {'status': 'ok'},
               'development': {'only': 'FIT and VERIFY'}}
        gen.write(output / 'test.json', row)
        if strategy == 'interrupt.py':
            row.update(valid=False, error='KeyboardInterrupt: interrupted test')
            row['execution'] = {'status': 'interrupted', 'wall_seconds': 2}
            gen.write(output / 'test.json', row)
            raise KeyboardInterrupt('interrupted test')
        return row

    monkeypatch.setattr(gen, 'generate', generate)
    monkeypatch.setattr(flow, 'test_strategy', test)
    monkeypatch.setitem(sys.modules, 'quiblet.research_workspace', types.SimpleNamespace(execute=execute))
    responses = iter(())
    output = tmp_path / 'session'

    def launch(values, *, elsewhere=False):
        nonlocal responses
        responses = iter(values)
        if elsewhere:
            monkeypatch.chdir(tmp_path)
        result = flow.run_session(config, tmp_path / 'model', directory, output,
                                  execution_interpreter='/absolute/execution/python',
                                  inference_interpreter='/absolute/inference/python')
        return result, gen.read(output / 'messages.json')
    return types.SimpleNamespace(run=launch, prompts=prompts, executions=executions, phases=phases, output=output, bundle=bundle)


def test_native_multicall_history_and_errors_are_role_correct(native_session):
    first = call('python', code='bad Python =') + '\n' + call('python', code='print(2)')
    result, messages = native_session.run([first, call('stop', reason='no verified repair')])
    assert native_session.executions == ['bad Python =', 'print(2)']
    assistant = messages[1]
    assert [m['role'] for m in messages[:4]] == ['user', 'assistant', 'tool', 'tool']
    assert [m['tool_call_id'] for m in messages[2:4]] == [c['id'] for c in assistant['tool_calls']]
    assert 'SyntaxError' in messages[2]['content']
    assert result['termination'] == 'model_stop' and result['selection'] is None
    assert 'PRIVATE_CHECK_DATA' not in json.dumps(messages)
    assert str(native_session.output / 'workspace') in messages[0]['content']
    assert 'next_python_working_directory' in messages[2]['content']
    assert native_session.prompts[1]['messages'][:4] == messages[:4]


def test_valid_first_and_malformed_second_execute_neither(native_session):
    malformed = call('python', code='print(1)') + '\n<tool_call><function=read>'
    result, messages = native_session.run([malformed, call('stop', reason='format failed')])
    assert native_session.executions == []
    assert messages[1] == {'role': 'assistant', 'content': malformed, 'reasoning_content': ''}
    assert messages[2]['content'].startswith('<tool_response>\n')
    assert messages[2]['content'].endswith('\n</tool_response>')
    assert json.loads(messages[2]['content'][len('<tool_response>\n'):-len('\n</tool_response>')])['executed_calls'] == 0
    assert result['termination'] == 'model_stop'


def test_native_invalid_finish_can_recover_without_host_selection(native_session):
    result, messages = native_session.run([call('finish', test=9), call('test', strategy='strategy.py'), call('finish', test=0)], elsewhere=True)
    assert result['phase'] == 'finished' and result['selection']['test'] == 0
    assert messages[2]['role'] == 'tool' and 'successfully executed' in messages[2]['content']
    last_assistant = [m for m in messages if m['role'] == 'assistant'][-1]
    assert flow.finish_action(last_assistant, 'qwen3_coder') == {'action': 'finish', 'test': 0}
    assert set(result['sources']) == {str(p.relative_to(flow.ROOT)) for p in (flow.ROOT / 'quiblet').glob('*.py')}
    assert result['execution_interpreter'] == '/absolute/execution/python'


def test_native_reasoning_is_preserved_in_next_prompt_but_never_executed(native_session):
    reasoning = 'Consider a diagnostic, then use the actual result.\n'
    response = {'status': 'response_ready', 'finish_reason': 'stop',
                'final_response': call('python', code='print(2)'), 'reasoning_content': reasoning}
    _, messages = native_session.run([response, call('stop', reason='done')])
    assert native_session.executions == ['print(2)']
    assert messages[1]['reasoning_content'] == reasoning
    assert native_session.prompts[1]['messages'][1] == messages[1]


def test_native_repeated_call_stops_despite_new_call_ids(native_session):
    action = call('python', code='print(1)')
    result, messages = native_session.run([action, action])
    assert result['termination'] == 'repeated_action_and_observation'
    assert result['selection'] is None and len(native_session.executions) == 2


def test_native_repetition_never_dispatches_partial_calls(native_session):
    result, _ = native_session.run([{'status': 'generated', 'finish_reason': 'repetition', 'final_response': call('python', code='print(1)')}])
    assert result['termination'] == 'exact_output_repetition'
    assert native_session.executions == []


def test_interrupted_multicall_preserves_pending_calls_without_invented_results(native_session):
    with pytest.raises(KeyboardInterrupt):
        native_session.run([call('python', code='interrupt') + '\n' + call('python', code='must not execute')])
    record = gen.read(native_session.output / 'session.json')
    messages = gen.read(native_session.output / 'messages.json')
    assert [c['status'] for c in record['tool_turns'][0]['calls']] == ['interrupted', 'not_executed']
    assert not any(m['role'] == 'tool' for m in messages)
    assert native_session.executions == ['interrupt']
    assert len(record['commands']) == 1 and record['commands'][0]['wall_seconds'] == 2
    assert record['commands'][0]['receipt_sha256']


def test_interrupted_test_receipt_remains_in_attempt_ledger(native_session):
    with pytest.raises(KeyboardInterrupt):
        native_session.run([call('test', strategy='interrupt.py') + '\n' + call('python', code='must not execute')])
    record = gen.read(native_session.output / 'session.json')
    assert len(record['tests']) == 1 and record['tests'][0]['valid'] is False
    assert record['tests'][0]['execution']['wall_seconds'] == 2
    assert [c['status'] for c in record['tool_turns'][0]['calls']] == ['interrupted', 'not_executed']
    assert native_session.executions == []


def test_bad_research_response_returns_error_and_clears_wait_state(native_session, monkeypatch):
    def deliver(_seconds):
        gen.write(native_session.output / 'research-000' / 'response.json', {'query': 'wrong query', 'sources': []})
    monkeypatch.setattr(flow.time, 'sleep', deliver)
    result, messages = native_session.run([call('research', query='public method'), call('stop', reason='done')])
    assert result['termination'] == 'model_stop'
    assert messages[2]['role'] == 'tool' and 'Invalid research broker response' in messages[2]['content']
    assert result['research'][0]['response_sha256']
    assert native_session.phases == ['developing', 'developing']


def _reference_root():
    return Path(os.environ.get('QUIBLET_REFERENCE_ROOT', Path(__file__).resolve().parents[1]))


def test_history_renders_with_actual_pinned_qwen_template(native_session):
    from jinja2 import Environment
    template = _reference_root() / 'data/cache/investigators/qwen3.5-9b-4bit/chat_template.jinja'
    if not template.is_file():
        pytest.skip('Pinned Qwen template is not installed')
    assert gen.sha(template) == 'a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715'
    _, messages = native_session.run([call('python', code='bad Python ='), call('stop', reason='done')])
    environment = Environment()
    def raise_error(text):
        raise ValueError(text)
    environment.globals['raise_exception'] = raise_error
    prompt = environment.from_string(template.read_text()).render(messages=messages[:3], tools=flow.native_tools(),
                                                               add_generation_prompt=True, enable_thinking=True)
    assert '<tools>' in prompt and '<function=python>' in prompt
    assert '<tool_response>' in prompt and 'SyntaxError' in prompt
    assert '<parameter=code>\nbad Python =\n</parameter>' in prompt
    gen.validate_prompt_prefix(prompt, 'qwen', True)


def test_valid_call_matches_installed_qwen3_coder_parser():
    parsers = list((_reference_root() / '.venv-mlx/lib').glob('python*/site-packages/mlx_lm/tool_parsers/qwen3_coder.py'))
    if not parsers:
        pytest.skip('Installed MLX parser not available')
    spec = importlib.util.spec_from_file_location('installed_qwen_parser', parsers[0])
    parser = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parser)
    for text in (call('python', code='if True:\n    print("hello")'), call('read', path='tool.py', offset=3, length=40),
                 call('read', path='tool.py', offset='1e2', length='40.0'), call('finish', test='1.0'),
                 call('python', code='print("<tool_call>", "</think>", "<parameter=code>", "</function>")')):
        message, _ = flow.parse_native_calls(text)
        body = text[len('<tool_call>'): -len('</tool_call>')].strip()
        assert parser.parse_tool_call(body, flow.native_tools()) == message['tool_calls'][0]['function']
