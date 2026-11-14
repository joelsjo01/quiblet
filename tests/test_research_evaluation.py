import hashlib
import json
import os
import shutil
from pathlib import Path
import types
import zipfile

import pytest
import torch
from safetensors.torch import save_file

from quiblet import research_case as case
from quiblet import research_evaluation as evaluation
from quiblet import research_investigator as flow
from quiblet.cases import digest, read_json, write_json


@pytest.fixture
def study(tmp_path, monkeypatch):
    cases = {}
    for name in evaluation.CASE_NAMES:
        directory = tmp_path / name
        bundle = directory / 'bundle'
        bundle.mkdir(parents=True)
        endpoints = {'hatecheck': ('m2', 'm3'), 'm3-m4': ('m3', 'm4'), 'healthy': ('m3', 'm3')}[name]
        write_json(bundle / 'case.json', {'version': 1, 'case_id': name, 'files': {},
                   'healthy': name == 'healthy', 'case_group': 'related updates',
                   'models': {role: {'sha256': value} for role, value in zip(('reference', 'updated'), endpoints)},
                   'parameters': {'head.weight': {'shape': [1], 'dtype': 'torch.float32', 'bytes': 4}},
                   'shared_acquisition': {'note': 'previously charged'}})
        write_json(directory / 'private.json', {'bundle': str(bundle), 'preparation_seconds': 2})
        cases[name] = str(directory)

    def private(path):
        value = read_json(path)
        return value, read_json(Path(value['bundle']) / 'case.json')
    monkeypatch.setattr(case, '_load_private', private)
    session = tmp_path / 'session'
    snapshot = session / 'test-000' / 'snapshot'
    snapshot.mkdir(parents=True)
    # Deliberately invalid Python: the controller must never import this itself.
    (snapshot / 'strategy.py').write_text('NOT PYTHON: never execute on host')
    (snapshot / 'helper.txt').write_text('immutable useful method')
    patch = session / 'test-000' / 'patch.safetensors'
    save_file({'head.weight': torch.tensor([1.])}, str(patch))
    row = {'valid': True, 'strategy': 'strategy.py', 'snapshot': str(snapshot),
           'files': flow.tree_identity(snapshot), 'patch': str(patch), 'patch_sha256': digest(patch),
           'execution': {'wall_seconds': 3, 'cpu_user_seconds': 1, 'peak_rss_bytes_observed': 100},
           'development': {'wall_seconds': 4}}
    write_json(session / 'test-000' / 'test.json', row)
    write_json(session / 'messages.json', [{'role': 'assistant', 'content': '{"action":"finish","test":0}'}])
    sources = {str(p.relative_to(evaluation.ROOT)): digest(p)
               for p in sorted((evaluation.ROOT / 'quiblet').glob('*.py'))}
    config = b'{"response_mode":"workspace"}'
    with zipfile.ZipFile(session / 'source.zip', 'w') as archive:
        for name in sources:
            archive.write(evaluation.ROOT / name, name)
        archive.writestr('config.json', config)
    record = {'phase': 'finished', 'termination': 'model_finish', 'sources': sources,
              'source_archive_sha256': digest(session / 'source.zip'),
              'config_sha256': hashlib.sha256(config).hexdigest(),
              'case_directory': cases['hatecheck'],
              'bundle_files': flow.tree_identity(Path(cases['hatecheck']) / 'bundle'),
              'private_sha256': digest(Path(cases['hatecheck']) / 'private.json'),
              'messages_sha256': digest(session / 'messages.json'), 'tests': [row],
              'selection': flow.select_test([row], 0), 'wall_seconds': 20,
              'commands': [{'wall_seconds': 2, 'cpu_user_seconds': 1}],
              'generations': [{'total_seconds': 10, 'recorded_generation_tokens': 30,
                               'peak_process_rss_bytes': 200}]}
    write_json(session / 'session.json', record)
    events, failure = [], set()

    def run(snapshot, strategy, bundle, output, **kwargs):
        name = read_json(Path(bundle) / 'case.json')['case_id']
        events.append(('reuse', name))
        assert flow.tree_identity(snapshot) == row['files']
        assert strategy == row['strategy']
        Path(output).mkdir(parents=True)
        execution = {'status': 'execution_error' if name in failure else 'ok',
                     'wall_seconds': 5, 'cpu_user_seconds': 2, 'peak_rss_bytes_observed': 120}
        if name in failure:
            return {'execution': execution, 'patch': None, 'error': 'real failure'}
        destination = Path(output) / 'generated.safetensors'
        save_file({'head.weight': torch.tensor([2.])}, str(destination))
        return {'execution': execution, 'patch': str(destination), 'patch_sha256': digest(destination)}
    monkeypatch.setattr(flow, 'run_strategy', run)

    def check(output, name, stage):
        frozen = evaluation.verify_freeze(output)
        assert set(frozen['selections']) == set(evaluation.CASE_NAMES)
        assert all(r['status'] in ('selected', 'failed', 'not_submitted') for r in frozen['selections'].values())
        assert [('reuse', 'm3-m4'), ('reuse', 'healthy')] == [e for e in events if e[0] == 'reuse']
        events.append((stage, name))
        path = Path(output) / name / f'{stage}.json'
        path.with_suffix('.npz').write_bytes(b'raw fixture')
        report = {'phase': 'complete', 'stage': stage, 'score': {'recovered': 1}, 'replay_exact': stage == 'replay',
                  'private_sha256': frozen['cases'][name]['private_sha256'],
                  'patch': frozen['selections'][name]['validation'], 'raw_sha256': digest(path.with_suffix('.npz'))}
        if stage == 'replay':
            report['original_check_sha256'] = digest(Path(output) / name / 'check.json')
        write_json(path, report)
        return {'status': 'complete', 'report': str(path), 'report_sha256': digest(path),
                'wall_seconds': 1, 'cpu_user_seconds': .5, 'worker_cost': {'peak_rss_bytes': 80}}
    monkeypatch.setattr(evaluation, '_run_checker', check)
    return types.SimpleNamespace(session=session, cases=cases, output=tmp_path / 'evaluation',
                                 events=events, failure=failure, row=row, record=record)


def test_all_selections_frozen_before_first_check_and_exact_primary(study):
    result = evaluation.complete(study.session, study.cases, study.output)
    assert result['case_denominator'] == 3
    assert study.events[:2] == [('reuse', 'm3-m4'), ('reuse', 'healthy')]
    assert len(study.events) == 8
    frozen = evaluation.verify_freeze(study.output)
    assert frozen['selections']['hatecheck']['patch_sha256'] == study.row['patch_sha256']
    assert frozen['files'] == study.row['files']
    assert all(r['check_status'] == 'complete' for r in result['outcomes'].values())
    costs = result['costs']
    assert costs['generation_wall_seconds_nested'] == 10
    assert costs['development_worker_wall_seconds_nested'] == 5
    assert costs['development_evaluation_wall_seconds_nested'] == 4
    assert costs['recorded_pipeline_wall_seconds'] == 20 + result['completion_driver_cost']['wall_seconds']
    assert costs['check_and_replay_wall_seconds'] == 6
    assert costs['recorded_generation_tokens'] == 30
    assert costs['recorded_worker_cpu_seconds'] == 9
    assert 'CPU' in costs['accounting']


def test_failed_reuse_is_preserved_without_abstention_or_fallback(study):
    study.failure.add('m3-m4')
    result = evaluation.complete(study.session, study.cases, study.output)
    assert result['outcomes']['m3-m4'] == {'selection_status': 'failed', 'check_status': 'not_checked', 'replay_status': 'not_checked'}
    assert result['case_denominator'] == 3
    assert not (study.output / 'm3-m4' / 'patch.safetensors').exists()
    assert ('check', 'm3-m4') not in study.events
    assert 'real failure' in read_json(study.output / 'freeze.json')['selections']['m3-m4']['error']


def test_nonfinish_session_never_selects_latest_test(study):
    record = study.record | {'phase': 'stopped', 'termination': 'exact_output_repetition', 'selection': None}
    write_json(study.session / 'session.json', record)
    result = evaluation.complete(study.session, study.cases, study.output)
    assert result['phase'] == 'uncompleted'
    assert study.events == []
    assert all(row['selection_status'] == 'not_submitted' for row in result['outcomes'].values())
    assert result['case_denominator'] == 3


@pytest.mark.parametrize('missing', evaluation.CASE_NAMES)
def test_incomplete_case_declaration_rejected_before_execution(study, missing):
    cases = dict(study.cases)
    del cases[missing]
    with pytest.raises(ValueError, match='exactly'):
        evaluation.freeze(study.session, cases, study.output)
    assert not study.events


def test_wrong_case_mapping_cannot_masquerade_as_reuse(study):
    cases = study.cases | {'m3-m4': study.cases['hatecheck']}
    with pytest.raises(ValueError, match='own prepared'):
        evaluation.freeze(study.session, cases, study.output)
    assert not study.events


@pytest.mark.parametrize('kind', ['snapshot', 'patch', 'config', 'messages', 'test'])
def test_changed_original_selection_or_provenance_rejected(study, kind):
    if kind == 'snapshot':
        (Path(study.row['snapshot']) / 'helper.txt').write_text('edited')
    elif kind == 'patch':
        save_file({'head.weight': torch.tensor([9.])}, study.row['patch'])
    elif kind == 'config':
        study.record['config_sha256'] = '0' * 64
        write_json(study.session / 'session.json', study.record)
    elif kind == 'messages':
        (study.session / 'messages.json').write_text('[]')
    else:
        write_json(study.session / 'test-000' / 'test.json', {'valid': False})
    with pytest.raises(ValueError):
        evaluation.freeze(study.session, study.cases, study.output)
    assert not study.events


@pytest.mark.parametrize('kind', ['snapshot', 'patch', 'bundle', 'manifest'])
def test_changes_after_freeze_block_every_check(study, kind):
    evaluation.freeze(study.session, study.cases, study.output)
    if kind == 'snapshot':
        (study.output / 'snapshot' / 'strategy.py').write_text('changed')
    elif kind == 'patch':
        save_file({'head.weight': torch.tensor([9.])}, str(study.output / 'healthy' / 'patch.safetensors'))
    elif kind == 'bundle':
        (Path(study.cases['healthy']) / 'bundle' / 'unrecorded').write_text('changed')
    else:
        value = read_json(study.output / 'freeze.json')
        del value['selections']['healthy']
        write_json(study.output / 'freeze.json', value)
        write_json(study.output / 'freeze.receipt.json', {'freeze_sha256': digest(study.output / 'freeze.json')})
    with pytest.raises(ValueError):
        evaluation.run_checks(study.output)
    assert not any(e[0] == 'check' for e in study.events)


def test_finish_receipt_must_match_model_selected_index(study):
    write_json(study.session / 'messages.json', [{'role': 'assistant', 'content': '{"action":"stop","reason":"no"}'}])
    study.record['messages_sha256'] = digest(study.session / 'messages.json')
    write_json(study.session / 'session.json', study.record)
    with pytest.raises(ValueError, match='FINISH'):
        evaluation.freeze(study.session, study.cases, study.output)


def test_native_finish_provenance_and_schema_are_verified(study):
    config = json.dumps({'response_mode': 'workspace', 'action_protocol': 'qwen3_coder'}).encode()
    with zipfile.ZipFile(study.session / 'source.zip', 'w') as archive:
        for name in study.record['sources']:
            archive.write(evaluation.ROOT / name, name)
        archive.writestr('config.json', config)
    message, _ = flow.parse_native_calls('<tool_call>\n<function=finish>\n<parameter=test>\n0\n</parameter>\n</function>\n</tool_call>', 3)
    write_json(study.session / 'messages.json', [message, {'role': 'tool', 'tool_call_id': message['tool_calls'][0]['id'],
                                                        'name': 'finish', 'content': '{"status":"finished"}'}])
    study.record.update(action_protocol='qwen3_coder',
                        source_archive_sha256=digest(study.session / 'source.zip'),
                        config_sha256=hashlib.sha256(config).hexdigest(),
                        messages_sha256=digest(study.session / 'messages.json'),
                        tools_sha256=hashlib.sha256(json.dumps(flow.native_tools(), sort_keys=True, ensure_ascii=False,
                                                  separators=(',', ':'), allow_nan=False).encode()).hexdigest())
    write_json(study.session / 'session.json', study.record)
    assert evaluation._session(study.session)['selection']['test'] == 0
    study.record['tools_sha256'] = 'bad schema identity'
    write_json(study.session / 'session.json', study.record)
    with pytest.raises(ValueError, match='schemas differ'):
        evaluation._session(study.session)


def continued_study(study, *, parent_finish_error=False):
    """Two real, separately pinned source archives; no archived Python executes."""
    parent = study.session.parent / 'ancestor'
    parent.mkdir()
    (parent / 'workspace').mkdir()
    (parent / 'workspace' / 'method.py').write_text('OLD_REJECTED_CODE_MUST_NOT_EXECUTE')
    model = study.session.parent / 'model'
    model.mkdir()
    write_json(model / 'quiblet-manifest.json', {'fixture_model': 'same weights'})
    config = {'response_mode': 'workspace', 'action_protocol': 'qwen3_coder', 'enable_thinking': True}
    config_path = study.session.parent / 'continued-config.json'
    write_json(config_path, config)
    config_bytes = config_path.read_bytes()
    config_sha = digest(config_path)
    tools_sha = hashlib.sha256(json.dumps(flow.native_tools(), sort_keys=True, ensure_ascii=False,
                                         separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    tool = ('<tool_call><function=finish><parameter=test>0</parameter></function></tool_call>' if parent_finish_error else
            '<tool_call><function=python><parameter=code>OLD_REJECTED_CODE_MUST_NOT_EXECUTE</parameter></function></tool_call>')
    assistant, _ = flow.parse_native_calls(tool, 0)
    call = assistant['tool_calls'][0]
    history = [{'role': 'user', 'content': 'Original investigation'}, assistant,
               {'role': 'tool', 'tool_call_id': call['id'], 'name': call['function']['name'], 'content': '{"error":"old failed attempt"}'}]
    write_json(parent / 'messages.json', history)
    archived = {name: (evaluation.ROOT / name).read_bytes() for name in study.record['sources']}
    # Demonstrate that old code is checked against its own archive, not current code.
    archived['quiblet/investigator.py'] += b'\n# Prior source epoch fixture.\n'
    parent_sources = {name: hashlib.sha256(value).hexdigest() for name, value in archived.items()}
    with zipfile.ZipFile(parent / 'source.zip', 'w') as archive:
        for name, value in archived.items(): archive.writestr(name, value)
        archive.writestr('config.json', config_bytes)
    turn = parent / 'turn-000'
    turn.mkdir()
    protocol = {'config': config, 'config_sha256': config_sha, 'tools_sha256': tools_sha,
                'messages': history[:1]}
    write_json(parent / 'turn-000-protocol.json', protocol)
    request = {'protocol': protocol, 'protocol_sha256': digest(parent / 'turn-000-protocol.json'),
               'model_directory': str(model), 'model_manifest_sha256': digest(model / 'quiblet-manifest.json'),
               'model_manifest': read_json(model / 'quiblet-manifest.json'), 'kind': 'qwen', 'seed': 1,
               'generator_sha256': parent_sources['quiblet/investigator.py']}
    write_json(turn / 'request.json', request)
    (turn / 'raw-response.txt').write_text('Original accepted reasoning.\n</think>\n' + tool + '<|im_end|>')
    generation = {'request_sha256': digest(turn / 'request.json'), 'recorded_generation_tokens': 70,
                  'total_seconds': 12, 'peak_process_rss_bytes': 500, 'finish_reason': 'stop',
                  'raw_sha256': digest(turn / 'raw-response.txt')}
    write_json(turn / 'generation.json', generation)
    command_dir = parent / 'command-000'
    command_dir.mkdir()
    logs = {}
    for stream in ('stdout', 'stderr'):
        path = command_dir / (stream + '.txt')
        path.write_text('Preserved prior attempt')
        logs[stream] = {'path': str(path), 'sha256': digest(path)}
    old = {'phase': 'stopped', 'termination': 'host_stop', 'kind': 'qwen', 'seed': 1,
           'action_protocol': 'qwen3_coder', 'tests': [], 'selection': None, 'sources': parent_sources,
           'source_archive_sha256': digest(parent / 'source.zip'), 'config_sha256': config_sha,
           'tools_sha256': tools_sha, 'messages_sha256': digest(parent / 'messages.json'),
           'case_directory': study.cases['hatecheck'], 'bundle_files': study.record['bundle_files'],
           'private_sha256': study.record['private_sha256'], 'generations': [generation], 'research': [],
           'commands': [{**logs, 'wall_seconds': 3, 'cpu_user_seconds': 2, 'peak_rss_bytes_observed': 300}],
           'tool_turns': [{'turn': 0, 'calls': [{'id': call['id'], 'name': call['function']['name'], 'status': 'returned'}]}],
           'wall_seconds': 40, 'cpu': {'parent_user_seconds': 4, 'children_user_seconds': 9}}
    write_json(parent / 'session.json', old)
    with zipfile.ZipFile(study.session / 'source.zip', 'w') as archive:
        for name in study.record['sources']: archive.write(evaluation.ROOT / name, name)
        archive.writestr('config.json', config_bytes)
    receipt, retained, _ = flow.prepare_continuation(parent, study.session, config_path, model,
                                                     study.cases['hatecheck'], 'qwen', 1)
    final, _ = flow.parse_native_calls('<tool_call><function=finish><parameter=test>0</parameter></function></tool_call>', 1)
    write_json(study.session / 'messages.json', retained + [final, {'role': 'tool', 'name': 'finish',
               'tool_call_id': final['tool_calls'][0]['id'], 'content': '{"status":"finished"}'}])
    study.record.update(action_protocol='qwen3_coder', kind='qwen', seed=1, tools_sha256=tools_sha,
                        config_sha256=config_sha, source_archive_sha256=digest(study.session / 'source.zip'),
                        continuation=receipt, continuation_sha256=digest(study.session / 'continuation.json'),
                        messages_sha256=digest(study.session / 'messages.json'))
    write_json(study.session / 'session.json', study.record)
    return parent, receipt


def test_continued_evaluation_preserves_ancestor_and_counts_work_once(study):
    parent, receipt = continued_study(study)
    before = flow.tree_identity(parent)
    result = evaluation.complete(study.session, study.cases, study.output)
    assert flow.tree_identity(parent) == before
    assert result['costs']['session_wall_seconds_inclusive'] == 60
    assert result['costs']['current_epoch_wall_seconds_inclusive'] == 20
    assert result['costs']['recorded_generation_tokens'] == 100
    assert result['costs']['generation_wall_seconds_nested'] == 22
    assert result['costs']['development_worker_wall_seconds_nested'] == 8
    assert result['costs']['recorded_worker_cpu_seconds'] == 11
    assert result['costs']['generation_peak_rss_bytes_observed'] == 500
    assert result['costs']['source_epochs'] == 2
    assert result['costs']['inherited_session_costs'] == receipt['inherited_costs']
    assert result['costs']['recorded_pipeline_wall_seconds'] == 60 + result['completion_driver_cost']['wall_seconds']
    assert read_json(study.output / 'freeze.json')['continuation'] == receipt


def test_legacy_v1_history_and_cost_receipt_remain_valid(study):
    parent, receipt = continued_study(study)
    old = read_json(parent / 'session.json')
    legacy = {key: value for key, value in receipt.items() if key not in
              ('source_epochs', 'config_changes', 'history_transform', 'history_input_messages')}
    legacy.update(version=1, correction_message={'role': 'user', 'content': 'Original legacy resumption notice'})
    legacy['inherited_costs'] = {**legacy['inherited_costs'], 'cpu': old['cpu']}
    write_json(study.session / 'continuation.json', legacy)
    tail = read_json(study.session / 'messages.json')[-2:]
    write_json(study.session / 'messages.json', read_json(parent / 'messages.json') + [legacy['correction_message']] + tail)
    study.record.update(continuation=legacy, continuation_sha256=digest(study.session / 'continuation.json'),
                        messages_sha256=digest(study.session / 'messages.json'))
    write_json(study.session / 'session.json', study.record)
    result = evaluation.complete(study.session, study.cases, study.output)
    assert result['costs']['source_epochs'] == 2
    assert result['costs']['session_wall_seconds_inclusive'] == 60
    assert result['costs']['inherited_session_costs']['cpu'] == old['cpu']


def three_epoch_study(study):
    parent, _ = continued_study(study)
    middle = study.session.parent / 'middle-epoch'
    middle.mkdir()
    config = study.session.parent / 'continued-config.json'
    model = study.session.parent / 'model'
    receipt, inherited_history, _ = flow.prepare_continuation(parent, middle, config, model, study.cases['hatecheck'], 'qwen', 1)
    previous = read_json(parent / 'session.json')
    archived = {name: (evaluation.ROOT / name).read_bytes() for name in study.record['sources']}
    archived['quiblet/investigator.py'] += b'\n# Middle source epoch, never executed.\n'
    sources = {name: hashlib.sha256(value).hexdigest() for name, value in archived.items()}
    with zipfile.ZipFile(middle / 'source.zip', 'w') as archive:
        for name, value in archived.items(): archive.writestr(name, value)
        archive.write(config, 'config.json')
    tool = '<tool_call><function=python><parameter=code>SECOND_PRIOR_ERROR_NOT_REPLAYED</parameter></function></tool_call>'
    assistant, _ = flow.parse_native_calls(tool, 1)
    history = inherited_history + [assistant, {'role': 'tool', 'tool_call_id': assistant['tool_calls'][0]['id'],
                                               'name': 'python', 'content': 'Preserved second error'}]
    write_json(middle / 'messages.json', history)
    turn = middle / 'turn-001'; turn.mkdir()
    protocol = {'config': read_json(config), 'config_sha256': digest(config),
                'tools_sha256': previous['tools_sha256'], 'messages': inherited_history}
    write_json(middle / 'turn-001-protocol.json', protocol)
    request = {'protocol': protocol, 'protocol_sha256': digest(middle / 'turn-001-protocol.json'),
               'model_directory': str(model), 'model_manifest_sha256': digest(model / 'quiblet-manifest.json'),
               'model_manifest': read_json(model / 'quiblet-manifest.json'), 'kind': 'qwen', 'seed': 1,
               'generator_sha256': sources['quiblet/investigator.py']}
    write_json(turn / 'request.json', request)
    (turn / 'raw-response.txt').write_text('Second exact reasoning.\n</think>\n' + tool + '<|im_end|>')
    generation = {'request_sha256': digest(turn / 'request.json'), 'finish_reason': 'stop',
                  'raw_sha256': digest(turn / 'raw-response.txt'), 'recorded_generation_tokens': 50,
                  'total_seconds': 8, 'peak_process_rss_bytes': 600}
    write_json(turn / 'generation.json', generation)
    command = middle / 'command-001'; command.mkdir()
    logs = {}
    for stream in ('stdout', 'stderr'):
        path = command / (stream + '.txt'); path.write_text('Original second attempt')
        logs[stream] = {'path': str(path), 'sha256': digest(path)}
    row = {**previous, 'sources': sources, 'source_archive_sha256': digest(middle / 'source.zip'),
           'messages_sha256': digest(middle / 'messages.json'), 'generations': [generation],
           'commands': [{**logs, 'wall_seconds': 4, 'cpu_user_seconds': 1, 'peak_rss_bytes_observed': 400}],
           'tool_turns': [{'turn': 1, 'calls': [{'id': assistant['tool_calls'][0]['id'], 'name': 'python', 'status': 'returned'}]}],
           'wall_seconds': 30, 'cpu': {'parent_user_seconds': 5}, 'continuation': receipt,
           'continuation_sha256': digest(middle / 'continuation.json')}
    write_json(middle / 'session.json', row)
    for name in ('initial-workspace', 'workspace'): shutil.rmtree(study.session / name)
    receipt, retained, _ = flow.prepare_continuation(middle, study.session, config, model, study.cases['hatecheck'], 'qwen', 1)
    final, _ = flow.parse_native_calls('<tool_call><function=finish><parameter=test>0</parameter></function></tool_call>', 2)
    write_json(study.session / 'messages.json', retained + [final, {'role': 'tool', 'name': 'finish',
               'tool_call_id': final['tool_calls'][0]['id'], 'content': '{"status":"finished"}'}])
    study.record.update(continuation=receipt, continuation_sha256=digest(study.session / 'continuation.json'),
                        messages_sha256=digest(study.session / 'messages.json'))
    write_json(study.session / 'session.json', study.record)
    return parent, middle, receipt


def test_three_epochs_verify_full_provenance_history_selection_and_complete_costs(study):
    parent, middle, receipt = three_epoch_study(study)
    original = {str(path): flow.tree_identity(path) for path in (parent, middle)}
    result = evaluation.complete(study.session, study.cases, study.output)
    assert original == {str(path): flow.tree_identity(path) for path in (parent, middle)}
    assert result['costs']['source_epochs'] == 3
    assert result['costs']['session_wall_seconds_inclusive'] == 90
    assert result['costs']['recorded_generation_tokens'] == 150
    assert result['costs']['generation_wall_seconds_nested'] == 30
    assert result['costs']['development_worker_wall_seconds_nested'] == 12
    assert receipt['parent_counts'] == {'generations': 2, 'commands': 2, 'research': 0, 'tests': 0}
    history = read_json(study.session / 'messages.json')
    reasoning = [row['reasoning_content'] for row in history if row.get('reasoning_content')]
    assert reasoning == ['Original accepted reasoning.\n', 'Second exact reasoning.\n']
    assert history[0] == {'role': 'user', 'content': 'Original investigation'}
    assert history[receipt['history_input_messages']]['tool_calls'][0]['function']['name'] == 'finish'


@pytest.mark.parametrize('changed', ['old_raw', 'middle_history', 'restored_reasoning', 'transformation_receipt'])
def test_recursive_history_provenance_tamper_blocks_all_reuse(study, changed):
    parent, middle, receipt = three_epoch_study(study)
    if changed == 'old_raw': (parent / 'turn-000/raw-response.txt').write_text('Changed old reasoning')
    elif changed == 'middle_history': write_json(middle / 'messages.json', [])
    elif changed == 'restored_reasoning':
        history = read_json(study.session / 'messages.json')
        history[1]['reasoning_content'] = 'Host-written replacement'
        write_json(study.session / 'messages.json', history)
        study.record['messages_sha256'] = digest(study.session / 'messages.json')
    else:
        receipt['history_transform'][0]['reasoning_sha256'] = 'forged'
        write_json(study.session / 'continuation.json', receipt)
        study.record['continuation_sha256'] = digest(study.session / 'continuation.json')
    write_json(study.session / 'session.json', study.record)
    with pytest.raises(ValueError): evaluation.freeze(study.session, study.cases, study.output)
    assert not study.events


@pytest.mark.parametrize('changed', ['parent_source', 'parent_workspace', 'parent_messages', 'initial_workspace', 'history', 'costs'])
def test_continuation_changes_fail_before_reuse_or_check(study, changed):
    parent, _ = continued_study(study)
    if changed == 'parent_source': (parent / 'source.zip').write_bytes(b'changed archive')
    elif changed == 'parent_workspace': (parent / 'workspace/method.py').write_text('changed')
    elif changed == 'parent_messages': write_json(parent / 'messages.json', [])
    elif changed == 'initial_workspace': (study.session / 'initial-workspace/method.py').write_text('changed')
    elif changed == 'history':
        messages = read_json(study.session / 'messages.json')
        messages[0]['content'] = 'Old observation deleted or rewritten'
        write_json(study.session / 'messages.json', messages)
        study.record['messages_sha256'] = digest(study.session / 'messages.json')
        write_json(study.session / 'session.json', study.record)
    else:
        study.record['continuation']['inherited_costs']['wall_seconds'] = 0
        write_json(study.session / 'continuation.json', study.record['continuation'])
        study.record['continuation_sha256'] = digest(study.session / 'continuation.json')
        write_json(study.session / 'session.json', study.record)
    with pytest.raises(ValueError): evaluation.freeze(study.session, study.cases, study.output)
    assert not study.events


def test_failed_ancestor_finish_cannot_select_a_new_test_without_new_finish(study):
    continued_study(study, parent_finish_error=True)
    count = study.record['continuation']['history_prefix_messages']
    messages = read_json(study.session / 'messages.json')[:count + 1]
    write_json(study.session / 'messages.json', messages)
    study.record['messages_sha256'] = digest(study.session / 'messages.json')
    write_json(study.session / 'session.json', study.record)
    with pytest.raises(ValueError, match='new source epoch'):
        evaluation.freeze(study.session, study.cases, study.output)
    assert not study.events


def cost_chain(study):
    """Independent cost-only fixture; all ledgers contain just their own epoch."""
    paths = [study.session.parent / name for name in ('cost-first', 'cost-second')]
    epochs = []
    for i, (directory, wall, tokens, generation_wall, command_wall) in enumerate(
            zip(paths, (40, 30), (70, 50), (12, 8), (3, 4))):
        directory.mkdir()
        row = {'phase': 'stopped', 'termination': 'host_stop', 'tests': [], 'selection': None,
               'wall_seconds': wall, 'cpu': {'parent_user_seconds': 4 + i}, 'research': [],
               'generations': [{'recorded_generation_tokens': tokens, 'total_seconds': generation_wall,
                                'peak_process_rss_bytes': 500 + i * 100}],
               'commands': [{'wall_seconds': command_wall, 'cpu_user_seconds': 2 - i,
                             'peak_rss_bytes_observed': 300 + i * 100}]}
        if i:
            old_path, old = epochs[0]
            row['continuation'] = {'version': 1, 'parent_directory': str(old_path),
                'inherited_costs': {'wall_seconds': old['wall_seconds'], 'cpu': old['cpu'],
                    'recorded_generation_tokens': 70, 'generation_wall_seconds_nested': 12,
                    'development_worker_wall_seconds_nested': 3}}
        write_json(directory / 'session.json', row)
        epochs.append((directory, row))
    sources = [{'directory': str(path), 'session_sha256': digest(path / 'session.json'),
                'counts': {key: len(row[key]) for key in ('generations', 'commands', 'research', 'tests')}}
               for path, row in epochs]
    receipt = {'version': 2, 'parent_directory': str(paths[-1]), 'source_epochs': sources,
               'parent_counts': {'generations': 2, 'commands': 2, 'research': 0, 'tests': 0},
               'history_input_messages': 0,
               'inherited_costs': {'wall_seconds': 70,
                   'cpu': [{'directory': str(path), 'session_sha256': digest(path / 'session.json'), 'cpu': row['cpu']}
                           for path, row in epochs],
                   'recorded_generation_tokens': 120, 'generation_wall_seconds_nested': 20,
                   'development_worker_wall_seconds_nested': 7}}
    return receipt, epochs


def test_recursive_costs_use_raw_epoch_ledgers_once_and_preserve_cpu_provenance(study):
    receipt, epochs = cost_chain(study)
    inherited, actual = evaluation._inherited_costs({'continuation': receipt})
    assert inherited == receipt['inherited_costs']
    assert actual == epochs
    assert inherited['wall_seconds'] == 70  # Not 40 + (40 + 30).
    assert inherited['recorded_generation_tokens'] == 120
    assert len(inherited['cpu']) == 2


@pytest.mark.parametrize('changed', ['inner_cost', 'outer_cost', 'epochs', 'indices', 'cycle', 'submitted'])
def test_recursive_cost_receipt_tampering_is_rejected(study, changed):
    receipt, epochs = cost_chain(study)
    path, middle = epochs[-1]
    if changed == 'inner_cost': middle['continuation']['inherited_costs']['wall_seconds'] = 0
    elif changed == 'outer_cost': receipt['inherited_costs']['recorded_generation_tokens'] = 0
    elif changed == 'epochs': receipt['source_epochs'].reverse()
    elif changed == 'indices': receipt['parent_counts']['commands'] += 1
    elif changed == 'cycle': middle['continuation']['parent_directory'] = str(path)
    else: middle['selection'] = {'test': 0}
    write_json(path / 'session.json', middle)
    with pytest.raises(ValueError): evaluation._inherited_costs({'continuation': receipt})


def test_summary_counts_three_epochs_without_double_charging_parent_aggregate(study, monkeypatch):
    # Ancestry provenance/history have their own integration tests; this isolates
    # summary arithmetic through the complete fake checker/replay pipeline.
    receipt, _ = cost_chain(study)
    study.record['continuation'] = receipt
    write_json(study.session / 'session.json', study.record)
    monkeypatch.setattr(flow, 'verify_continuation', lambda *_: None)
    result = evaluation.complete(study.session, study.cases, study.output)
    costs = result['costs']
    assert costs['source_epochs'] == 3
    assert costs['session_wall_seconds_inclusive'] == 90
    assert costs['current_epoch_wall_seconds_inclusive'] == 20
    assert costs['recorded_generation_tokens'] == 150
    assert costs['generation_wall_seconds_nested'] == 30
    assert costs['development_worker_wall_seconds_nested'] == 12
    assert costs['recorded_worker_cpu_seconds'] == 12
    assert costs['generation_peak_rss_bytes_observed'] == 600
    assert costs['execution_peak_rss_bytes_observed'] == 400
    assert costs['recorded_pipeline_wall_seconds'] == 90 + result['completion_driver_cost']['wall_seconds']
    assert 'across 3 source epochs' in result['interpretation']


def test_official_template_keeps_reasoning_across_wrapped_host_feedback():
    """The native exception preserves the original task's tool-loop boundary."""
    from jinja2 import Environment
    root = Path(os.environ.get('QUIBLET_REFERENCE_ROOT', '/Users/joel/Desktop/quiblet'))
    template = root / 'data/cache/investigators/qwen3.5-9b-4bit/chat_template.jinja'
    if not template.is_file():
        pytest.skip('Pinned native template unavailable')
    assert digest(template) == 'a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715'
    assistant, _ = flow.parse_native_calls(
        '<tool_call><function=read><parameter=path>method.py</parameter>'
        '<parameter=offset>0</parameter><parameter=length>100</parameter></function></tool_call>', 0)
    assistant['reasoning_content'] = 'MODEL_AUTHORED_REASONING_PRESERVED'
    feedback = '{"type":"action_error","error":"original observation"}'
    messages = [{'role': 'user', 'content': 'Original investigation task'}, assistant,
        {'role': 'tool', 'tool_call_id': assistant['tool_calls'][0]['id'], 'name': 'read', 'content': 'Observed code'},
        {'role': 'user', 'content': '<tool_response>\n' + feedback + '\n</tool_response>'},
        {'role': 'user', 'content': '<tool_response>\nNeutral continuation notice\n</tool_response>'}]
    env = Environment()
    def reject(message):
        raise ValueError(message)
    env.globals['raise_exception'] = reject
    render = lambda rows: env.from_string(template.read_text()).render(
        messages=rows, tools=flow.native_tools(), add_generation_prompt=True, enable_thinking=True)
    rendered = render(messages)
    assert 'MODEL_AUTHORED_REASONING_PRESERVED' in rendered
    assert feedback in rendered and 'Original investigation task' in rendered
    assert 'MODEL_AUTHORED_REASONING_PRESERVED' not in render(messages + [{'role': 'user', 'content': 'A genuinely new task'}])


@pytest.fixture
def reasoning_history(tmp_path):
    directory = tmp_path / 'reasoning-parent'
    directory.mkdir()
    tool = ('<tool_call><function=read><parameter=path>method.py</parameter>'
            '<parameter=offset>0</parameter><parameter=length>100</parameter></function></tool_call>')
    raw = 'Exact original reasoning.\n</think>\n' + tool + '<|im_end|>'
    assistant, _ = flow.parse_native_calls(tool, 0)
    history = [{'role': 'user', 'content': 'Original real task'}, assistant,
               {'role': 'tool', 'tool_call_id': assistant['tool_calls'][0]['id'],
                'name': 'read', 'content': 'Original observed evidence'}]
    rejected = '<tool_call>invalid original call'
    feedback = {'type': 'action_error', 'error': 'Original protocol error', 'executed_calls': 0,
                'next_python_working_directory': str(directory / 'workspace')}
    history += [{'role': 'assistant', 'content': rejected},
                {'role': 'user', 'content': json.dumps(feedback)}]
    generations = []
    for turn in range(2):
        path = directory / f'turn-{turn:03d}'
        path.mkdir()
        write_json(path / 'request.json', {'protocol': {'config': {'enable_thinking': True},
                   'messages': history[:1 if turn == 0 else 3]}})
        generation = {'request_sha256': digest(path / 'request.json')}
        if turn == 0:
            (path / 'raw-response.txt').write_text(raw)
            generation.update(raw_sha256=digest(path / 'raw-response.txt'), finish_reason='stop')
        else:
            generation['final_response'] = rejected
        generations.append(generation)
    write_json(directory / 'messages.json', history)
    record = {'generations': generations, 'tool_turns': [{'turn': 0, 'calls': assistant['tool_calls']} ]}
    return types.SimpleNamespace(directory=directory, history=history, record=record, feedback=feedback, raw=raw)


def test_reasoning_restoration_preserves_actions_errors_and_original_query(reasoning_history):
    f = reasoning_history
    before = flow.tree_identity(f.directory)
    restored, changes = flow.restore_history(f.history, [(f.directory, f.record)])
    assert flow.tree_identity(f.directory) == before
    assert len(restored) == len(f.history)
    assert restored[0] == f.history[0]
    assert restored[1] == {**f.history[1], 'reasoning_content': 'Exact original reasoning.\n'}
    assert restored[2:4] == f.history[2:4]  # No rejected call is promoted or executed.
    assert restored[4] == {**f.history[4], 'content': '<tool_response>\n' + f.history[4]['content'] + '\n</tool_response>'}
    assert [c['kind'] for c in changes] == ['reasoning_restore', 'controller_feedback_wrap']
    assert [c['message_index'] for c in changes] == [1, 4]
    assert changes[0]['raw_sha256'] == digest(f.directory / 'turn-000/raw-response.txt')
    again, changes_again = flow.restore_history(restored, [(f.directory, f.record)])
    assert again == restored and changes_again == []


@pytest.mark.parametrize('changed', ['raw', 'reasoning', 'action'])
def test_reasoning_restoration_rejects_unproven_reasoning_or_changed_actions(reasoning_history, changed):
    f = reasoning_history
    history = json.loads(json.dumps(f.history))
    if changed == 'raw': (f.directory / 'turn-000/raw-response.txt').write_text('Changed model text')
    elif changed == 'reasoning': history[1]['reasoning_content'] = 'Host-invented scientific advice'
    else: history[1]['tool_calls'][0]['function']['arguments']['path'] = 'changed.py'
    with pytest.raises(ValueError): flow.restore_history(history, [(f.directory, f.record)])


def test_restore_never_wraps_an_unproven_user_query(reasoning_history):
    f = reasoning_history
    arbitrary = {'role': 'user', 'content': json.dumps(f.feedback)}
    history = f.history + [arbitrary]
    restored, _ = flow.restore_history(history, [(f.directory, f.record)])
    assert restored[-1] == arbitrary


def test_failed_check_is_not_retried_or_replayed(study, monkeypatch):
    evaluation.freeze(study.session, study.cases, study.output)
    calls = []
    def fail(output, name, stage):
        calls.append((stage, name))
        return {'status': 'failed', 'error': 'preserved raw failure'}
    monkeypatch.setattr(evaluation, '_run_checker', fail)
    evaluation.run_checks(study.output)
    evaluation.run_checks(study.output, replay=True)
    assert calls == [('check', name) for name in evaluation.CASE_NAMES]
    with pytest.raises(FileExistsError):
        evaluation.run_checks(study.output)


def test_changed_raw_check_arrays_block_summary(study):
    evaluation.complete(study.session, study.cases, study.output)
    (study.output / 'healthy' / 'check.npz').write_bytes(b'altered')
    with pytest.raises(ValueError, match='raw arrays'):
        evaluation.summarize(study.output)


def test_trusted_worker_passes_only_patch_data_and_records_cpu(study, monkeypatch):
    evaluation.freeze(study.session, study.cases, study.output)
    calls = []
    def check(private, patch, output, *, replay_report):
        calls.append((private, patch, output, replay_report))
        assert str(patch).endswith('.safetensors')
        return {'phase': 'complete'}
    monkeypatch.setattr(case, 'check_patch', check)
    result = evaluation._worker(study.output, 'healthy', 'check')
    assert result['phase'] == 'complete'
    assert calls[0][3] is None
    cost = read_json(study.output / 'healthy' / 'check-worker-cost.json')
    assert cost['peak_rss_bytes'] > 0 and cost['cpu_user_seconds'] >= 0
