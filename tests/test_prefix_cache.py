"""Exact-prefix correctness without importing MLX or executing a target model."""
import ast
from contextlib import nullcontext
import functools
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from quiblet import investigator as gen
from quiblet import prefix_cache as disk


class ArraysCache:
    def __init__(self):
        self.state = [0, None, None]


class KVCache:
    def __init__(self):
        self.state = [0]
    def size(self):
        return self.state[0]


def factory():
    return [ArraysCache(), KVCache()]


def consume(cache, tokens):
    for token in tokens:
        cache[0].state[0] = (cache[0].state[0] * 3 + int(token)) % 101
        cache[1].state[0] += 1


def save(path, cache, metadata):
    Path(path).write_text(json.dumps({'states': [c.state for c in cache], 'metadata': metadata}))


def load(path, return_metadata):
    row = json.loads(Path(path).read_text())
    cache = factory()
    for c, state in zip(cache, row['states']):
        c.state = state
    return cache, row['metadata']


def checkpoint(directory, tokens, expected=None, identity=None, step=3, **kwargs):
    return disk.PrefixCheckpoint(directory, identity or {'model': 'pinned', 'source': 'pinned'}, tokens,
        expected_receipt_sha256=expected, factory=factory, load=load, save=save, prefill_step_size=step, **kwargs)


def prepare_saved(directory, tokens=(1, 2, 3, 4)):
    c = checkpoint(directory, list(tokens))
    consume(c.cache, tokens[:c.target])
    c.progress(c.target, len(tokens))
    assert c.stats['save_status'] == 'saved'
    return c


def test_exact_roundtrip_preserves_recurrent_and_attention_state_before_generation(tmp_path):
    first = prepare_saved(tmp_path / 'cache')
    saved = json.loads((tmp_path / 'cache/cache.json').read_text())
    consume(first.cache, [4, 8, 9])  # Subsequent generation must not alter disk state.
    second = checkpoint(tmp_path / 'cache', [1,2,3,7,9], first.stats['saved_receipt_sha256'])
    assert second.stats['status'] == 'hit' and second.stats['cached_tokens'] == 3
    assert second.remaining_tokens == [7,9]
    assert second.cache[1].size() == 3
    assert disk._layout(second.cache) == saved['layout']
    assert second.cache[0].state != first.cache[0].state
    assert second.stats['read_bytes'] > 0 and first.stats['written_bytes'] > 0
    assert first.stats['bytes_after'] == disk.directory_bytes(tmp_path / 'cache')


@pytest.mark.parametrize('problem', ['model', 'source', 'token', 'short_prompt', 'equal_prompt', 'binary', 'receipt', 'offset', 'layout', 'metadata'])
def test_corrupt_mismatched_or_nonprefix_checkpoints_fall_back_cold(tmp_path, problem):
    first = prepare_saved(tmp_path / 'cache')
    tokens, identity = [1,2,3,8], {'model':'pinned','source':'pinned'}
    expected = first.stats['saved_receipt_sha256']
    if problem in ('model','source'): identity[problem] = 'changed'
    elif problem == 'token': tokens = [1,2,9,8]
    elif problem == 'short_prompt': tokens = [1,2]
    elif problem == 'equal_prompt': tokens = [1,2,3]
    elif problem == 'binary': (tmp_path/'cache/cache.safetensors').write_bytes(b'corrupt')
    elif problem == 'receipt': (tmp_path/'cache/cache.json').write_text('{}')
    else:
        data = tmp_path/'cache/cache.safetensors'; row=json.loads(data.read_text())
        receipt = tmp_path/'cache/cache.json'; meta=json.loads(receipt.read_text())
        if problem == 'offset': row['states'][1][0] = 999
        elif problem == 'metadata': row['metadata']['tokens_sha256'] = 'changed'
        else: meta['layout'][0]['state'] = ['wrong']
        data.write_text(json.dumps(row)); meta.update(sha256=disk.sha(data),bytes=data.stat().st_size)
        receipt.write_text(json.dumps(meta)); expected=disk.sha(receipt)
    second = checkpoint(tmp_path/'cache',tokens,expected,identity=identity)
    assert second.stats['status'] == 'miss' and second.stats['cached_tokens'] == 0
    assert second.cache[1].size() == 0 and second.remaining_tokens == tokens
    assert second.stats['reason']


def test_unproven_stale_cache_is_not_used(tmp_path):
    prepare_saved(tmp_path/'cache')
    second=checkpoint(tmp_path/'cache',[1,2,3,4])
    assert second.stats['status']=='miss' and second.stats['reason']=='no_previous_checkpoint'


def test_cache_change_during_deserialization_is_rejected(tmp_path):
    first=prepare_saved(tmp_path/'cache')
    second=checkpoint(tmp_path/'other',[1,2,3,4])
    second.directory=tmp_path/'cache'
    def racing_load(path,return_metadata):
        value=load(path,return_metadata)
        Path(path).write_bytes(b'replaced while loading')
        return value
    second.load=racing_load
    second._restore(first.stats['saved_receipt_sha256'])
    assert second.stats['status']=='miss' and second.cache[1].size()==0
    assert 'changed while loading' in second.stats['reason']


def test_last_prefill_callback_never_overwrites_checkpoint_after_sampling(tmp_path):
    first=prepare_saved(tmp_path/'cache')
    sha=disk.sha(tmp_path/'cache/cache.safetensors')
    consume(first.cache,[4,8])
    first.progress(4,4)
    assert disk.sha(tmp_path/'cache/cache.safetensors')==sha


def test_initial_callback_retains_warm_one_token_suffix_without_sampling(tmp_path):
    first=prepare_saved(tmp_path/'cache')
    second=checkpoint(tmp_path/'cache',[1,2,3,9],first.stats['saved_receipt_sha256'])
    assert second.remaining_tokens==[9]
    second.progress(0,1)
    assert second.stats['save_status']=='retained' and second.cache[1].size()==3
    assert second.stats['written_bytes']==0
    assert second.stats['saved_receipt_sha256']==first.stats['saved_receipt_sha256']


def test_save_failure_is_accounted_and_does_not_corrupt_generation_state(tmp_path):
    first=checkpoint(tmp_path/'cache',[1,2,3,4])
    consume(first.cache,[1,2,3])
    def fail(path,cache,metadata):
        Path(path).write_bytes(b'partial')
        raise OSError('disk full')
    first.save=fail
    first.progress(3,4)
    assert first.stats['save_status']=='error' and 'disk full' in first.stats['save_error']
    assert first.stats['save_seconds']>=0 and first.stats['bytes_after']==len(b'partial')
    assert first.cache[1].size()==3


def test_interruption_between_atomic_replacements_is_a_cold_miss(tmp_path,monkeypatch):
    first=prepare_saved(tmp_path/'cache')
    second=checkpoint(tmp_path/'cache',[1,2,3,4,5,6,7],first.stats['saved_receipt_sha256'])
    consume(second.cache,[4,5,6])
    replace=disk.os.replace
    def interrupt(source,destination):
        if Path(destination).name=='cache.json': raise OSError('interrupted manifest commit')
        return replace(source,destination)
    monkeypatch.setattr(disk.os,'replace',interrupt)
    second.progress(3,4)
    third=checkpoint(tmp_path/'cache',[1,2,3,4,5,6,7],first.stats['saved_receipt_sha256'])
    assert third.stats['status']=='miss' and 'tensor file changed' in third.stats['reason']


def _installed_generate_step():
    root=Path(os.environ.get('QUIBLET_REFERENCE_ROOT','/Users/joel/Desktop/quiblet'))
    paths=list((root/'.venv-mlx/lib').glob('python*/site-packages/mlx_lm/generate.py'))
    if not paths: pytest.skip('Installed MLX source is unavailable')
    parsed=ast.parse(paths[0].read_text())
    function=next(n for n in parsed.body if isinstance(n,ast.FunctionDef) and n.name=='generate_step')
    future=ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)
    code=ast.fix_missing_locations(ast.Module(body=[future,function],type_ignores=[]))
    mx=SimpleNamespace(stream=lambda _:nullcontext(),concat=np.concatenate,eval=lambda *a:None,
        async_eval=lambda *a:None,clear_cache=lambda:None,
        logsumexp=lambda x,axis=None,keepdims=False:np.log(np.exp(x).sum(axis=axis,keepdims=keepdims)))
    namespace={'mx':mx,'functools':functools,'generation_stream':None,'DEFAULT_QUANTIZED_KV_START':5000,
        'maybe_quantize_kv_cache':lambda *a,**kw:None,'make_prompt_cache':lambda *a,**kw:factory()}
    exec(compile(code,str(paths[0]),'exec'),namespace)
    return namespace['generate_step']


@pytest.mark.parametrize('prompt', [[1,4,2,8,3,9,4,2,6], [1,4,2,8,3,9,4], [1,4]])
def test_installed_prefill_callback_and_sampler_are_equivalent_cold_warm(tmp_path,prompt):
    generate_step=_installed_generate_step()
    def run(expected):
        saved_at=[]; sampled=[]; schedule=[]; rng=np.random.default_rng(19)
        c=checkpoint(tmp_path/'cache',prompt,expected)
        original_save=c.save
        def capture(*args,**kw):
            saved_at.append((len(sampled),c.cache[1].size()))
            return original_save(*args,**kw)
        c.save=capture
        def model(inputs,cache):
            schedule.append((cache[1].size(), inputs.shape[1]))
            consume(cache,inputs.reshape(-1))
            logits=np.cos(np.arange(17)+cache[0].state[0])
            return np.tile(logits,(1,inputs.shape[1],1))
        def sampler(logprobs):
            token=int(rng.choice(17,p=np.exp(logprobs[0])))
            sampled.append(token)
            return np.array([token])
        processor=gen.make_generated_presence_penalty(1.5,len(c.remaining_tokens))
        outputs=list(generate_step(np.array(c.remaining_tokens),model,prompt_cache=c.cache,
            max_tokens=4,prefill_step_size=3,prompt_progress_callback=c.progress,
            sampler=sampler,logits_processors=[processor]))
        return c,outputs,sampled,saved_at,rng.bit_generator.state,schedule
    cold=run(None); warm=run(cold[0].stats.get('saved_receipt_sha256'))
    target=((len(prompt)-1)//3)*3
    assert warm[0].stats['cached_tokens']==target
    assert warm[0].remaining_tokens==prompt[target:]
    assert cold[2]==warm[2] and cold[4]==warm[4]  # Same draws and RNG state.
    assert cold[3]==([(0,target)] if target else [])
    assert warm[3]==[]  # Retains existing aligned checkpoint without another write.
    assert warm[5]==[row for row in cold[5] if row[0]>=target]
    assert [x[0] for x in cold[1]]==[x[0] for x in warm[1]]
    for (_,a),(_,b) in zip(cold[1],warm[1]): np.testing.assert_array_equal(a,b)
    # Native allowance always depends on full prompt, even when stream sees1token.
    assert gen.generation_allowance({'generation_policy':'native_context'},{'max_position_embeddings':100},len(prompt))==(100-len(prompt),100)


def test_changed_step_or_unaligned_checkpoint_cannot_be_reused(tmp_path):
    old=prepare_saved(tmp_path/'cache')
    changed=checkpoint(tmp_path/'cache',[1,2,3,4,5],old.stats['saved_receipt_sha256'],step=2)
    assert changed.stats['status']=='miss'
    receipt=tmp_path/'cache/cache.json';meta=json.loads(receipt.read_text())
    meta['tokens']=[1,2];meta['tokens_sha256']=disk.fingerprint(meta['tokens']);receipt.write_text(json.dumps(meta))
    changed=checkpoint(tmp_path/'cache',[1,2,3,4],disk.sha(receipt))
    assert changed.stats['status']=='miss' and 'aligned' in changed.stats['reason']


def test_longer_prompt_warm_prefill_matches_absolute_cold_chunk_schedule(tmp_path):
    generate_step=_installed_generate_step()
    old=prepare_saved(tmp_path/'cache',tokens=[1,4,2,8])  # exact cachedprefix3
    prompt=[1,4,2,9,3,8,4,2,6,7,5]
    warm=checkpoint(tmp_path/'cache',prompt,old.stats['saved_receipt_sha256'])
    cold=checkpoint(tmp_path/'cold',prompt)
    def run(c):
        schedule=[];draws=[];rng=np.random.default_rng(13)
        def model(inputs,cache):
            schedule.append((cache[1].size(),inputs.shape[1]))
            consume(cache,inputs.reshape(-1))
            return np.tile(np.cos(np.arange(17)+cache[0].state[0]),(1,inputs.shape[1],1))
        def sampler(logprobs):
            token=int(rng.choice(17,p=np.exp(logprobs[0])));draws.append(token)
            return np.array([token])
        results=list(generate_step(np.array(c.remaining_tokens),model,prompt_cache=c.cache,max_tokens=4,
            prefill_step_size=3,prompt_progress_callback=c.progress,sampler=sampler,
            logits_processors=[gen.make_generated_presence_penalty(1.5,len(c.remaining_tokens))]))
        return schedule,draws,results,rng.bit_generator.state
    a,b=run(cold),run(warm)
    assert b[0]==[row for row in a[0] if row[0]>=3]
    assert a[1]==b[1] and a[3]==b[3]
    assert warm.stats['saved_tokens']==9 and warm.stats['save_status']=='saved'
    for (_,x),(_,y) in zip(a[2],b[2]): np.testing.assert_array_equal(x,y)


def test_cached_host_generation_records_post_worker_accounting_failure(tmp_path,monkeypatch):
    model=tmp_path/'model';model.mkdir();manifest={'repository':'fixture','revision':'pinned','files':[]}
    gen.write(model/'quiblet-manifest.json',manifest)
    monkeypatch.setattr(gen,'verify_model',lambda *a:manifest)
    config=tmp_path/'config.json'
    gen.write(config,{'prefix_cache':True,'action_protocol':'qwen3_coder','response_mode':'workspace',
        'generation_policy':'native_context','enable_thinking':True,'seeds':[1],'models':{'qwen':manifest},
        'process_rss_limit_bytes':None,'seconds_per_generation':None})
    protocol=tmp_path/'protocol.json'
    gen.prepare_messages(config,[{'role':'user','content':'task'}],protocol,tools=[{'type':'function','function':{'name':'test'}}])
    output=tmp_path/'generation';cache=tmp_path/'cache';cache.mkdir();(cache/'invalid-subdirectory').mkdir()
    def popen(*a,**kw):
        gen.write(output/'generation.json',{'status':'error','error':'invalid cache directory'})
        (output/'tokens.jsonl').write_text('{"token":5}\n')
        return SimpleNamespace(pid=123,returncode=0,poll=lambda:0,wait=lambda:0)
    monkeypatch.setattr(gen.subprocess,'Popen',popen)
    result=gen.generate(protocol,model,'qwen',1,output,'/not/executed',prefix_cache_directory=cache)
    assert result['status']=='error' and result['recorded_generation_tokens']==1
    assert result['total_seconds']>=0 and result['prefix_cache']['accounting_error']
    assert gen.read(output/'generation.json')==result


def test_direct_cached_generation_uses_durable_parent_and_failed_save_is_cold(tmp_path,monkeypatch):
    model=tmp_path/'model';model.mkdir();manifest={'repository':'fixture','revision':'pinned','files':[]}
    gen.write(model/'quiblet-manifest.json',manifest)
    monkeypatch.setattr(gen,'verify_model',lambda *a:manifest)
    config=tmp_path/'config.json'
    gen.write(config,{'prefix_cache':True,'action_protocol':'qwen3_coder','response_mode':'workspace',
        'generation_policy':'native_context','enable_thinking':True,'seeds':[1],'models':{'qwen':manifest},
        'process_rss_limit_bytes':None,'seconds_per_generation':None})
    protocol=tmp_path/'protocol.json'
    gen.prepare_messages(config,[{'role':'user','content':'task'}],protocol,tools=[{'type':'function','function':{'name':'test'}}])
    previous=tmp_path/'previous';previous.mkdir();cache=tmp_path/'cache';cache.mkdir()
    gen.write(previous/'request.json',{'prefix_cache':{'directory':str(cache)}})
    gen.write(previous/'generation.json',{'request_sha256':gen.sha(previous/'request.json'),
        'prefix_cache':{'save_status':'error','save_error':'disk full'}})
    output=tmp_path/'new'
    def popen(*a,**kw):
        request=gen.read(output/'request.json')
        assert request['prefix_cache']['expected_receipt_sha256'] is None
        assert request['prefix_cache']['parent_checkpoint_status']=='not_saved_cold_fallback'
        assert request['prefix_cache']['parent_generation']=={'path':str(previous/'generation.json'),
            'sha256':gen.sha(previous/'generation.json')}
        gen.write(output/'generation.json',{'status':'response_ready','prefix_cache':{'status':'miss','save_status':'not_started'}})
        return SimpleNamespace(pid=123,returncode=0,poll=lambda:0,wait=lambda:0)
    monkeypatch.setattr(gen.subprocess,'Popen',popen)
    result=gen.generate(protocol,model,'qwen',1,output,'/not/executed',prefix_cache_directory=cache,prefix_cache_parent=previous/'generation.json')
    assert result['status']=='response_ready'
    (previous/'request.json').write_text('{}')
    with pytest.raises(ValueError,match='Prior generation request changed'):
        gen.generate(protocol,model,'qwen',1,tmp_path/'tampered','/not/executed',prefix_cache_directory=cache,prefix_cache_parent=previous/'generation.json')


@pytest.mark.parametrize('changed', ['disabled', 'gemma', 'text', 'program'])
def test_caching_cannot_silently_enable_on_historical_modes(tmp_path,changed):
    config={'prefix_cache':True,'action_protocol':'qwen3_coder','response_mode':'workspace','generation_policy':'native_context'}
    kind='qwen'
    if changed=='disabled': config.pop('prefix_cache')
    elif changed=='gemma': kind='gemma'
    elif changed=='text': config['action_protocol']='text'
    elif changed=='program': config['response_mode']='program'
    protocol=tmp_path/'protocol.json';gen.write(protocol,{'config':config})
    with pytest.raises(ValueError):
        gen.generate(protocol,tmp_path/'no-model',kind,1,tmp_path/'output','/not/executed',prefix_cache_directory=tmp_path/'cache')


def test_workspace_controller_keeps_cache_outside_policy_and_uses_saved_parent(tmp_path,monkeypatch):
    from quiblet import research_investigator as flow
    case=tmp_path/'case';(case/'bundle').mkdir(parents=True)
    (case/'bundle/lab.py').write_text('public')
    gen.write(case/'private.json',{})
    config=tmp_path/'config.json';gen.write(config,{'prefix_cache':True,'action_protocol':'qwen3_coder',
        'response_mode':'workspace','generation_policy':'native_context','enable_thinking':True})
    output=tmp_path/'session'; calls=[]
    def generate(protocol,model,kind,seed,directory,interpreter,**kwargs):
        calls.append(kwargs)
        assert kwargs['prefix_cache_directory']==output/'prefix-cache'
        assert not kwargs['prefix_cache_directory'].is_relative_to(output/'workspace')
        assert kwargs['prefix_cache_parent']==(None if len(calls)==1 else output/'turn-000/generation.json')
        if len(calls)==1:
            final='<tool_call><function=read><parameter=path>'+str(case/'bundle/lab.py')+'</parameter><parameter=offset>0</parameter><parameter=length>10</parameter></function></tool_call>'
        else:
            final='<tool_call><function=stop><parameter=reason>done</parameter></function></tool_call>'
        directory.mkdir()
        result={'status':'response_ready','finish_reason':'stop','final_response':final,
                'prefix_cache':{'save_status':'saved','saved_receipt_sha256':'fixture'}}
        gen.write(directory/'generation.json',result)
        return result
    monkeypatch.setattr(gen,'generate',generate)
    monkeypatch.setitem(sys.modules,'quiblet.research_workspace',SimpleNamespace(execute=lambda *a,**kw:None))
    result=flow.run_session(config,tmp_path/'model',case,output)
    assert result['termination']=='model_stop' and len(calls)==2
    messages=gen.read(output/'messages.json')
    assert str(output/'prefix-cache') not in json.dumps(messages)
