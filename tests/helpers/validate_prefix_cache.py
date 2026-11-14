"""Finite cold/warm correctness and cost validation; never a capability trial.

Run only after other inference has finished. Each arm reloads the pinned model in
a fresh process and emits16 diagnostic tokens (including any EOS), recording the
17th lookahead draw performed by installed generate_step. No target/check data.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import zipfile


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from quiblet import investigator as gen
from quiblet import prefix_cache as disk


def usage():
    own=resource.getrusage(resource.RUSAGE_SELF)
    return {'user_seconds':own.ru_utime,'system_seconds':own.ru_stime,
            'peak_process_rss_bytes':own.ru_maxrss*(1 if sys.platform=='darwin' else 1024)}


def check_sources(expected):
    if any(gen.sha(path)!=checksum for path,checksum in expected.items()):
        raise ValueError('Frozen validation source/configuration/token input changed')


def worker(request_path):
    started=time.monotonic(); before=usage(); request=gen.read(request_path)
    output=Path(request_path).parent
    record={'phase':'starting','request_sha256':gen.sha(request_path), 'mode':request['mode'],
            'interpretation':'16-token numerical diagnostic, not an investigator outcome'}
    gen.write(output/'result.json',record)
    try:
        check_sources(request['frozen_files'])
        import importlib.metadata
        import numpy as np
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.generate import generate_step
        from mlx_lm.models import cache as cache_api
        from mlx_lm.sample_utils import make_sampler
        config=gen.read(request['config']);model_dir=Path(request['model'])
        manifest=gen.verify_model(model_dir,config['models']['qwen'])
        tokens=gen.read(request['prompt_tokens']);disk._tokens(tokens)
        allowance,context=gen.generation_allowance(config,gen.read(model_dir/'config.json'),len(tokens))
        if allowance<16: raise ValueError('Native context has insufficient diagnostic continuation space')
        gen.write(output/'prompt-tokens.json',tokens)
        record.update(phase='loading_model',full_prompt_tokens=len(tokens),native_context=context,
                      model_manifest_sha256=gen.sha(model_dir/'quiblet-manifest.json'))
        device=mx.device_info();record['device_info']=device
        memory_limit=config['mlx_memory_limit_bytes']
        if memory_limit=='device_recommended':memory_limit=device['max_recommended_working_set_size']
        mx.set_memory_limit(memory_limit);mx.set_cache_limit(config['mlx_cache_limit_bytes'])
        mx.random.seed(request['seed'])  # Same location relative to load as production.
        gen.write(output/'result.json',record)
        load_start=time.monotonic();model,tokenizer=load(str(model_dir),trust_remote_code=False)
        record['model_load_seconds']=time.monotonic()-load_start
        record['environment']={name:importlib.metadata.version(name) for name in ('mlx','mlx-metal','mlx-lm','numpy','transformers','tokenizers')}
        library=Path(cache_api.__file__).resolve().parents[1]
        identity={'version':2,'model_manifest_sha256':record['model_manifest_sha256'],
            'model_artifacts_sha256':disk.fingerprint(manifest),'config_sha256':gen.sha(request['config']),
            'sources_sha256':disk.fingerprint(request['source_files']),
            'mlx_lm_sources_sha256':disk.fingerprint({str(p.relative_to(library)):gen.sha(p) for p in sorted(library.rglob('*.py'))}),
            'environment':record['environment'],'device':device,'seed':request['seed']}
        cache=cache_api.make_prompt_cache(model); remaining=tokens; checkpoint=None
        if request['mode']!='cold':
            record['cache']={}
            checkpoint=disk.PrefixCheckpoint(Path(request['cache_directory']),identity,tokens,
                expected_receipt_sha256=request.get('expected_receipt_sha256'),
                prefill_step_size=config['prefill_step_size'],factory=lambda:cache_api.make_prompt_cache(model),
                load=cache_api.load_prompt_cache,save=cache_api.save_prompt_cache,
                stats=record['cache'],report=lambda:gen.write(output/'result.json',record))
            cache=checkpoint.cache;remaining=checkpoint.remaining_tokens
            if request['mode']=='warm' and checkpoint.stats['status']!='hit':
                raise ValueError('Warm validation did not obtain an exact cache hit')
        record['uncached_prompt_tokens']=len(remaining)
        record['forward_trace']=[];record['sampled_tokens']=[];record['emitted_tokens']=[]
        raw_logits=None;first_logprobs=None
        sampler=make_sampler(**config['models']['qwen']['sampling'])
        def sampling(logprobs):
            nonlocal first_logprobs
            if first_logprobs is None:
                mx.eval(logprobs);first_logprobs=np.array(logprobs.astype(mx.float32))
            token=sampler(logprobs);mx.eval(token)
            record['sampled_tokens'].append(int(token.item()))
            return token
        def offset():
            values=[c.size() for c in cache if type(c).__name__=='KVCache']
            if not values or len(set(values))!=1:raise ValueError('Inconsistent attention cache offsets')
            return values[0]
        def measured_model(inputs,cache):
            nonlocal raw_logits
            start=offset();count=int(inputs.shape[1])
            value=model(inputs,cache=cache)
            record['forward_trace'].append({'offset':start,'tokens':count})
            if offset()==len(tokens):
                if raw_logits is not None:raise ValueError('Duplicate first next-token logits')
                first=value[:,-1,:];mx.eval(first);raw_logits=np.array(first.astype(mx.float32))
            return value
        processors=[]
        generation_config_path=model_dir/'generation_config.json'
        generation_config=gen.read(generation_config_path) if generation_config_path.exists() else {}
        suppressed=generation_config.get('suppress_tokens',[])
        if suppressed:
            def suppress(_tokens,logits):return logits.at[...,mx.array(suppressed)].add(float('-inf'))
            processors.append(suppress)
        penalty=config['models']['qwen'].get('presence_penalty',0)
        if penalty:processors.append(gen.make_generated_presence_penalty(penalty,len(remaining)))
        mx.eval(mx.random.state)
        record['rng_before']=[np.array(x).tolist() for x in mx.random.state]
        record.update(phase='generating',prefill_step_size=config['prefill_step_size'])
        gen.write(output/'result.json',record)
        generate_start=time.monotonic()
        steps=generate_step(mx.array(remaining),measured_model,prompt_cache=cache,max_tokens=16,
            prefill_step_size=config['prefill_step_size'],sampler=sampling,logits_processors=processors or None,
            prompt_progress_callback=checkpoint.progress if checkpoint else None)
        with (output/'tokens.jsonl').open('w',buffering=1) as stream:
            for token,_ in steps:
                record['emitted_tokens'].append(int(token))
                stream.write(json.dumps({'token':int(token),'seconds':time.monotonic()-generate_start})+'\n')
        record['generation_seconds_inclusive']=time.monotonic()-generate_start
        mx.eval(mx.random.state);record['rng_after']=[np.array(x).tolist() for x in mx.random.state]
        if raw_logits is None or first_logprobs is None or len(record['emitted_tokens'])!=16 or len(record['sampled_tokens'])!=17:
            raise ValueError('Incomplete numerical diagnostic')
        if not np.isfinite(raw_logits).all():raise ValueError('Nonfinite raw next-token logits')
        np.savez(output/'first-distributions.npz',raw_logits=raw_logits,logprobs=first_logprobs)
        record['distributions_sha256']=gen.sha(output/'first-distributions.npz')
        record['mlx_peak_bytes']=mx.get_peak_memory()
        record['investigator_forward_calls']=len(record['forward_trace'])
        record['investigator_forward_tokens']=sum(r['tokens'] for r in record['forward_trace'])
        record['sample_draw_count']=len(record['sampled_tokens'])
        check_sources(request['frozen_files'])
        if gen.sha(model_dir/'quiblet-manifest.json')!=record['model_manifest_sha256']:
            raise ValueError('Model manifest changed')
        record['phase']='complete'
    except BaseException as error:
        record.update(phase='failed',error=type(error).__name__+': '+str(error))
        raise
    finally:
        after=usage()
        record.update(wall_seconds=time.monotonic()-started,cpu_user_seconds=after['user_seconds']-before['user_seconds'],
            cpu_system_seconds=after['system_seconds']-before['system_seconds'],peak_process_rss_bytes=after['peak_process_rss_bytes'])
        gen.write(output/'result.json',record)


def comparison(cold_dir,warm_dir,atol,rtol):
    import numpy as np
    cold,warm=gen.read(cold_dir/'result.json'),gen.read(warm_dir/'result.json')
    if cold['phase']!='complete' or warm['phase']!='complete':raise ValueError('Incomplete validation arm')
    if any(cold[key]!=warm[key] for key in ('full_prompt_tokens','model_manifest_sha256','environment','prefill_step_size')):
        raise ValueError('Comparison model/prompt/environment identities differ')
    if any(len(r['sampled_tokens'])!=17 or len(r['emitted_tokens'])!=16 for r in (cold,warm)):
        raise ValueError('Unexpected diagnostic token or sampler count')
    for directory,record in ((cold_dir,cold),(warm_dir,warm)):
        if gen.sha(directory/'first-distributions.npz')!=record['distributions_sha256']:
            raise ValueError('Numerical arrays changed')
    result={}
    with np.load(cold_dir/'first-distributions.npz',allow_pickle=False) as a, np.load(warm_dir/'first-distributions.npz',allow_pickle=False) as b:
        for key in ('raw_logits','logprobs'):
            x,y=a[key].astype(float),b[key].astype(float)
            if x.shape!=y.shape or x.ndim!=2 or x.shape[0]!=1 or x.shape[1]<2:
                raise ValueError('Unexpected numerical distribution shapes')
            finite=np.isfinite(x)&np.isfinite(y)
            delta=np.abs(x[finite]-y[finite])
            result[key]={'exact':bool(np.array_equal(x,y)), 'allclose':bool(np.allclose(x,y,atol=atol,rtol=rtol)),
                'nonfinite_pattern_equal':bool(np.array_equal(np.isfinite(x),np.isfinite(y))),
                'max_absolute_difference':float(delta.max(initial=0)), 'mean_absolute_difference':float(delta.mean()) if delta.size else None,
                'argmax_equal':bool(np.array_equal(x.argmax(axis=-1),y.argmax(axis=-1)))}
    reused=warm.get('cache',{}).get('cached_tokens',0)
    result.update(emitted_tokens_exact=cold['emitted_tokens']==warm['emitted_tokens'],
        all_sampler_draws_exact=cold['sampled_tokens']==warm['sampled_tokens'],
        rng_before_exact=cold['rng_before']==warm['rng_before'],rng_after_exact=cold['rng_after']==warm['rng_after'],
        remaining_forward_schedule_exact=warm['forward_trace']==[r for r in cold['forward_trace'] if r['offset']>=reused],
        cold_wall_seconds=cold['wall_seconds'],warm_wall_seconds=warm['wall_seconds'],cached_tokens=reused)
    result['passes']=all(result[k] for k in ('emitted_tokens_exact','all_sampler_draws_exact','rng_before_exact','rng_after_exact','remaining_forward_schedule_exact')) and all(result[k]['allclose'] for k in ('raw_logits','logprobs'))
    return result


def run(args):
    started=time.monotonic();output=Path(args.output).resolve();output.mkdir(parents=True,exist_ok=False)
    source={str(p):gen.sha(p) for p in sorted((ROOT/'quiblet').glob('*.py'))}
    source[str(Path(__file__).resolve())]=gen.sha(__file__)
    frozen={**source, **{str(Path(p).resolve()):gen.sha(p) for p in (args.config,args.prompt_tokens,args.extended_prompt_tokens,
        Path(args.model)/'quiblet-manifest.json')}}
    first,extended=gen.read(args.prompt_tokens),gen.read(args.extended_prompt_tokens)
    config=gen.read(args.config);step=config['prefill_step_size'];prefix=((len(first)-1)//step)*step
    if config.get('prefix_cache') is not True or prefix<=0 or len(extended)<=len(first) or extended[:prefix]!=first[:prefix]:
        raise ValueError('Need enabled cache and a longer exact-prefix prompt with at least one full chunk')
    with zipfile.ZipFile(output/'source.zip','w',compression=zipfile.ZIP_DEFLATED) as archive:
        for i,path in enumerate(frozen):archive.write(path,f'{i:03d}-{Path(path).name}')
    record={'phase':'running','source_archive_sha256':gen.sha(output/'source.zip'),'frozen_files':frozen,
        'atol':args.atol,'rtol':args.rtol,'arms':{},'comparisons':{},
        'interpretation':'Finite numerical/performance validation only; no inference-capability result. Full per-arm worker wall includes model verification/loading and cache I/O. Prior cache build is additional work, never free.'}
    gen.write(output/'validation.json',record)
    jobs=[('cold','cold',args.prompt_tokens,None),('build','build',args.prompt_tokens,None),
          ('warm','warm',args.prompt_tokens,'build'),('extended-cold','cold',args.extended_prompt_tokens,None),
          ('extended-warm','warm',args.extended_prompt_tokens,'warm')]
    try:
        for name,mode,prompt,parent in jobs:
            directory=output/name;directory.mkdir()
            expected=gen.read(output/parent/'result.json')['cache']['saved_receipt_sha256'] if parent else None
            request={'mode':mode,'config':str(Path(args.config).resolve()),'model':str(Path(args.model).resolve()),
                'prompt_tokens':str(Path(prompt).resolve()),'seed':args.seed,'cache_directory':str(output/'cache'),
                'expected_receipt_sha256':expected,'source_files':source,'frozen_files':frozen}
            gen.write(directory/'request.json',request)
            env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
            arm_start=time.monotonic()
            with (directory/'worker.log').open('w') as log:
                completed=subprocess.run([str(Path(args.interpreter).absolute()),str(Path(__file__).resolve()),
                    '_worker',str(directory/'request.json')],stdout=log,stderr=subprocess.STDOUT,cwd=ROOT,env=env)
            record['arms'][name]={'returncode':completed.returncode,'parent_wall_seconds':time.monotonic()-arm_start,
                'result':str(directory/'result.json'),'result_sha256':gen.sha(directory/'result.json') if (directory/'result.json').exists() else None}
            gen.write(output/'validation.json',record)
            if completed.returncode:raise RuntimeError('Validation arm failed: '+name)
        for name,a,b in [('cache_build','cold','build'),('same_prompt','cold','warm'),('longer_prompt','extended-cold','extended-warm')]:
            record['comparisons'][name]=comparison(output/a,output/b,args.atol,args.rtol)
        record['passes']=all(c['passes'] for c in record['comparisons'].values())
        record['phase']='complete'
    except BaseException as error:
        record.update(phase='failed',error=type(error).__name__+': '+str(error));raise
    finally:
        record['total_validation_wall_seconds']=time.monotonic()-started
        record['sum_arm_wall_seconds']=sum(r['parent_wall_seconds'] for r in record['arms'].values())
        record['cache_storage_bytes']=disk.directory_bytes(output/'cache')
        gen.write(output/'validation.json',record)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    worker_parser=sub.add_parser('_worker');worker_parser.add_argument('request')
    run_parser=sub.add_parser('run')
    for field in ('config','model','prompt-tokens','extended-prompt-tokens','output','interpreter'):
        run_parser.add_argument('--'+field,required=True)
    run_parser.add_argument('--seed',type=int,default=1)
    run_parser.add_argument('--atol',type=float,default=1e-5)
    run_parser.add_argument('--rtol',type=float,default=1e-5)
    args=parser.parse_args()
    if args.command=='_worker':worker(args.request)
    else:run(args)


if __name__=='__main__':main()
