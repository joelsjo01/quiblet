"""The standalone validator must distinguish numerical agreement from identity."""
import importlib.util
import json
import sys
from types import ModuleType, SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

from quiblet import investigator as gen


def _load_validator():
    path = Path(__file__).parent / 'helpers/validate_prefix_cache.py'
    spec = importlib.util.spec_from_file_location('cache_validation', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def validation(tmp_path):
    module = _load_validator()
    cold,warm=tmp_path/'cold',tmp_path/'warm'
    base={'phase':'complete','full_prompt_tokens':8,'model_manifest_sha256':'model','environment':{'mlx':'fixture'},
          'prefill_step_size':3,'sampled_tokens':list(range(17)),'emitted_tokens':list(range(16)),
          'rng_before':[1],'rng_after':[2],'wall_seconds':1}
    for directory in (cold,warm):
        directory.mkdir()
        np.savez(directory/'first-distributions.npz',raw_logits=np.array([[1.,2.,3.]]),
                 logprobs=np.array([[-np.inf,-2.,-1.]]))
        data={**base,'distributions_sha256':gen.sha(directory/'first-distributions.npz')}
        data['forward_trace']=[{'offset':0,'tokens':3},{'offset':3,'tokens':3},{'offset':6,'tokens':1},{'offset':7,'tokens':1}]
        if directory==warm:
            data['cache']={'cached_tokens':3};data['forward_trace']=data['forward_trace'][1:]
        gen.write(directory/'result.json',data)
    return module,cold,warm


def test_validator_accepts_same_distribution_and_exact_remaining_schedule(validation):
    module,cold,warm=validation
    result=module.comparison(cold,warm,1e-5,1e-5)
    assert result['passes'] and result['raw_logits']['exact'] and result['logprobs']['exact']


@pytest.mark.parametrize('changed',['model_manifest_sha256','environment','full_prompt_tokens','sampled_tokens'])
def test_validator_rejects_changed_context_model_or_draw_count(validation,changed):
    module,cold,warm=validation;data=gen.read(warm/'result.json')
    data[changed]=data[changed][:-1] if changed=='sampled_tokens' else 'changed'
    gen.write(warm/'result.json',data)
    with pytest.raises(ValueError):module.comparison(cold,warm,1e-5,1e-5)


def test_validator_does_not_call_allclose_bitwise_identity(validation):
    module,cold,warm=validation
    np.savez(warm/'first-distributions.npz',raw_logits=np.array([[1.+1e-7,2.,3.]]),logprobs=np.array([[-np.inf,-2.,-1.]]))
    data=gen.read(warm/'result.json');data['distributions_sha256']=gen.sha(warm/'first-distributions.npz')
    gen.write(warm/'result.json',data)
    result=module.comparison(cold,warm,1e-5,1e-5)
    assert result['passes'] and result['raw_logits']['allclose'] and not result['raw_logits']['exact']


def test_validator_counts_a_different_lookahead_draw_as_a_failure(validation):
    module,cold,warm=validation;data=gen.read(warm/'result.json');data['sampled_tokens'][-1]=999
    gen.write(warm/'result.json',data)
    result=module.comparison(cold,warm,1e-5,1e-5)
    assert result['emitted_tokens_exact'] and not result['all_sampler_draws_exact'] and not result['passes']


class ReachedGeneration(Exception):
    """Stop after the actual setup path reaches its first generation call."""


@pytest.mark.parametrize('generation_config', [None, {'suppress_tokens': [3, 7]}, 'malformed'])
def test_optional_generation_config_reaches_generation_and_preserves_suppression(tmp_path, monkeypatch, generation_config):
    validator = _load_validator()
    model = tmp_path / 'model'; model.mkdir()
    validator.gen.write(model / 'config.json', {'max_position_embeddings': 100})
    validator.gen.write(model / 'quiblet-manifest.json', {'fixture': 'pinned'})
    if generation_config == 'malformed':
        (model / 'generation_config.json').write_text('{invalid json')
    elif generation_config is not None:
        validator.gen.write(model / 'generation_config.json', generation_config)
    config = tmp_path / 'config.json'
    validator.gen.write(config, {'generation_policy': 'native_context', 'prefill_step_size': 512,
        'mlx_memory_limit_bytes': 'device_recommended', 'mlx_cache_limit_bytes': 100,
        'models': {'qwen': {'sampling': {'temp': 1.0}}}})
    tokens = tmp_path / 'prompt.json'; validator.gen.write(tokens, [1, 2, 3])
    output = tmp_path / 'arm'; output.mkdir()
    request = output / 'request.json'
    validator.gen.write(request, {'mode': 'cold', 'config': str(config), 'model': str(model),
        'prompt_tokens': str(tokens), 'seed': 1, 'source_files': {}, 'frozen_files': {}})

    # Stub only the external inference libraries. The validator's worker,
    # filesystem/config handling, generation arguments and failure receipt run.
    mx = ModuleType('mlx.core')
    mx.device_info = lambda: {'max_recommended_working_set_size': 100}
    mx.set_memory_limit = mx.set_cache_limit = lambda *_: None
    mx.random = SimpleNamespace(seed=lambda *_: None, state=[np.array([1, 2])])
    mx.eval = lambda *_: None
    mx.array = np.array
    mlx = ModuleType('mlx'); mlx.core = mx
    lm = ModuleType('mlx_lm'); lm.load = lambda *_args, **_kwargs: (object(), object())
    models = ModuleType('mlx_lm.models')
    cache = ModuleType('mlx_lm.models.cache')
    cache.__file__ = str(tmp_path / 'mlx_lm/models/cache.py')
    cache.make_prompt_cache = lambda *_: []
    models.cache = cache
    generate = ModuleType('mlx_lm.generate')
    calls = []
    def stop_at_generation(prompt, model, **kwargs):
        calls.append((prompt.tolist(), kwargs))
        raise ReachedGeneration('fixture reached generation; no model executed')
    generate.generate_step = stop_at_generation
    sample = ModuleType('mlx_lm.sample_utils'); sample.make_sampler = lambda **_: object()
    for name, module in {'mlx': mlx, 'mlx.core': mx, 'mlx_lm': lm, 'mlx_lm.models': models,
                         'mlx_lm.models.cache': cache, 'mlx_lm.generate': generate,
                         'mlx_lm.sample_utils': sample}.items():
        monkeypatch.setitem(sys.modules, name, module)
    import importlib.metadata
    monkeypatch.setattr(importlib.metadata, 'version', lambda _: 'fixture')
    monkeypatch.setattr(validator.gen, 'verify_model', lambda *_: {'fixture': 'pinned'})
    expected = json.JSONDecodeError if generation_config == 'malformed' else ReachedGeneration
    with pytest.raises(expected):
        validator.worker(request)
    receipt = validator.gen.read(output / 'result.json')
    assert receipt['phase'] == 'failed' and receipt['wall_seconds'] >= 0
    if generation_config == 'malformed':
        assert not calls  # Only absence is optional; malformed configuration fails.
        assert receipt['error'].startswith('JSONDecodeError:')
    else:
        assert len(calls) == 1 and calls[0][0] == [1, 2, 3]
        assert calls[0][1]['max_tokens'] == 16
        processors = calls[0][1]['logits_processors']
        assert (processors is None) if generation_config is None else len(processors) == 1
        assert receipt['error'].startswith('ReachedGeneration:')
