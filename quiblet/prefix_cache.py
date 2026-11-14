"""One host-owned, disposable exact-prefix cache; no model or generated-code API.

Hybrid recurrent state cannot be trimmed. A checkpoint represents exactly the
recorded tokens before the first sampled token. Any mismatch causes cold prefill.
Cache binaries may be replaced; generation receipts retain their hashes/costs.
"""
import hashlib
import json
import os
from pathlib import Path
import time


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _tokens(tokens):
    if not isinstance(tokens, list) or any(type(t) is not int or t < 0 for t in tokens):
        raise ValueError('Expected exact nonnegative token IDs')


def directory_bytes(directory):
    directory = Path(directory)
    if not directory.exists():
        return 0
    if directory.is_symlink() or any(p.is_symlink() or not p.is_file() for p in directory.iterdir()):
        raise ValueError('Cache directory contains links or nonregular files')
    return sum(p.stat().st_size for p in directory.iterdir())


def _layout(cache):
    def shape(value):
        if hasattr(value, 'shape') and hasattr(value, 'dtype'):
            return {'shape': list(value.shape), 'dtype': str(value.dtype)}
        if isinstance(value, (tuple, list)):
            return [shape(x) for x in value]
        if value is None or type(value) in (int, bool, float, str):
            return value
        raise ValueError('Unsupported cache state type')
    return [{'class': type(c).__name__, 'state': shape(c.state)} for c in cache]


def _validate(cache, classes, count):
    if [type(c).__name__ for c in cache] != classes or not classes:
        raise ValueError('Cache layer classes changed')
    if set(classes) - {'ArraysCache', 'KVCache'}:
        raise ValueError('Only the audited Qwen hybrid cache is supported')
    if not any(type(c).__name__ == 'KVCache' for c in cache):
        raise ValueError('No attention offset is available to verify cache extent')
    for c in cache:
        if type(c).__name__ == 'KVCache' and c.size() != count:
            raise ValueError('Cache offset differs from exact prefix length')


class PrefixCheckpoint:
    """Pure bookkeeping around supplied MLX serializer/factory functions."""
    def __init__(self, directory, identity, tokens, *, expected_receipt_sha256,
                 factory, load, save, prefill_step_size, report=None, stats=None):
        _tokens(tokens)
        if not tokens:
            raise ValueError('Cannot cache an empty generation prompt')
        if type(prefill_step_size) is not int or prefill_step_size <= 0:
            raise ValueError('Prefill step must be a positive integer')
        self.step = prefill_step_size
        self.target = ((len(tokens) - 1) // self.step) * self.step
        self.directory = Path(directory)
        if not self.directory.is_absolute():
            raise ValueError('Cache directory must be host-selected and absolute')
        if any(p.is_symlink() for p in [self.directory, *self.directory.parents]):
            raise ValueError('Cache directory may not follow symlinks')
        self.directory.mkdir(parents=True, exist_ok=True)
        self.identity, self.tokens = identity, tokens
        self.factory, self.load, self.save = factory, load, save
        self.report = report or (lambda: None)
        self.stats = stats if stats is not None else {}
        self.stats.update({'enabled': True, 'status': 'not_loaded', 'cached_tokens': 0,
            'full_prompt_tokens': len(tokens), 'uncached_prompt_tokens': len(tokens),
            'load_seconds': 0.0, 'save_seconds': 0.0, 'read_bytes': 0,
            'written_bytes': 0, 'bytes_before': directory_bytes(self.directory),
            'save_status': 'not_started', 'prefill_step_size': self.step, 'checkpoint_tokens': self.target,
            'checkpoint_scope': 'last complete prefill chunk before sampling; preserves cold chunk boundaries',
            'accounting': 'Cache times are nested in worker/total time. Byte fields measure serialized file sizes, not physical device I/O. Cache binary is disposable; hashes and full prompts remain in generation receipts.'})
        self.cache = factory()
        self.classes = [type(c).__name__ for c in self.cache]
        self._saved = False
        self._restore(expected_receipt_sha256)

    def _restore(self, expected):
        started = time.monotonic()
        receipt_path, data_path = self.directory / 'cache.json', self.directory / 'cache.safetensors'
        self.stats.update(status='loading', load_started_unix_seconds=time.time())
        self.report()
        try:
            if expected is None:
                self.stats.update(status='miss', reason='no_previous_checkpoint')
                return
            if sha(receipt_path) != expected:
                raise ValueError('Cache receipt changed after host request')
            receipt = json.loads(receipt_path.read_text())
            if receipt.get('version') != 2 or receipt.get('identity') != self.identity or receipt.get('prefill_step_size') != self.step:
                raise ValueError('Cache model/tokenizer/source/configuration identity differs')
            old = receipt['tokens']; _tokens(old)
            if (receipt['tokens_sha256'] != fingerprint(old) or len(old) >= len(self.tokens)
                    or self.tokens[:len(old)] != old or not old or len(old) % self.step):
                raise ValueError('Cache is not an exact shorter aligned token prefix')
            if data_path.is_symlink() or data_path.stat().st_size != receipt['bytes'] or sha(data_path) != receipt['sha256']:
                raise ValueError('Cache tensor file changed')
            self.stats['read_bytes'] = data_path.stat().st_size
            restored, metadata = self.load(str(data_path), return_metadata=True)
            if sha(data_path) != receipt['sha256'] or sha(receipt_path) != expected:
                raise ValueError('Cache files changed while loading')
            if metadata != {'identity_sha256': fingerprint(self.identity), 'tokens_sha256': receipt['tokens_sha256']}:
                raise ValueError('Cache tensor metadata differs')
            _validate(restored, self.classes, len(old))
            if _layout(restored) != receipt['layout']:
                raise ValueError('Loaded cache state layout differs')
            self.cache = restored
            self.stats.update(status='hit', cached_tokens=len(old), uncached_prompt_tokens=len(self.tokens)-len(old),
                              loaded_sha256=receipt['sha256'], loaded_receipt_sha256=expected)
        except Exception as error:
            self.stats.update(status='miss', reason=type(error).__name__ + ': ' + str(error))
        finally:
            self.stats['load_seconds'] = time.monotonic() - started
            self.report()

    @property
    def remaining_tokens(self):
        return self.tokens[self.stats['cached_tokens']:]

    def progress(self, processed, total):
        """Called synchronously after evaluated prefill, never after sampling."""
        if total != len(self.remaining_tokens):
            raise ValueError('Prefill callback length changed')
        if self._saved or processed != self.target - self.stats['cached_tokens']:
            return
        self._saved = True
        started = time.monotonic()
        prefix = self.tokens[:self.target]
        self.stats.update(save_status='saving', save_started_unix_seconds=time.time())
        self.report()
        temporary = self.directory / 'cache.tmp.safetensors'
        manifest_temporary = self.directory / 'cache.tmp.json'
        try:
            if not prefix:
                self.stats['save_status'] = 'short_prompt_no_checkpoint'
                return
            _validate(self.cache, self.classes, len(prefix))
            if len(prefix) == self.stats['cached_tokens']:
                # The exact same aligned checkpoint is already durable. No
                # snapshot is taken after later partial chunks or sampling.
                self.stats.update(save_status='retained', saved_tokens=len(prefix),
                    saved_sha256=self.stats['loaded_sha256'],
                    saved_receipt_sha256=self.stats['loaded_receipt_sha256'])
                return
            metadata = {'identity_sha256': fingerprint(self.identity), 'tokens_sha256': fingerprint(prefix)}
            self.save(str(temporary), self.cache, metadata=metadata)
            self.stats['written_bytes'] = temporary.stat().st_size
            self.stats['peak_directory_bytes_observed'] = directory_bytes(self.directory)
            receipt = {'version': 2, 'prefill_step_size': self.step, 'identity': self.identity, 'tokens': prefix,
                'tokens_sha256': fingerprint(prefix), 'sha256': sha(temporary),
                'bytes': temporary.stat().st_size, 'layout': _layout(self.cache)}
            manifest_temporary.write_text(json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False) + '\n')
            os.replace(temporary, self.directory / 'cache.safetensors')
            # If interrupted between these replaces, the old receipt fails its
            # tensor hash and the next turn falls back to a cold prefill.
            os.replace(manifest_temporary, self.directory / 'cache.json')
            self.stats.update(save_status='saved', saved_tokens=len(prefix), saved_sha256=receipt['sha256'],
                saved_receipt_sha256=sha(self.directory / 'cache.json'))
        except Exception as error:
            self.stats.update(save_status='error', save_error=type(error).__name__ + ': ' + str(error))
        finally:
            self.stats['save_seconds'] = time.monotonic() - started
            self.stats['temporary_file_bytes_after'] = temporary.stat().st_size if temporary.is_file() else 0
            self.stats['bytes_after'] = directory_bytes(self.directory)
            self.report()
