"""Stage mounted safetensors on local scratch without importing an ML library."""
import hashlib
import json
import shutil
import struct
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def sha256_file(path, deadline):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while True:
            if time.time() >= deadline:
                raise TimeoutError('Checkpoint staging deadline')
            block = stream.read(8*1024*1024)
            if not block:
                return digest.hexdigest()
            digest.update(block)


def stage_checkpoint(source, destination, deadline, workers=4, reserve_bytes=5*1024**3, progress=None):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination or source in destination.parents:
        raise ValueError('Scratch checkpoint must be separate from the source')
    if destination.exists():
        raise ValueError('Use a fresh scratch checkpoint directory')
    if not 1 <= workers <= 8:
        raise ValueError('Checkpoint copy needs between one and eight workers')
    index = json.loads((source/'model.safetensors.index.json').read_text())
    shards = set(index['weight_map'].values())
    if not shards or any(Path(name).name != name or not name.endswith('.safetensors') for name in shards):
        raise ValueError('Checkpoint index must reference flat safetensors filenames')
    # Include auxiliary MTP/vision weights even when absent from the main index.
    files = sorted(p for p in source.iterdir() if p.is_file() and
                   (p.suffix in {'.safetensors', '.json', '.jinja', '.txt', '.md'} or p.name == 'LICENSE'))
    names = {p.name for p in files}
    if not shards <= names or not {'config.json', 'tokenizer.json'} <= names:
        raise ValueError('Missing indexed shards, configuration or tokenizer')
    destination.parent.mkdir(parents=True, exist_ok=True)
    total = sum(p.stat().st_size for p in files)
    free = shutil.disk_usage(destination.parent).free
    if free < total+reserve_bytes:
        raise ValueError(f'Insufficient local checkpoint space: need {total+reserve_bytes}, have {free}')
    destination.mkdir()
    started = time.time()

    def copy(path):
        digest = hashlib.sha256()
        size = 0
        target = destination/path.name
        temporary = target.with_suffix(target.suffix+'.partial')
        with path.open('rb') as incoming, temporary.open('wb') as outgoing:
            while True:
                if time.time() >= deadline:
                    raise TimeoutError('Checkpoint staging deadline')
                block = incoming.read(8*1024*1024)
                if not block:
                    break
                outgoing.write(block)
                digest.update(block)
                size += len(block)
        if size != path.stat().st_size:
            raise ValueError(f'Truncated checkpoint copy: {path.name}')
        if path.suffix == '.safetensors':
            with temporary.open('rb') as stream:
                length = struct.unpack('<Q', stream.read(8))[0]
                if not 0 < length <= min(100*1024**2, size-8):
                    raise ValueError(f'Invalid safetensors header: {path.name}')
                if not isinstance(json.loads(stream.read(length)), dict):
                    raise ValueError(f'Invalid safetensors metadata: {path.name}')
        # Independent local readback, before publishing this file as ready.
        if sha256_file(temporary, deadline) != digest.hexdigest():
            raise ValueError(f'Local checkpoint checksum mismatch: {path.name}')
        temporary.replace(target)
        return {'file': path.name, 'bytes': size, 'sha256': digest.hexdigest()}

    copied = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(copy, p) for p in files]):
            item = future.result()
            copied.append(item)
            if progress:
                progress(item)
    return {'complete': True, 'source': str(source), 'destination': str(destination),
            'total_bytes': total, 'files': sorted(copied, key=lambda row: row['file']),
            'copy_workers': workers, 'readback_verified': True, 'elapsed_seconds': time.time()-started}
