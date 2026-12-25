# SPDX-License-Identifier: Apache-2.0
"""Read-only checkpoint inventory and verified reuse from approved storage roots."""
import os
from pathlib import Path


def candidates(target, model, shards):
    repo = 'models--' + model['id'].replace('/', '--')
    label = model['id'].split('/')[-1].lower()
    starts = [target, Path(os.environ['MODEL_ROOT']), Path.home()/'.cache/huggingface/hub'/repo]
    starts += [Path(p) for p in os.environ.get('MODEL_SEARCH_ROOTS','').split(':') if p]
    seen = set()
    hits = []
    for start in starts:
        if not start.is_absolute() or start.resolve() == Path('/'):
            raise ValueError(f'use an absolute model storage directory: {start}')
        if not start.is_dir():
            print('scan unavailable',start,flush=True)
            continue
        print('scan',start,flush=True)
        def warn(error):
            print('scan error',error,flush=True)
        for folder, dirs, names in os.walk(start, onerror=warn):
            path = Path(folder)
            if len(path.relative_to(start).parts) >= 6:
                dirs.clear()
            dirs[:] = sorted(d for d in dirs if d not in ('.git','blobs','node_modules','__pycache__'))
            count = len(shards.intersection(names))
            if not count and path != target and 'model.safetensors.index.json' not in names:
                if 'config.json' not in names or label not in folder.lower():
                    continue
            if path.resolve() in seen:
                continue
            seen.add(path.resolve())
            print('candidate',path,'shard names',count,'/',len(shards),flush=True)
            hits.append(path)
    return sorted(hits,key=lambda p: (p != target, p.name != model['sha']))


def reuse(target, paths, names, files, check):
    """Verify every local option before the first remote request. Never repair sources in place."""
    missing = []
    for name in names:
        dest = target/name
        for folder in paths:
            source = folder/name
            try:
                if not source.is_file():
                    continue
                if not check(source,files[name]):
                    print('local checksum mismatch',source,flush=True)
                    continue
            except OSError as exc:
                print('local read failed',exc,flush=True)
                continue
            if source != dest:
                if os.environ.get('MODEL_SOURCE_ONLY')=='1':
                    raise ValueError(f'incomplete MODEL_PATH, use MODEL_SEARCH_ROOTS and a separate MODEL_ROOT to reuse {source}')
                if dest.exists() and not dest.is_symlink():
                    raise ValueError(f'preserve existing file {dest}, use a clean MODEL_ROOT and add its source to MODEL_SEARCH_ROOTS')
                dest.parent.mkdir(parents=True,exist_ok=True)
                link = dest.with_name(dest.name+'.reuse-'+str(os.getpid()))
                link.symlink_to(source.resolve(strict=True))
                link.replace(dest)
            print('local verified',source,flush=True)
            break
        else:
            missing.append(name)
    print('local scan complete, unresolved',missing,flush=True)
    return missing
