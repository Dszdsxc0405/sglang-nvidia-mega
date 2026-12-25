# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Export the checked upstream and selected experiment outputs. No environment or weight traversal."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile


repo=Path('..').resolve()
work=Path.cwd()
source=json.loads(Path('manifests/sources.json').read_text())['mega']
root_name='sgl-nvidia-mega'
excluded={'local.env','h100.local.env','__pycache__','.git','.ruff_cache','.pytest_cache','.DS_Store'}
code=['analysis','configs','data','env','integration','manifests','packaging','runner','tests','workloads','docs']


def sha(f):
    h=hashlib.sha256()
    with f.open('rb') as src:
        for chunk in iter(lambda:src.read(4<<20),b''):
            h.update(chunk)
    return h.hexdigest()


def tree(path):
    for f in sorted(path.rglob('*')):
        if not f.is_file() or excluded.intersection(f.parts) or f.suffix in ('.pyc','.partial','.tmp'):
            continue
        if f.is_symlink() or f.suffix.lower() in {'.safetensors','.so','.bin','.cubin','.whl','.pem'}:
            raise ValueError('unexpected artifact '+str(f))
        yield f


def export(destination,evidence):
    if not destination.is_absolute() or destination.is_relative_to(repo):
        raise ValueError('the output directory must be outside the repo')
    destination.mkdir(exist_ok=True,parents=True)
    items=[repo/'run.sh']
    for row in Path('env/upstream.sha256').read_text().splitlines():
        h,name=row.split('  ',1)
        source_file=repo/name
        if h!=sha(source_file):
            raise ValueError(name+' differs from pinned revision')
        items.append(source_file)
    items.extend(work/name for name in ['README.md','.gitignore'])
    for folder in code:
        items.extend(tree(work/folder))
    if evidence:
        for path in ('results/transfer','results/logs','results/plan'):
            if (work/path).exists(): items.extend(tree(work/path))
        if Path('results/assets.json').exists():
            items.append(work/'results/assets.json')
        roots=Path('results/h100')
        for kind in ('h100-quick','short'):
            candidates=sorted(roots.glob('*-'+kind+'/COMPLETE'))
            if candidates:
                run=candidates[-1].parent
                if not (run/'metrics.json').is_file():
                    raise RuntimeError('analyze '+str(run)+' first')
                items.extend(tree(work/run))
    name=root_name+('-handoff' if evidence else '-code')
    output=destination/(name+'.tar.gz')
    with tempfile.TemporaryDirectory(dir=destination) as td:
        file=Path(td)/'build.tar.gz'
        with tarfile.open(file,'w:gz',compresslevel=5) as tar:
            rows=[]
            def normalized(info):
                info.uid=info.gid=0
                info.uname=info.gname=''
                info.mtime=0
                return info
            for f in sorted(items):
                rel=f.relative_to(repo)
                if f.is_symlink() or f.stat().st_size>(300<<20):
                    raise ValueError(rel)
                digest=sha(f)
                tar.add(f,arcname=str(Path(root_name)/rel),recursive=False,filter=normalized)
                if digest!=sha(f):
                    raise ValueError('file changed during pack '+str(rel))
                rows.append(digest+'  '+str(rel)+'\n')
            sums=Path(td)/'SHA256SUMS'
            sums.write_text(''.join(rows))
            tar.add(sums,arcname=root_name+'/SHA256SUMS',filter=normalized)
        file.replace(output)
    checksum=sha(output)
    output.with_suffix('.gz.sha256').write_text(checksum+'  '+output.name+'\n')
    print(output,checksum,len(rows),output.stat().st_size)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dest',default=os.environ.get('DIST_DIR',str(repo.parent/'sgl-delivery')))
    p.add_argument('--code-only',action='store_true')
    a=p.parse_args()
    export(Path(a.dest).resolve(),not a.code_only)
