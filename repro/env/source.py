# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Materialize a verified SGLang release tree, keeping it outside the repo."""
from pathlib import Path
import shutil
import json
import os
import subprocess
import tarfile
import tempfile

from data.fetch.assets import acquire, sources

root=Path(os.environ['PROJECT'])
src=sources['sgl']
tar=root/'sgl.tgz'


def verify(path):
    import hashlib
    if not path.is_file():
        return False
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()==src['archive_sha256']


def stage_plugin():
    """Build from byte-verified copies so setuptools cannot dirty the cloned repository."""
    target=root/'plugin'
    for line in Path('env/official.sha256').read_text().splitlines():
        checksum,name=line.split('  ',1)
        src=Path('..')/name
        dest=target/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dest)
        if hashlib.sha256(dest.read_bytes()).hexdigest()!=checksum:
            raise RuntimeError('official source mismatch '+name)


def extract():
    acquire('SGLang',src['url'].replace('github.com','codeload.github.com')+'/tar.gz/'+src['sha'],
            tar,verify,False,512<<20)
    digest=root/'sglang'/'.source'
    if digest.exists() and digest.read_text()==src['sha']:
        with tarfile.open(tar) as archive:
            for entry in archive:
                if not entry.isfile() or '/python/sglang/' not in entry.name:
                    continue
                rel=Path(entry.name).relative_to('sglang-'+src['sha'])
                item=root/'sglang'/rel
                if item.read_bytes()!=archive.extractfile(entry).read():
                    raise RuntimeError('source drift: '+str(rel))
        return
    with tempfile.TemporaryDirectory(dir=root) as folder:
        with tarfile.open(tar) as f:
            tree='sglang-'+src['sha']
            members=[m for m in f.getmembers() if m.name.startswith((tree+'/python/',tree+'/rust/'))]
            f.extractall(folder,members=members,filter='data')
        checkout=Path(folder)/tree
        (checkout/'.source').write_text(src['sha'])
        if (root/'sglang').exists():
            raise ValueError('use a fresh ENV_ROOT or move the stale SGLang checkout')
        checkout.rename(root/'sglang')


if __name__=='__main__':
    stage_plugin()
    extract()
