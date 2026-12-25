# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Reinstall pinned distributions from a read-only same-ABI site cache."""
from concurrent.futures import ThreadPoolExecutor
import base64
import hashlib
import importlib.metadata as md
import os
from pathlib import Path
import re
import shutil
import sys
import sysconfig

cache = Path(os.environ['H_CACHE'])
site = Path(sysconfig.get_path('purelib'))
source = cache / site.relative_to(sys.prefix)
assert source != site and source.is_dir()
def key(s):
    return re.sub('[-_.]+', '-', s.lower())

packages = {key(d.name):d for d in md.distributions(path=[str(source)])}
def install(line):
    name, version = line.split('==') if '==' in line else ('torch','2.9.1+cu128')
    dist = packages[key(name)]
    if dist.version != version:
        raise ValueError((name, dist.version, version))
    print(name, version, flush=True)
    def copy(path):
        if str(path).startswith('__editable__') or path.suffix == '.pyc' or str(path).endswith('/direct_url.json'):
            return
        src = Path(dist.locate_file(path))
        dest = (site / path).resolve()
        if not dest.is_relative_to(Path(sys.prefix)) or not src.resolve().is_relative_to(cache):
            raise ValueError(path)
        if src.parent == cache / 'bin':
            if src.is_file() and src.read_bytes()[:2] == b'#!':
                dest.write_bytes(src.read_bytes().replace(str(cache).encode(),sys.prefix.encode()))
                dest.chmod(0o755)
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.samefile(src):
            raise RuntimeError('shared file '+str(path))
        shutil.copyfile(src,dest)
        if path.hash:
            digest = hashlib.new(path.hash.mode)
            with dest.open('rb') as f:
                for buf in iter(lambda:f.read(4194304),b''):
                    digest.update(buf)
            assert base64.urlsafe_b64encode(digest.digest()).decode().rstrip('=') == path.hash.value, path
        shutil.copymode(src,dest)
    with ThreadPoolExecutor(12) as pool:
        list(pool.map(copy,dist.files))

with ThreadPoolExecutor(5) as pool:
    list(pool.map(install,Path('env/h100.lock').read_text().splitlines()))
shutil.copytree(os.environ['H_SOURCE'],site/'sglang',dirs_exist_ok=True,
                ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
