# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from importlib import import_module
from importlib.metadata import distribution

machine=os.environ['MACHINE']
b300=machine=='b300'
venv=Path(os.environ['VIRTUAL_ENV'])
assert Path(sys.prefix)==venv
assert sys.version_info[:2]==(3,12 if b300 else 10)
print(sys.executable,platform.platform(),flush=True)
pins=Path('env/'+machine+'.lock').read_text().splitlines()
for item in pins:
    if not item or not item[0].isalpha():
        continue
    name,version=item.split('==') if '==' in item else ('torch','2.9.1+cu128')
    pkg=distribution(name)
    assert pkg.version==version.split()[0], (name,pkg.version,version)
print('verified version count',sum(bool(s and s[0].isalpha()) for s in pins))
for mod in ['torch','sglang','sgl_kernel','flashinfer','transformers','tokenizers','aiohttp','pynvml']:
    package=import_module(mod)
    print(mod,getattr(package,'__version__',''),package.__file__,flush=True)
import torch
import sglang
print('torch runtime',torch.version.cuda)
if not b300:
    from pathlib import Path
    cache=Path(sglang.__file__).parent
    for name,sha in json.loads(Path('env/h100-source.json').read_text()).items():
        if hashlib.sha256((cache/name).read_bytes()).hexdigest()!=sha:
            raise RuntimeError('source drift '+name)
    if any(x.name=='nvidia_megakernel' for x in __import__('importlib.metadata').metadata.entry_points(group='sglang.srt.plugins')):
        raise RuntimeError('unexpected H100 plugin registration')
    model=Path(os.environ['H_MODEL'])
    d=json.loads(Path('manifests/h100.json').read_text())
    for name,h in d['metadata'].items():
        assert hashlib.sha256((model/name).read_bytes()).hexdigest()==h,name
    for row in d['files']:
        assert (model/row['file']).stat().st_size==row['bytes']
    print(model,d['revision'],len(d['files']))
if sys.argv[1]!='--prepare-only':
    props=[torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
    print(props)
    if not b300 and (len(props)!=1 or 'H100' not in props[0].name):
        raise RuntimeError('select a single H100')
    if b300:
        from data.fetch.assets import allow_full
        allow_full()
    for i in range(len(props)):
        x=torch.ones((32,32),device=f'cuda:{i}')
        assert (x@x).sum().item()==32768
    print('GPU matmul passed')
    subprocess.run(['nvcc','--version'],check=True)
