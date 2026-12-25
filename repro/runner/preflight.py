# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Validate the installed target stack, the exact plugin tree and the server CLI."""
from ast import parse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import socket
import subprocess
import sys


def hardware():
    from data.fetch.assets import allow_full
    allow_full()
    import torch
    info=[]
    for i in range(4):
        props=torch.cuda.get_device_properties(i)
        info.append(dict(uuid=str(props.uuid),sm=props.multi_processor_count,
                         memory=props.total_memory,name=props.name))
        if not all(torch.cuda.can_device_access_peer(i,j) for j in range(4) if j!=i):
            raise RuntimeError(f'TP{i} peer access unavailable')
    if len({g['uuid'] for g in info})!=4:
        raise RuntimeError('duplicate device')
    topology=subprocess.check_output(['nvidia-smi','topo','-m'],text=True)
    print(topology)
    if not re.search(r'\bNV\d+\b',topology):
        raise RuntimeError('no NVLink shown')
    host={}
    for line in Path('/proc/meminfo').read_text().splitlines():
        host[line.split(':')[0]]=int(line.split()[1])*1024
    cfg=json.loads(Path('manifests/model.json').read_text())
    large=sorted([f['size'] for f in cfg['siblings'] if f['rfilename'].endswith('.safetensors')])
    print('total weight bytes',sum(large),'largest two',large[-2:],'available host bytes',host['MemAvailable'])
    if host['MemAvailable']<sum(large[-2:]):
        raise RuntimeError('check available RAM for host Engram tables')
    if sum(large[:-2])>sum(g['memory'] for g in info):
        raise RuntimeError('insufficient GPU RAM')
    if 'sm_103' not in torch.cuda.get_arch_list() and 'sm_100' not in torch.cuda.get_arch_list():
        raise RuntimeError(torch.cuda.get_arch_list())
    with socket.socket() as s:
        s.bind(('127.0.0.1',int(os.environ['PORT'])))
    return info


def probe(mode):
    print('pinned source',json.loads(Path('manifests/sources.json').read_text())['sgl']['sha'])
    import torch, flashinfer, cutlass.cute, cuda.bindings.driver, sgl_nvidia_mega, sglang
    from sgl_nvidia_mega.deepseek_v41 import spec
    from sgl_nvidia_mega.deepseek_v41.runtime import SHIPPED_SLOTS
    for mod in (torch,flashinfer,cutlass.cute,cuda.bindings.driver,sgl_nvidia_mega,sglang):
        print(mod.__name__,mod.__file__)
        assert Path(mod.__file__).resolve().is_relative_to(sys.prefix),mod
    assert spec.flashinfer_ll_gemm_digest() in spec.FLASHINFER_LL_GEMM_SHA256
    print(spec.FLASHINFER_LL_GEMM,spec.flashinfer_ll_gemm_digest())
    if spec.toolchain_reasons():
        raise RuntimeError(spec.toolchain_reasons())
    for line in Path('env/official.sha256').read_text().splitlines():
        digest,name=line.split('  ',1)
        if name.startswith('sgl_nvidia_mega/'):
            installed=Path(sgl_nvidia_mega.__file__).parent.parent/name
            if hashlib.sha256(installed.read_bytes()).hexdigest()!=digest:
                raise RuntimeError('plugin mismatched '+name)
    shipped=','.join([*SHIPPED_SLOTS,'sm148'])
    print('slots',shipped)
    from importlib.metadata import entry_points
    matches=[e for e in entry_points(group='sglang.srt.plugins') if e.name=='nvidia_megakernel']
    assert len(matches)==1 and matches[0].load().__module__=='sgl_nvidia_mega.plugin'
    from runner.plan import comparison
    help_text=(Path(os.environ['RESULTS'])/'logs/help-b300.log').read_text()
    for cap in (1,2,4,8,12,16):
        for cmd in comparison(cap,SHIPPED_SLOTS):
            for arg in cmd['argv'][3:]:
                if arg.startswith('--') and arg not in help_text:
                    raise RuntimeError('unknown launch flag '+arg)
    env={**os.environ,'SGLANG_NVIDIA_MEGAKERNEL_SLOTS':shipped}
    code="""from sgl_nvidia_mega.deepseek_v41 import runtime,spec
print(sorted(runtime.SLOTS))
assert spec.resident_blocks()==148 and not runtime.slot_reasons()
"""
    subprocess.run([sys.executable,'-c',code],env=env,check=True)
    if mode!='--prepare-only':
        print('NVCC',subprocess.check_output(['nvcc','--version'],text=True))
        print('TP4',hardware())
        print('B300 GPU load and decode graph checks follow service startup')
    else:
        print('PENDING_B300 SM103, NVLink, CUDA graphs, kernels, NCCL TP4, Engram, DSpark')


if __name__=='__main__':
    probe(sys.argv[1])
