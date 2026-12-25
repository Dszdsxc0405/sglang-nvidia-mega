# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Summarize immutable version and artifact metadata for the handoff."""
import hashlib
import json
from pathlib import Path
import re

root=Path.cwd()
src=json.loads(Path('manifests/sources.json').read_text())
model=json.loads(Path('manifests/model.json').read_text())
versions={}
for machine in ('h100','b300'):
    d={}
    for line in Path('env/'+machine+'.lock').read_text().splitlines():
        if not line or not line[0].isalpha():
            continue
        k,v=line.split('==') if '==' in line else ('torch','2.9.1+cu128')
        d[k.replace('_','-')]=v.split()[0]
    versions[machine]=d
roles={
 'sglang':'框架，模型加载、调度及 HTTP 入口','torch':'CUDA runtime 和 ATen',
 'sgl-kernel':'Hopper 扩展','sglang-kernel':'固定提交要求的 Blackwell 扩展',
 'flashinfer-python':'attention 和低延迟 GEMM 源码','flashinfer-cubin':'预编译推理内核',
 'nvidia-cutlass-dsl':'CuTe DSL JIT','cuda-python':'CUDA Python 元包',
 'cuda-bindings':'驱动绑定','cuda-pathfinder':'动态库发现','tokenizers':'冻结 token ID',
 'transformers':'模型配置与模板','aiohttp':'异步流式客户端','numpy':'数值数组',
 'nvidia-ml-py':'NVML 功耗采集','apache-tvm-ffi':'TVM 接口','ninja':'JIT 构建',
 'sgl-flash-mla':'FlashMLA 后端','sgl-deep-gemm':'量化矩阵乘法','sgl-deep-ep':'专家通信',
 'triton':'GPU JIT','setuptools':'构建后端','setuptools-rust':'上游编译入口','torchvision':'视觉接口',
 'torchaudio':'音频接口','torchcodec':'媒体解码','triton-kernels':'Triton 算子',
 'msgspec':'官方运行时声明','nvidia-nccl-cu13':'TP 集合通信','nvidia-nccl-cu12':'TP 集合通信'}
def purpose(n):
    if n in roles:
        return roles[n]
    if n.startswith(('nvidia','cuda','cutlass')):
        return 'CUDA/CuTe 运行库、头文件或编译组件'
    return '由解析器固定的框架或客户端依赖，版本与校验见同名锁'
doc=['# 环境差异和用途','',
    '在 Linux x86_64 安装。H100 用 Python 3.10 与 CUDA 12.8，兼容本地 SGLang OFF。B300 用 Python 3.12 与 CUDA 13，按固定 SGLang pyproject 解析。核锁后调用 uv pip install，再安装两个固定源码。默认 PyPI，以锁中的直链为准。','',
    '版本和 wheel 来源以 env/h100.lock、env/b300.lock 为准。B300 每项 SHA256 取其对应行的允许集合，SGLang 和官方源码采用完整提交及树哈希，H100 缓存命中采用 RECORD。验证使用 bash run.sh env h100 --check 或 bash run.sh env b300 --check。','',
    '|组件|H100|B300|作用|','|---|---|---|---|',
    '|python|3.10|3.12|运行时、venv、客户端|',
    '|sglang|0.5.7|'+src['sgl']['sha']+'|固定接口|',
    '|sgl-nvidia-mega|未安装|'+src['mega']['sha']+'|官方插件|']
shared=[]
for k in sorted(set(versions['h100'])|set(versions['b300']),key=lambda k:(k not in roles,k)):
    if k=='sglang':
        continue
    a,b=[v.get(k,'—') for v in versions.values()]
    if a==b:
        shared.append(k+'=='+a)
    doc+=['|'+k+'|'+a+'|'+b+'|'+purpose(k)+'|']
Path('env/versions.md').write_text('\n'.join(doc)+'\n')
Path('env/common.txt').write_text('\n'.join(shared)+'\n')
print(len(versions['h100']),len(versions['b300']),len(shared),model['id'])

