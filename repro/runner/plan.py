# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Materialize the exact command matrix from the checked out plugin."""
import json
import os
from pathlib import Path
import re
import shlex

from runner.gate import slots
from runner.service import command, port


def comparison(cap, shipped):
    off,on=[command(flag,cap,port,shipped) for flag in (False,True)]
    common=on['env'].copy()
    actual=common.pop('SGLANG_NVIDIA_MEGAKERNEL_SLOTS')
    if not shipped or actual.split(',')!=[*shipped,'sm148'] or len(set(shipped))!=len(shipped):
        raise RuntimeError('slot mismatch')
    if on['argv']!=off['argv']+['--enable-nvidia-megakernel'] or common!=off['env']:
        raise RuntimeError('unpaired command')
    return off,on


def matrix(stage):
    if stage=='quick':
        brief=json.loads(Path('configs/quick.json').read_text())
        for arm in ('off','on'):
            yield 'check-1-'+arm,arm,1,['report_c1']
        for arm in ('off','on'):
            yield 'quick-'+arm,arm,16,['gsm8k_200',*['load_c'+str(c) for c in brief['concurrency']],
                *['small_'+str(n) for n in json.loads(Path('configs/workloads.json').read_text())['small_lengths']],
                *json.loads(Path('configs/workloads.json').read_text())['trace']]
        return
    if stage=='smoke':
        for width in (1,2,12,16):
            for arm in ('off','on'):
                yield f'check-{width}-{arm}',arm,width,(['probe'] if width<12 else ['gsm8k_200'])
        return
    for pair in range(1,6):
        for arm in ('off','on'):
            yield f'pair-{pair}-{arm}',arm,1,['report_c1']
    for width in (2,4,8,12,16):
        for arm in ('off','on'):
            yield f'load-{width}-{arm}',arm,width,[f'load_c{width}']
    for arm in ('off','on'):
        yield 'small-'+arm,arm,2,['small_'+str(n) for n in json.loads(
                Path('configs/workloads.json').read_text())['small_lengths']]
    for arm in ('off','on'):
        yield 'trace-'+arm,arm,16,list(json.loads(Path('configs/workloads.json').read_text())['trace'])


def plan():
    shipped=slots()
    log=Path(os.environ['RESULTS'])/'plan'
    log.mkdir(parents=True,exist_ok=True)
    stages=['env b300','env b300 --check','fetch --models --full','fetch --datasets',
            'fetch --verify --full','prepare','prepare --verify','b300-smoke','b300-bench','analyze']
    if os.environ.get('QUICK_ONLY'):
        stages=stages[:-3]+['b300-quick','analyze --mode b300-quick']
    data=dict(status='dry_run',machine='b300',stages=stages,slots=shipped,
              pending=['weights_download','all_sha256','load_target_and_draft','sm103','nvlink',
                       'capture','rank_replay','gsm8k','performance','energy'],servers=[])
    print('dry_run PENDING_B300')
    for stage in stages:
        print('bash run.sh '+stage)
    for stage in (('quick',) if os.environ.get('QUICK_ONLY') else ('smoke','bench')):
        for name,arm,cap,tests in matrix(stage):
            cmd=comparison(cap,shipped)[int(arm=='on')]
            cmd['argv'][0]=str(Path(os.environ['VIRTUAL_ENV'])/'bin/python')
            data['servers'].append(dict(stage=stage,name=name,arm=arm,capacity=cap,sets=tests,**cmd))
            print(name,shlex.join(['env','-u','SGLANG_NVIDIA_MEGAKERNEL_SLOTS','CUDA_VISIBLE_DEVICES='+os.environ['GPU_LIST']]+
                   [k+'='+v for k,v in cmd['env'].items()]+cmd['argv']))
    data.update(tp=4,ep=1,hardware='4 x B300, each sm103, 148 SM',
                gpu_list=os.environ['GPU_LIST'],env_root=os.environ['ENV_ROOT'],
                model_root=os.environ['MODEL_ROOT'],revision=json.loads(Path('manifests/model.json').read_text())['sha'],
                git=json.loads(Path('manifests/sources.json').read_text()),
                batch_points=[1,2,4,8,12,16],workload_hashes=json.loads(Path('manifests/b300/index.json').read_text())['workloads'])
    (log/('b300-quick.json' if os.environ.get('QUICK_ONLY') else 'b300.json')).write_text(json.dumps(data,indent=2))
    (log/'switch.diff').write_text('\\n'.join(['+ --enable-nvidia-megakernel',
        '+ SGLANG_NVIDIA_MEGAKERNEL_SLOTS='+','.join([*shipped,'sm148'])])+'\\n')


if __name__=='__main__':
    plan()
