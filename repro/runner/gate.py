# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import ast
from collections import Counter
import json
import os
import re
from pathlib import Path
from runner.service import B300


def slots():
    if os.environ.get('PLAN_ONLY'):
        source=Path('../sgl_nvidia_mega/deepseek_v41/runtime/__init__.py')
        for node in ast.parse(source.read_text()).body:
            if isinstance(node,ast.Assign) and node.targets[0].id=='SHIPPED_SLOTS':
                return ast.literal_eval(node.value)
        raise RuntimeError('official slot declaration missing')
    from sgl_nvidia_mega.deepseek_v41.runtime import SHIPPED_SLOTS
    return SHIPPED_SLOTS


def check_start(path,arm,capacity):
    info=json.loads((path/'info.json').read_text())
    args=info.get('server_args',info)
    if arm not in ('off','on'):
        raise ValueError('invalid arm')
    if not B300 and args['max_running_requests']!=capacity:
        raise ValueError('capacity mismatch')
    if not B300:
        if args['tp_size']!=1 or args['context_length']!=131072 or arm!='off':
            raise ValueError('H100 server config')
        return
    verify_args(args,arm,capacity)
    activated=activation((path/'server.log').read_text(),arm,capacity)
    (path/'activation.json').write_text(json.dumps(activated,indent=2))


def check_run(path,name,arm):
    root=path/name
    w=json.loads((root/'window.json').read_text())
    with (path/'server.log').open('rb') as f:
        f.seek(w['log_begin'])
        logs=f.read(w['log_end']-w['log_begin']).decode(errors='replace')
    if arm=='off' and 'NVIDIA megakernel: active' in (path/'server.log').read_text():
        raise RuntimeError('unexpected plugin activation')
    if B300:
        evidence(root,logs,arm,w)

ROLES=('target','draft')
RANKS=range(4)


def verify_args(args,arm,capacity):
    expected=dict(tp_size=4,ep_size=1,max_running_requests=capacity,
                  kv_cache_dtype='fp8_e4m3',dsv4_attn_backend='flashmla',
                  speculative_algorithm='DSPARK',speculative_num_draft_tokens=6,
                  enable_nvidia_megakernel=arm=='on',startup_weight_load_mode='serial')
    def visit(node):
        for k,v in node.items():
            if k in expected and v!=expected[k]:
                raise ValueError((k,v,expected[k]))
            if isinstance(v,dict):
                yield from visit(v)
            else:
                yield k
    missing=expected.keys()-set(visit(args))
    if missing:
        raise ValueError('unresolved fields '+str(missing))
    def locate(node,key):
        if key in node:
            return node[key]
        return next((obj for v in node.values() if isinstance(v,dict)
                    and (obj:=locate(v,key)) is not None),None)
    graph=locate(args,'cuda_graph_config')
    if isinstance(graph,str):
        graph=json.loads(graph)
    if not graph or graph['decode']['backend']!='full':
        raise ValueError('full graph required')
    sizes=graph['decode'].get('bs')
    if sizes and (max(sizes)!=capacity or 1 not in sizes):
        raise ValueError('graph mismatch '+str(sizes))
    if not sizes and graph['decode'].get('max_bs')!=capacity:
        raise ValueError('graph limit mismatch')


def rank(line):
    match=re.search(r'\bTP(\d+)\b',line)
    if not match or int(match[1]) not in RANKS:
        raise ValueError('rank missing '+line[:150])
    return int(match[1])


def role(line):
    if 'deepseek_v41_dspark_draft_nvidia' in line:
        return 'draft'
    if 'DeepSeek-V4.1' in line:
        return 'target'
    raise ValueError('wrong spec '+line[:150])


def activation(log,arm,capacity):
    report={str(i):{r:{} for r in ROLES} for i in RANKS}
    for line in log.splitlines():
        if 'NVIDIA megakernel:' not in line:
            continue
        if 'active (' in line or 'runs the decode graphs of batch sizes' in line:
            if arm!='on':
                raise ValueError('OFF activation')
            rec=report[str(rank(line))][role(line)]
            key='widths' if 'active (' in line else 'batches'
            pattern=r'widths (\[[0-9, ]+\])' if key=='widths' else r'batch sizes (\[[0-9, ]+\])'
            rec[key]=json.loads(re.search(pattern,line)[1])
            if key=='widths':
                rec['active']=line
        elif re.search('fallback|disabled|refused|keeps its own forward|no step|not supported',line,re.I):
            raise ValueError(line[:240])
    if arm=='on':
        for i,roles in report.items():
            for name,rec in roles.items():
                if not rec.get('widths') or 1 not in rec.get('batches',[]):
                    raise ValueError(f'TP{i} {name} inactive / no batch 1')
                if name=='target' and 6 not in rec['widths']:
                    raise ValueError('missing target width 6')
                if capacity<=2 and capacity not in rec['batches']:
                    raise ValueError(f'TP{i} {name} missing batch {capacity}')
    return report


def evidence(root,logs,arm,w):
    startup=json.loads((root.parent/'activation.json').read_text())
    counts={str(i):{r:Counter() for r in ROLES} for i in RANKS}
    fallbacks=[]
    misses=Counter()
    for line in logs.splitlines():
        if re.search(r'fallback|falling back|Decode batch.*cuda graph: False|NVIDIA megakernel:.*refused|Traceback|CUDA error|illegal memory access|out of memory|fail.stop|NaN\b|deadline expired',line,re.I):
            fallbacks.append(line[:400])
        step=re.search(r'Decode graph replay: worker=(target|draft) key_size=(\d+) \(bs\) mode=(\w+) raw_bs=(\d+)',line)
        if not step:
            continue
        worker,key,mode,actual=step.groups()
        i=str(rank(line))
        counts[i][worker][actual]+=1
        if mode!='TARGET_VERIFY':
            fallbacks.append(line[:400])
        elif arm=='on' and int(key) not in startup[i][worker]['batches']:
            misses[(i,worker,key)]+=1
            if arm=='on' and (worker=='target' or int(key)<=8):
                fallbacks.append(line[:400])
    if 'Decode batch' not in logs:
        fallbacks.append('no decode metrics')
    missing=[(i,k) for i,roles in counts.items() for k,h in roles.items() if not sum(h.values())]
    if root.name.startswith(('small_','load_c')):
        requested=int(root.name[6:]) if root.name.startswith('load_c') else 2
        if any(max(map(int,h),default=0)<requested for h in (counts['0']['target'],counts['0']['draft'])):
            fallbacks.append(f'missing client batch {requested}')
    primary=root.name=='report_c1'
    if primary and any(set(h)!={'1'} for v in counts.values() for h in v.values()):
        fallbacks.append('unexpected shape in c1')
    result=dict(arm=arm,rank_replays=counts,standard_by_shape={str(k):n for k,n in misses.items()},
                coverage=(1-sum(misses.values())/sum(sum(h.values()) for v in counts.values() for h in v.values()))
                if arm=='on' and not missing else None,missing=missing,fallbacks=fallbacks[:100],
                fallback_count=len(fallbacks),valid=not missing and not fallbacks)
    (root/'evidence.json').write_text(json.dumps(result,indent=2))
    if not result['valid']:
        raise RuntimeError('uncovered step or rank, see '+str(root/'evidence.json'))
    return result

def compare_pair(off,on):
    left,right=[json.loads((p/'command.json').read_text()) for p in (off,on)]
    diff=right['env'].copy()
    active=diff.pop('SGLANG_NVIDIA_MEGAKERNEL_SLOTS')
    if active.split(',')!=[*slots(),'sm148'] or diff!=left['env']:
        raise ValueError('switch environment mismatch')
    if right['argv']!=left['argv']+['--enable-nvidia-megakernel']:
        raise ValueError('pair differs')
    for key in ('model_path','tp_size','ep_size','max_running_requests','speculative_algorithm',
                'speculative_num_draft_tokens','kv_cache_dtype','dsv4_attn_backend','cuda_graph_config',
                'mem_fraction_static','disable_radix_cache','startup_weight_load_mode','seed','context_length'):
        def find(d):
            if key in d:
                return d[key]
            return next((value for obj in d.values() if isinstance(obj,dict)
                        and (value:=find(obj)) is not None),None)
        a,b=[find(json.loads((p/'info.json').read_text())) for p in (off,on)]
        if a!=b:
            raise ValueError((key,a,b))
    print('PASS paired',off,on,flush=True)
