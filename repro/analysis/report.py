# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import argparse
from collections import Counter,defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics as stats

from integration.power import energy
from runner.gate import check_run,check_start
from runner.plan import matrix


def read(path):
    return json.loads(path.read_text())


def save(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def percentile(series,q):
    if not series:
        return None
    values=sorted(series)
    i=(len(values)-1)*q
    part=i%1
    return values[int(i)]*(1-part)+values[math.ceil(i)]*part


def latency(series):
    return {k:percentile(series,q) for k,q in [('p50',.5),('p95',.95),('p99',.99)]}


def score(s):
    numbers=re.findall(r'\d+',s.replace(',',''))
    return int(numbers[-1]) if numbers else None


def measure(point,run,arm):
    name=point.name
    info=read(point/'window.json')
    raw=[json.loads(x) for x in (point/'requests.jsonl').read_text().splitlines()]
    workload=run['requests']['report_c1' if name.startswith('load_c') or name=='probe' else name]
    if info['input_sha256']!=workload['sha256']:
        raise ValueError('request SHA mismatch')
    expected=info['expected']
    if not expected or info['scale']!=1:
        raise ValueError(name+' wrong window')
    ids=[r['id'] for r in raw]
    if Counter(ids)!=Counter(['warm',*info['history'],*expected]) or len(ids)!=len(set(ids)):
        raise ValueError(name+' missing/duplicate/history mismatch')
    if run['mode'].endswith('-quick'):
        quick=read(Path('configs/quick.json'))
        n=quick.get(name,2 if name in quick['duration_s'] else quick['small'] if name.startswith('small_') else
                    quick['load'] if name.startswith('load_c') else quick['gsm'])
        if len(expected)!=n:
            raise ValueError('wrong quick count '+name)
    elif run['mode']!='short' and name!='probe' and len(raw)-1!=workload['count']:
        raise ValueError('incomplete '+name)
    rows=[r for r in raw if r['phase']=='window']
    if set(expected)!={r['id'] for r in rows}:
        raise ValueError('phase mismatch')
    failures=[r for r in raw if r['error']]
    complete=[r for r in rows if not r['error']]
    begin,end=info['start'],info['end']
    duration=(end-begin)/1e9
    if not duration>0 or any(not begin<=r['sent']<=r['first']<=r['last']<=r['done']<=end for r in complete):
        raise ValueError('invalid time order '+name)
    if any(r['tokens']<=0 or r['tokens']>r['limit'] for r in complete):
        raise ValueError('token count '+name)
    if name!='gsm8k_200' and any(r['tokens']!=r['limit'] or r['actual']!=r['prompt'] for r in complete):
        raise ValueError('truncated '+name)
    total=sum(r['tokens'] for r in complete)
    rates=[(r['tokens']-1)*1e9/(r['last']-r['first']) for r in complete
           if r['tokens']>1 and r['last']>r['first']]
    with (point.parent/'server.log').open('rb') as f:
        f.seek(info['log_begin'])
        text=f.read(info['log_end']-info['log_begin']).decode(errors='replace')
    batches=Counter(map(int,re.findall(r'Decode batch.*?#running-req: (\d+)',text)))
    graphs=Counter(re.findall('Decode batch.*?cuda graph: (True|False)',text))
    record=dict(workload=name,arm=arm,measured=len(rows),success=len(complete),failed=len(failures),
                history=len(info['history']),warm=1,timeouts=sum('Timeout' in r['error'] for r in failures),
                output_tokens=total,seconds=duration,tokens_s=total/duration,requests_s=len(complete)/duration,
                median_decode=percentile(rates,.5),decode_valid=len(rates),chunks=sum(r['chunks'] for r in complete),
                ttft_ms=latency([(r['first']-r['sent'])/1e6 for r in complete]),
                e2e_ms=latency([(r['done']-r['sent'])/1e6 for r in complete]),
                arrival_lag_ms=latency([(r['sent']-r['scheduled'])/1e6 for r in complete]),
                batch_histogram=dict(batches),cuda_graph=dict(graphs),
                input_sha256=info['input_sha256'],relative_path=str(point.relative_to(point.parents[1])),
                output_sha256=hashlib.sha256((point/'requests.jsonl').read_bytes()).hexdigest(),
                energy_J=None,avg_W=None,J_per_token=None)
    peak=0
    live=0
    for _,change in sorted([(r['sent'],1) for r in complete]+[(r['done'],-1) for r in complete]):
        live+=change
        peak=max(live,peak)
    record.update(max_inflight=peak,mean_batch=effective_batches(batches))
    if name.startswith('load_c') and peak!=int(name[6:]):
        raise ValueError('client did not reach '+name)
    if name=='report_c1' and peak!=1 or name.startswith('small_') and peak!=2:
        raise ValueError('concurrency mismatch '+str(point))
    if run['mode'] in ('h100-e2e','h100-quick'):
        if not batches or name.startswith('small_') and not batches[2]:
            raise ValueError('batch evidence missing')
    if name=='gsm8k_200':
        correct={r['id']:score(r['response'])==score(r['answer']) for r in complete}
        record.update(accuracy=sum(correct.values())/len(rows),n_correct=sum(correct.values()))
        save(point/'scores.json',correct)
    try:
        with (point/'power.csv').open() as f:
            counters=[dict(rank=int(x['rank']),time_ns=int(x['time_ns']),counter_mJ=int(x['counter_mJ']))
                      for x in csv.DictReader(f) if x['counter_mJ']]
        record.update(energy(counters,[(begin,end)],len(info['gpus'])))
        record.update(avg_W=record['energy_J']/duration,J_per_token=record['energy_J']/total if total else None,
                      counter_samples=len(counters))
    except (ValueError,OSError,KeyError) as error:
        record['energy_error']=str(error)
    if run['machine']=='b300':
        check_run(point.parent,name,arm)
        detail=read(point/'evidence.json')
        record.update(evidence=detail['valid'],raw_replay_shapes=detail['rank_replays'],
                      coverage=detail['coverage'],stock_shapes=detail['standard_by_shape'])
    return record


def effective_batches(histogram):
    total=sum(histogram.values())
    return sum(int(size)*count for size,count in histogram.items())/total if total else None


def delta(a,b):
    return 100*(b/a-1) if a and b else None


def analyze(root):
    root=Path(root)
    run=read(root/'run.json')
    mode=run['mode']
    if not (root/'COMPLETE').exists():
        raise ValueError('incomplete run '+str(root))
    if mode=='h100-quick':
        jobs=[(a,'off',2,['report_c1']+['small_'+str(n) for n in run['config']['small_lengths']]+list(run['config']['trace'])) for a in ('A1','A2')]
    elif mode=='b300-quick':
        jobs=list(matrix('quick'))
    elif mode=='h100-e2e':
        jobs=[]
        for a in ('A1','A2'):
            jobs.append((a+'-c1','off',1,['report_c1']))
            jobs.append((a,'off',2,['small_'+str(n) for n in run['config']['small_lengths']]+list(run['config']['trace'])))
    elif mode=='short':
        jobs=[('probe','off',2,['report_c1'])]
    else:
        jobs=list(matrix('smoke' if mode=='b300-smoke' else 'bench'))
    rows=[]
    prior={}
    pairs=[]
    for name,arm,capacity,tests in jobs:
        folder=root/name
        if not (folder/'PASS').exists():
            raise RuntimeError('missing PASS '+str(folder))
        check_start(folder,arm,capacity)
        for test in tests:
            row=measure(folder/test,run,arm)
            row['round']=name
            if row['failed']:
                raise ValueError(row)
            if test in prior:
                prev=prior.pop(test)
                if row['input_sha256']!=prev['input_sha256'] or row['success']!=prev['success']:
                    raise ValueError('unmatched input')
                pairs.append(dict(name=test,arms=[prev['round'],name],
                    decode_delta_pct=delta(prev['median_decode'],row['median_decode']),
                    throughput_delta_pct=delta(prev['tokens_s'],row['tokens_s']),
                    energy_delta_pct=delta(prev['energy_J'],row['energy_J'])))
            else:
                prior[test]=row
            rows.append(row)
    if prior and mode not in ('short','b300-smoke'):
        raise RuntimeError('incomplete pairs')
    primary=[p['decode_delta_pct'] for p in pairs if p['name']=='report_c1']
    summary=dict(machine=run['machine'],mode=mode,revision=run['revision'],windows=rows,pairs=pairs,
                 measured=sum(x['success'] for x in rows),errors=sum(x['failed'] for x in rows),
                 history=sum(x['history'] for x in rows),warm=sum(x['warm'] for x in rows),
                 primary_delta_median_pct=percentile(primary,.5),
                 primary_delta_stdev_pct=stats.stdev(primary) if len(primary)>1 else None)
    for group in sorted({r['arm'] for r in rows}):
        vals=[r['median_decode'] for r in rows if r['arm']==group and r['workload']=='report_c1']
        if vals:
            summary[group]=dict(median_of_medians=stats.median(vals),min=min(vals),max=max(vals))
    save(root/'metrics.json',summary)
    with (root/'rounds.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    def fmt(x):
        return '—' if x is None else f'{x:.2f}'
    lines=['# '+mode,'',f"正式 {summary['measured']}，失败 {summary['errors']}，历史 {summary['history']}，预热 {summary['warm']}。",
           '',f"模型 {Path(run['model']).name}，revision `{run['revision']}`。",'',
           '|轮次|请求集|成功/失败|窗口 s|输出 tokens|窗口 tok/s|单请求 decode 中位数 tok/s|TTFT P95 ms|E2E P95 ms|总 J|平均 W|J/token|',
           '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append('|'.join(['',r['round'],r['workload'],f"{r['success']}/{r['failed']}",
            fmt(r['seconds']),str(r['output_tokens']),fmt(r['tokens_s']),fmt(r['median_decode']),
            fmt(r['ttft_ms']['p95']),fmt(r['e2e_ms']['p95']),fmt(r['energy_J']),fmt(r['avg_W']),fmt(r['J_per_token']),'']))
    lines+=['','每行原始文件见轮次目录下对应请求集的 requests.jsonl、power.csv 和 window.json。窗口含回放空闲和排空，排除预热与历史。服务端计数配合客户端首尾有效块计算 (tokens−1)/时间差，合并流块可使区间偏短。']
    if mode in ('h100-e2e','h100-quick'):
        lines+=['','两轮均关闭插件。Qwen3-8B 使用 TP1、YaRN 4× 和 131072 上下文。轨迹匿名页输入复原，按原计划到达。']
    if mode.endswith('-quick'):
        lines+=['','快速验证。每个点只截取冻结请求集的前缀，B600 和 H60 保留起始等待及前两次到达；仅做端到端流程和测量验证。']
    if mode=='b300-quick':
        lines+=['','单请求窗口在独立服务上测量。并发 2、4、8、12、16 在共用容量上测量，按在途峰值及实际服务批次判读。']
    if mode in ('b300-all','b300-bench'):
        lines+=['','近似复现。PR #35 早期基线 633/823 tok/s，后续 ON 824。合并版使用五对重启和替代提示，采用客户端估计。']
    if mode=='b300-quick':
        lines+=['','|轮次|GSM8K|单请求或多并发|实际客户端峰值|图路由覆盖率|',
                '|---|---|---|---|---|']
        for row in rows:
            acc=row.get('accuracy')
            lines.append('|'.join(['',row['round'],fmt(acc),row['workload'],
                                  str(row['max_inflight']),fmt(row.get('coverage')),'']))
    for p in pairs:
        lines+=['',f"{p['arms'][0]} → {p['arms'][1]} · {p['name']} · decode {fmt(p['decode_delta_pct'])}% · 窗口吞吐 {fmt(p['throughput_delta_pct'])}% · 能耗 {fmt(p['energy_delta_pct'])}%"]
    (root/'report.md').write_text('\n'.join(lines)+'\n')
    print(root,summary['measured'],summary['errors'],summary['primary_delta_median_pct'])
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',type=Path)
    parser.add_argument('--mode',default='h100-quick' if os.environ['MACHINE']=='h100' else 'b300-quick')
    args=parser.parse_args()
    if args.input:
        root=args.input
    else:
        parent=Path(os.environ['RESULTS'])/os.environ['MACHINE']
        root=max(d.parent for d in parent.glob('*-'+args.mode+'/COMPLETE'))
    analyze(root)
