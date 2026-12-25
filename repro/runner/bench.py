# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import sys
import asyncio
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import aiohttp

from integration.power import Meter
from integration.replay import load_plan
from runner.service import B300,base,command,launch,port

machine=os.environ['MACHINE']
results=Path(os.environ['RESULTS'])
frozen=Path('manifests')/machine
clock=time.monotonic_ns
cfg=json.loads(Path('configs/workloads.json').read_text())
index=json.loads((frozen/'index.json').read_text())
traces=cfg['trace']
quick=json.loads(Path('configs/quick.json').read_text())
small=[f'small_{n}' for n in cfg['small_lengths']]


def save(file,data):
    file.write_text(json.dumps(data,indent=2,ensure_ascii=False))


def rows(name):
    data=(frozen/(name+'.jsonl')).read_bytes()
    if hashlib.sha256(data).hexdigest()!=index['workloads'][name]['sha256']:
        raise ValueError(name+' input changed')
    items=[json.loads(line) for line in data.splitlines()]
    if name in traces:
        p=load_plan(Path('workloads')/name/traces[name],cfg['context'])
        if p.source_sha256!=index[name]['source_sha256']:
            raise ValueError('source changed')
        for x,r in zip(items,p.history+p.window,strict=True):
            if x['input_sha256']!=r.input_sha256 or x['request_id']!=r.request_id:
                raise ValueError(x['id'])
            x['input_ids']=r.input_ids
    return items


async def request(client, item, scheduled=None,timeout=1200):
    chat='answer' in item
    params=dict(temperature=0,max_new_tokens=item['output'],ignore_eos=True)
    payload=dict(input_ids=item.get('input_ids'),sampling_params=params,stream=True)
    endpoint='/generate'
    if chat:
        endpoint='/v1/chat/completions'
        payload=dict(model=os.environ['MODEL_PATH'],messages=[dict(role='user',content=item['text'])],
              temperature=0,max_tokens=item['output'],stream=True,stream_options={'include_usage':True},
              stop=['Question','Assistant:','<|separator|>'],chat_template_kwargs={'thinking':False})
    rec=dict(id=item['id'],phase=item.get('phase','window'),scheduled=scheduled,
             prompt=item['prompt'],limit=item['output'],sent=clock(),first=None,last=None,
             tokens=0,chunks=0,error=None,done=None,token_source='server')
    text=''
    done=False
    token_ids=[]
    try:
        async with client.post(base+endpoint,json=payload,timeout=aiohttp.ClientTimeout(total=timeout)) as res:
            if res.status!=200:
                raise RuntimeError(f'HTTP {res.status} '+(await res.text())[:400])
            async for line in res.content:
                if not line.startswith(b'data:'):
                    continue
                if line.strip()==b'data: [DONE]':
                    done=True
                    break
                now=clock()
                obj=json.loads(line[5:])
                if 'error' in obj:
                    raise RuntimeError(str(obj['error']))
                if chat:
                    if obj.get('usage'):
                        rec.update(tokens=obj['usage']['completion_tokens'],actual=obj['usage']['prompt_tokens'])
                    if not obj['choices']:
                        continue
                    delta=obj['choices'][0]['delta']
                    chunk=delta.get('content') or delta.get('reasoning_content') or ''
                    text+=chunk
                else:
                    info=obj['meta_info']
                    if (info.get('finish_reason') or {}).get('type')=='abort':
                        raise RuntimeError(str(info['finish_reason']))
                    rec.update(tokens=info['completion_tokens'],actual=info['prompt_tokens'],
                               cached=info.get('cached_tokens'))
                    chunk=obj.get('output_ids',[])[len(token_ids):]
                    token_ids.extend(chunk)
                    text=obj.get('text','')
                if chunk:
                    rec['first']=rec['first'] or now
                    rec['last']=now
                    rec['chunks']+=1
            rec['done']=clock()
            if not done or not rec['first'] or not rec['tokens']:
                raise ValueError('incomplete stream')
            if chat:
                rec.update(response=text,answer=item['answer'])
            else:
                if rec['tokens']!=item['output'] or len(token_ids)!=rec['tokens'] or rec['actual']!=rec['prompt']:
                    raise ValueError('input/output mismatch')
                rec['output_ids']=token_ids
    except Exception as err:
        rec.update(error=type(err).__name__+' '+str(err),done=clock())
    return rec


async def run_point(client,root,name,capacity,short=False):
    out=root/name
    out.mkdir()
    if name.startswith('load_c'):
        if int(name[6:])>capacity:
            raise RuntimeError('capacity mismatch')
        items=rows('report_c1')
    elif name=='probe':
        items=rows('report_c1')[:capacity]
    else:
        items=rows(name)
    if short=='quick':
        if name in traces:
            stop=quick['duration_s'][name]*10**9
            live=[x for x in items if x['phase']=='window' and 0<=x['arrival_ns']<stop]
            sessions={x['sid'] for x in live}
            items=[x for x in items if x['phase']=='history' and x['sid'] in sessions]+live
            if len(live)!=2:
                raise ValueError('wrong trace prefix')
        else:
            count=quick.get(name,quick['small'] if name.startswith('small_') else
                            quick['load'] if name.startswith('load_c') else quick['gsm'])
            items=items[:count]
    elif short:
        items=[dict(items[0],output=12)]
    uuids=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader',
            '-i',os.environ['GPU_LIST']],text=True).splitlines()
    meter=Meter(uuids,out,poll_seconds=.05,energy_seconds=.1)
    async with client.post(base+'/flush_cache') as res:
        if res.status!=200:
            raise RuntimeError(await res.text())
    print(time.strftime('%FT%T'),out,'starting',len(items),flush=True)
    log=(out/'requests.jsonl').open('w',buffering=1)
    log_server=root/'server.log'
    try:
        lock=asyncio.Semaphore(capacity)
        async def send(r,planned=None):
            async with lock:
                meter.check()
                rec=await request(client,r,planned)
                log.write(json.dumps(rec,ensure_ascii=False)+'\n')
                if rec['error']:
                    raise RuntimeError((r['id'],rec['error']))
        warm=dict(id='warm',phase='warm',input_ids=[1010,1234,5678],prompt=3,output=16)
        await send(warm)
        history=[r for r in items if r.get('phase')=='history']
        for r in history:
            await send(r)
        measured=[r for r in items if r.get('phase')!='history']
        fixed=index[name]['duration_ns'] if name in traces else 0
        if short=='quick' and name in traces:
            fixed=quick['duration_s'][name]*10**9
        begin=clock()+200000000
        meter.start(begin,begin+fixed)
        offset=log_server.stat().st_size
        async def session(group):
            for r in group:
                planned=begin+r.get('arrival_ns',0)
                await asyncio.sleep(max(0,(planned-clock())/1e9))
                await send(r,planned)
        if name in traces:
            groups={}
            for r in measured:
                groups.setdefault(r['sid'],[]).append(r)
        else:
            sessions=1 if name=="report_c1" else capacity
            if name.startswith('load_c'):
                sessions=int(name[6:])
            if name.startswith('small_'):
                sessions=2
            groups={i:measured[i::sessions] for i in range(sessions)}
        await asyncio.gather(*(session(group) for group in groups.values()))
        await asyncio.sleep(max(0,(begin+fixed-clock())/1e9))
        end=clock()
        meter.finish(end)
        save(out/'window.json',dict(start=begin,end=end,seconds=(end-begin)/1e9,
            expected=[r['id'] for r in measured],history=[r['id'] for r in history],
            scale=1,gpus=uuids,log_begin=offset,log_end=log_server.stat().st_size,
            input_sha256=index['workloads']['report_c1' if name.startswith('load_c') or name=='probe' else name]['sha256'],capacity=capacity))
        print(time.strftime('%FT%T'),name,len(measured),'ok',flush=True)
    finally:
        meter.close()
        log.close()


async def serve(path,arm,capacity,names,short=False):
    from runner.gate import check_start,check_run,slots
    path.mkdir()
    cmd=command(arm=='on',capacity,port,slots() if arm=='on' else ())
    with launch(path,cmd):
        check_start(path,arm,capacity)
        async with aiohttp.ClientSession() as client:
            for name in names:
                await run_point(client,path,name,capacity,short)
                check_run(path,name,arm)
                if name=='gsm8k_200':
                    accepted(path/name/'requests.jsonl',quick['gsm'] if short=='quick' else 200)
    if B300:
        from runner.gate import activation
        activation((path/'server.log').read_text(),arm,capacity)
        for name in names:
            check_run(path,name,arm)
    (path/'PASS').touch()


def smoke_config():
    return dict(revision=index['revision'],inputs=index['workloads'],gpu=os.environ['GPU_LIST'],
                path=os.environ['MODEL_PATH'],sources=json.loads(Path('manifests/sources.json').read_text()),
                host=os.uname().nodename,lock=hashlib.sha256(Path('env/b300.lock').read_bytes()).hexdigest(),
                runner={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path('runner').glob('*.py'))})


def accepted(log,total=200):
    windows=[json.loads(x) for x in log.read_text().splitlines()]
    if len(windows)!=total+1 or len({x['id'] for x in windows})!=total+1 or any(r['error'] for r in windows):
        raise RuntimeError('incomplete GSM8K')
    from analysis.report import score
    marks=[]
    for r in windows:
        if r['phase']=='window':
            marks.append(dict(id=r['id'],pred=score(r['response']),label=score(r['answer'])))
    if len(marks)!=total:
        raise ValueError('GSM denominator')
    correct=sum(x['pred']==x['label'] for x in marks)
    report=dict(correct=correct,total=total,accuracy=correct/total,threshold=.85,marks=marks)
    save(log.parent/'grade.json',report)
    if report['accuracy']<=.85:
        raise RuntimeError('GSM8K threshold missed '+str(log))
    return correct


async def b300(mode,root):
    from runner.plan import matrix
    from runner.gate import compare_pair
    smoke=results/'b300'/'accepted.json'
    from data.fetch.assets import assert_verified
    assert_verified()
    from runner.plan import comparison
    from runner.gate import slots
    for width in (1,2,4,8,12,16):
        comparison(width,slots())
    if mode=='b300-quick':
        marks={}
        for key,arm,width,names in matrix('quick'):
            await serve(root/key,arm,width,names,'quick')
            if arm=='on':
                compare_pair(root/key.replace('-on','-off'),root/key)
            if 'gsm8k_200' in names:
                marks[arm]=accepted(root/key/'gsm8k_200/requests.jsonl',quick['gsm'])
        save(root/'quality.json',marks)
        if marks['on']<marks['off']:
            raise RuntimeError('paired correctness drop')
        return
    if mode!='b300-bench':
        smoke.unlink(missing_ok=True)
        marks={}
        for key,arm,width,names in matrix('smoke'):
            await serve(root/key,arm,width,names)
            if 'gsm8k_200' in names:
                marks[key]=accepted(root/key/'gsm8k_200/requests.jsonl')
        for width in (1,2,12,16):
            compare_pair(root/f'check-{width}-off',root/f'check-{width}-on')
        for width in (12,16):
            if marks[f'check-{width}-on']<marks[f'check-{width}-off']:
                raise RuntimeError(f'GSM8K dropped at c{width}: {marks}')
        save(root/'quality.json',marks)
        tmp=root/'accepted.tmp'
        save(tmp,dict(fingerprint=smoke_config(),source=root.name,marks=marks))
        tmp.replace(smoke)
        if mode=='b300-smoke':
            return
    record=json.loads(smoke.read_text())
    if record['fingerprint']!=smoke_config():
        raise RuntimeError('Run b300-smoke on this machine first')
    proof=smoke.parent/record['source']
    for key,arm,width,names in matrix('smoke'):
        if not (proof/key/'PASS').exists():
            raise RuntimeError('missing probe '+key)
        if width>=12:
            if accepted(proof/key/'gsm8k_200/requests.jsonl')!=record['marks'][key]:
                raise RuntimeError('score changed')
        if arm=='on':
            compare_pair(proof/(key.removesuffix('on')+'off'),proof/key)
    save(root/'checked.json',record)
    for key,arm,width,names in matrix('bench'):
        await serve(root/key,arm,width,names)
        if arm=='on':
            compare_pair(root/(key.removesuffix('on')+'off'),root/key)


async def main(mode):
    root=results/machine/(time.strftime('%Y%m%dT%H%M%S')+'-'+mode)
    root.mkdir(parents=True)
    print(root,flush=True)
    import platform
    info=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),python=sys.executable,
              os=platform.platform(),model_revision=index['revision'],machine=machine,
              workloads=cfg,off_plugin=not B300)
    for label,cmd in {'gpu':['nvidia-smi','-q'],'fabric':['nvidia-smi','topo','-m'],
                      'cpu':['lscpu'],'memory':['free','-h'],'runtime':['nvcc','--version']}.items():
        proc=subprocess.run(cmd,text=True,capture_output=True)
        info[label]=dict(code=proc.returncode,stdout=proc.stdout,stderr=proc.stderr)
    save(root/'system.json',info)
    save(root/'run.json',dict(mode=mode,machine=machine,model=os.environ['MODEL_PATH' if B300 else 'H_MODEL'],
        revision=index['revision'],config=cfg,requests=index['workloads'],gpu=os.environ['GPU_LIST'],
        versions=subprocess.check_output(['uv','pip','freeze'],text=True).splitlines()))
    if mode=='h100-quick':
        for a in ('A1','A2'):
            await serve(root/a,'off',2,['report_c1',*small,*traces],'quick')
    elif mode=='short':
        await serve(root/'probe','off',2,['report_c1'],True)
    elif mode=='h100-e2e':
        for a in ['A1','A2']:
            await serve(root/(a+'-c1'),'off',1,['report_c1'])
            await serve(root/a,'off',2,[*small,*traces])
    else:
        await b300(mode,root)
    (root/'COMPLETE').touch()
    print('COMPLETE',root,flush=True)


if __name__=='__main__':
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    asyncio.run(main(os.sys.argv[1]))
