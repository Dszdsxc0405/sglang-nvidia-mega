"""One-hour V6 real-time paired replay, with vLLM HTTP streaming."""
import sys,os,time,asyncio,json,hashlib,collections,dataclasses
from pathlib import Path
import aiohttp
from mpk_vllm.trace import prompt
from mpk_vllm.constants import require
from mpk_vllm.cli import NAME
root=Path(os.environ['MK'])/'scripts/agent_tp2_hybrid_600'
sys.path.insert(0,str(root))
from types import SimpleNamespace
from meter7200 import Meter
from policy import SEC
import pynvml as nv
d=Path(sys.argv[1])
base=Path(__file__).parent
data=list(map(json.loads,(base/'replay.jsonl').read_bytes().splitlines()))
summary=json.loads((base/'summary.json').read_bytes())
settings={'H60_0622':('6a3b1e118fd1fc7a2a6af0d5b2f397146c194ca73bc16a372a3d3210f581923b',1782102480000,45,142,250174,97917,9192960,396032),
          'B60_0705':('6f2a390759ace39c67ab099a2e579c0e634b939ea2c127d4ea0dfe35c12eb7a4',1783205286963,0,124,411319,115885,7568896,531072)}
expected_hash,ms,prior,count,fresh,out,hit,kv=settings[base.name]
assert hashlib.sha256((base/'replay.jsonl').read_bytes()).hexdigest()==expected_hash
assert summary['plan']==base.name and summary['start_unix_ms']==ms
START=ms*1000000
LENGTH=summary['window_ms']*1000000
rows=[SimpleNamespace(**r,rid=r['order']-1,arrival=r['relative_ms']*1000000) for r in data]
hist=rows[:prior];live=rows[prior:]
sha=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
assert len(live)==count and len(hist)==prior and LENGTH==3600*SEC
assert [r.rid for r in rows]==list(range(len(rows)))
assert all(r.arrival_ms*1000000-START==r.arrival for r in rows)
assert all(r.phase=='history' and r.arrival<0 and r.end_ms<=ms for r in hist)
assert all(r.phase=='window' and 0<=r.arrival<LENGTH for r in live)
assert all(x.arrival<=y.arrival for x,y in zip(rows,rows[1:]))
assert (sum(x.fresh for x in live),sum(x.output for x in live),sum(x.reuse for x in live))==(fresh,out,hit)
assert sum((x.fresh+x.output+63)//64*64 for x in rows)==kv<=800000
assert all(x.prompt+x.output<=131072 and x.output>0 for x in rows)
assert len({x.sid for x in live})==summary['window']['sessions']<=4
import csv
with (base/'source_requests.csv').open(encoding='utf-8-sig',newline='')as raw:
    recs=list(csv.DictReader(raw))
assert len(recs)==count
for x,c in zip(live,recs):
    assert (x.step,x.arrival_ms,x.end_ms,x.prompt,x.output)==(int(c['step'])+1,int(c['start_ms']),int(c['end_ms']),int(c['prompt_tokens']),int(c['completion_tokens']))
fmt=lambda r:json.dumps({"model":NAME,"prompt":prompt(vars(r)),"temperature":0,
    "max_tokens":r.output,"ignore_eos":True,"return_token_ids":True,"stream":True,"stream_options":{"include_usage":True},
    "add_special_tokens":False},separators=(',',':')).encode()
payload={r.rid:fmt(r) for r in rows}
inputs={i:json.loads(y)['prompt']for i,y in payload.items()}
payload_sha=hashlib.sha256(b''.join(payload.values())).hexdigest()
print(sha,payload_sha,flush=True)
if '--dry' in sys.argv:
    seen=set()
    for r in rows:
        prev=b'';hit=0;ids=inputs[r.rid]
        assert len(ids)==r.prompt and r.prompt+r.output<=131072
        import struct
        for i in range(0,len(ids)-63,64):
            prev=hashlib.sha256(prev+struct.pack('<64I',*ids[i:i+64])).digest()
            if prev in seen and i+64<len(ids):hit+=64
            seen.add(prev)
        assert hit==r.reuse,(r.rid,r.reuse,hit)
    (base/'input-hash.json').write_text(json.dumps(dict(sha=sha,payload_sha=payload_sha,requests=len(inputs),pages=len(seen))))
    print('VALIDATED',len(inputs),len(seen))
    sys.exit()
expected=json.loads((base/'input-hash.json').read_bytes())
assert expected['sha']==sha and expected['payload_sha']==payload_sha
def save(name,val):
    (d/name).write_text(json.dumps(val,indent=2))
def line(event,**kw):
    record=dict(event=event,ns=time.monotonic_ns(),unix_ns=time.time_ns(),**kw)
    with (d/"requests.jsonl").open("a") as f:f.write(json.dumps(record)+"\n")
    print(event,kw.get("phase",""),kw.get("rid",""),kw.get("ttft_ms",""),kw.get("cache",""),flush=True)
async def main():
    require(not (d/'requests.jsonl').exists(),"folder reused")
    assert (d/"worker-0.jsonl").is_file() and (d/"worker-1.jsonl").is_file()
    nv.nvmlInit()
    devs=[nv.nvmlDeviceGetHandleByIndex(i)for i in (0,1)]
    groups=[[p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(h)] for h in devs]
    pids=set(sum(groups,[]))
    require(all(groups),"no GPU service")
    for pid in pids:
        require(os.getsid(pid)==int((d/'pid').read_text()),"unrelated GPU process "+str(pid))
    save("trace.json",data)
    import gzip
    with gzip.open(d/'inputs.jsonl.gz','wt',encoding='utf8',compresslevel=1)as g:
        for r in rows:
            print(json.dumps(dict(rid=r.rid,sid=r.sid,step=r.step,prompt_token_ids=inputs[r.rid]),separators=(',',':')),file=g)
    arrivals=collections.defaultdict(list)
    for r in live:arrivals[r.sid].append(r)
    async with aiohttp.ClientSession(read_bufsize=4194304,timeout=aiohttp.ClientTimeout(total=600),trust_env=False)as session:
        records=[]
        async def call(r,origin):
            phase="window" if origin is not None else "history"
            target=origin+r.arrival if origin is not None else time.monotonic_ns()
            await asyncio.sleep(max(0,(target-time.monotonic_ns())/SEC))
            if origin is not None and meter.error:raise meter.error
            begin=time.monotonic_ns()
            first=last=usage=None
            text_digest=hashlib.sha256()
            chunks=[]
            outids=[];strings=[];timestamp=[];finish=None;resp_id=None;input_confirmed=False

            async with session.post("http://127.0.0.1:18582/v1/completions",data=payload[r.rid],
                      headers={"Content-Type":"application/json"}) as resp:
                if resp.status!=200:raise RuntimeError((resp.status,(await resp.text())[:512]))
                async for raw in resp.content:
                    if not raw.startswith(b'data:'):continue
                    raw=raw[5:].strip()
                    if raw==b'[DONE]':break
                    msg=json.loads(raw)
                    if msg.get("error"):raise RuntimeError(str(msg['error'])[:500])
                    if msg.get("choices"):
                        now=time.monotonic_ns()
                        choice=msg['choices'][0]
                        resp_id=msg['id']
                        if choice.get('prompt_token_ids') is not None:
                            require(choice['prompt_token_ids']==inputs[r.rid],f'bad prompt {r.rid}')
                            input_confirmed=True
                        vals=choice.get('token_ids') or []
                        strings.append(choice['text'])
                        text_digest.update(choice['text'].encode())
                        if choice.get('finish_reason'):finish=choice['finish_reason']
                        if not vals:continue
                        outids.extend(vals);timestamp.extend([now]*len(vals))
                        if not first:first=now
                        last=now
                        chunks.append(now)

                    if msg.get('usage'):usage=msg['usage']
            end=time.monotonic_ns()
            require(usage and first,"stream missing usage / tokens")
            hit=(usage.get('prompt_tokens_details')or{}).get('cached_tokens',0)
            rec=dict(phase=phase,rid=r.rid,window_no=r.window_no,sid=r.sid,step=r.step,turn=r.turn,trigger=r.trigger,offset_ms=r.relative_ms,arrival_ns=target,dispatch_ns=begin,
                first_ns=first,last_ns=last,end_ns=end,prompt=r.prompt,output=r.output,reuse=r.reuse,cache=hit,
                ttft_ms=(first-target)/1e6,e2e_ms=(end-target)/1e6,dispatch_slip_ms=(begin-target)/1e6,
                tpot_ms=(last-first)/max(1,r.output-1)/1e6,chunks=len(chunks),digest=text_digest.hexdigest(),usage=usage)
            require(len(outids)==r.output and all(0<=t<151936 for t in outids),'incomplete token ids')
            rec.update(input_confirmed=input_confirmed,finish_reason=finish,returned_ids=len(outids))
            with (d/'tokens.jsonl').open('a',encoding='utf-8')as f:
                print(json.dumps(dict(phase=phase,rid=r.rid,sid=r.sid,step=r.step,prompt=r.prompt,reuse=hit,output=r.output,
                         response_id=resp_id,finish=finish,token_ids=outids,text=''.join(strings),token_monotonic_ns=timestamp),ensure_ascii=False),file=f)
            line("done",**rec)
            with (d/"chunks.jsonl").open('a')as f:f.write(json.dumps([r.rid,chunks])+'\n')
            require(usage["completion_tokens"]==r.output and usage["prompt_tokens"]==r.prompt,"bad length")
            require(hit==r.reuse,f"prefix mismatch rid={r.rid}: {hit} vs {r.reuse}")
            if phase=="window":records.append(rec)
        for r in hist:
            for rank,dev in enumerate(devs):
                require({p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(dev)}==set(groups[rank]),"GPU ownership changed during history")
            await call(r,None)
        print('HISTORY_OK',time.time(),flush=True)
        start=time.monotonic_ns()+5*SEC
        end=start+LENGTH
        save('setup.json',dict(pids=groups,devices=[nv.nvmlDeviceGetUUID(h) for h in devs],start_ns=start,
            end_ns=end,sha=sha,payload_sha=payload_sha,prior=len(hist),live=len(live),slice_start=START))
        meter=Meter(nv,devs,pids,d/"power.csv",start,LENGTH)
        meter.guard();meter.start()
        async def runone(seq):
            for r in seq:
                if meter.error:raise meter.error
                await call(r,start)
        async def boundaries():
            for key,target in (("start",start),("stop",end)):
                await asyncio.sleep(max(0,(target-time.monotonic_ns())/SEC))
                line(key,boundary=target)
        try:
            async def watchdog():
                while time.monotonic_ns()<end:
                    if meter.error:raise meter.error
                    await asyncio.sleep(min(3,max(0,(end-time.monotonic_ns())/SEC)))
            await asyncio.gather(boundaries(),watchdog(),*(runone(seq)for seq in arrivals.values()))
            final=max(rec["end_ns"]for rec in records)
            energy=meter.finish(final)
        finally:
            meter.stop.set()
        require(len(records)==len(live),"incomplete")
        save("result.json",dict(sha=sha,payload_sha=payload_sha,start_ns=start,end_ns=end,energy=energy,requests=records))
        print("COMPLETE",energy,flush=True)
    nv.nvmlShutdown()
asyncio.run(main())
