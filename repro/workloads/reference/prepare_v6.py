from pathlib import Path as P
import os,sys,hashlib,json
local=P(__file__).resolve().parent
src=(local/'replay1h.py').read_text()
src=src.replace('Real-time 0625_load. Zero seeded history and 195 live calls,','One-hour V6 real-time paired replay,')
src=src[:src.index('assert hashlib.sha256')] + """settings={'H60_0622':('6a3b1e118fd1fc7a2a6af0d5b2f397146c194ca73bc16a372a3d3210f581923b',1782102480000,45,142,250174,97917,9192960,396032),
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
""" + src[src.index('fmt=lambda r:'):]
src=src.replace('len(records)==195','len(records)==len(live)').replace('    for r in hist:await call(r,None)','    for r in hist:\n            for rank,dev in enumerate(devs):\n                require({p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(dev)}==set(groups[rank]),"GPU ownership changed during history")\n            await call(r,None)')
for run in ('H60_0622','B60_0705'):
    sub=local/run
    (sub/'replay1h.py').write_text(src)
    rows=[json.loads(z) for z in (sub/'replay.jsonl').read_bytes().splitlines()]
    h=sum(x['fresh']+x['decode']for x in rows if x['phase']=='history')
    a=sum(x['fresh']+x['decode']for x in rows)
    print(run,'hist',h,'all',a)
    (sub/'points.txt').write_text(','.join(str(i) for i in (h,a) if i>0)+'\n')
    (sub/'meter7200.py').write_bytes((local/'meter7200.py').read_bytes())
    compile(src,str(sub/'replay1h.py'),'exec')
