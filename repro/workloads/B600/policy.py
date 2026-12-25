"""One TP2 scheduling policy. Executable on CPU alone. All clock values in ns."""
import csv
import hashlib
import json
from collections import deque, Counter
from dataclasses import dataclass, asdict
from pathlib import Path
from time import monotonic_ns, sleep

ROOT = Path(__file__).resolve().parent
PAGE, LANES, D_BURST, CAP = 256, 4, 4, 106496
MS, SEC = 10**6, 10**9
BUCKETS = (8192, 32768, CAP)
BATCHES = (1, 2, 4)
# All prior branches stay allocated. No spare capacity counted as requested tokens.
POOLS = {"A": 1664, "B": 3200}
WINDOW = {"A": 7200 * SEC, "B": 10800 * SEC}
VOCAB = 151936
P_MICRO = 16
P_TILES = (16, 32, 64, 128, PAGE)
def require(ok, message):
    if not ok:
        raise ValueError(message)

@dataclass(frozen=True)
class Call:
    rid: int
    sid: str
    step: int
    turn: int
    tool: bool
    arrival: int
    gap: int
    prompt: int
    output: int
    reuse: int
    ref: int
    pages: tuple
    @property
    def fresh(self):
        return self.prompt - self.reuse
    @property
    def new(self):
        return len(self.pages) - self.reuse // PAGE

def trace(key, *, budget=None, path=None):
    cap = POOLS[key] if budget is None else budget
    rows, history, end, turns = [], {}, {}, {}
    cursor = 0
    with (path or ROOT/'traces'/f'{key}.csv').open(encoding='utf-8-sig', newline='') as f:
        for rid, d in enumerate(csv.DictReader(f)):
            sid = d['会话编号']
            step, turn = int(d['会话内调用序号']), int(d['用户轮次'])
            tool = d['触发来源'] == '工具返回'
            require(tool or d['触发来源'] == '用户发起', 'unknown origin')
            ts = int(d['相对窗口起点毫秒'])*MS
            gap = int(d['距上次调用结束毫秒'] or 0)*MS
            p, o, h = map(int, (d['完整输入token'],d['输出token'],d['复用的整页token位']))
            ref = int(d['匹配前缀来源调用序号'])
            require(0 <= ts < WINDOW[key] and (not rows or ts >= rows[-1].arrival), 'arrival order')
            require(0 <= h < p and h % PAGE == 0 and o >= 1 and p + o <= CAP, 'context or prefix')
            chain = history.setdefault(sid, [])
            require(step == len(chain)+1 and 0 <= ref < step, 'invalid ancestry')
            require(turn == turns.get(sid, 0) + int(not tool) and turn > 0, 'turn order')
            turns[sid] = turn
            require(gap >= 0 and (not chain or end[sid] + gap == ts), 'invalid gateway gap')
            end[sid] = ts+(int(d['网关结束Unix毫秒'])-int(d['网关到达Unix毫秒']))*MS
            shared = ()
            if h:
                require(ref > 0 and chain[ref-1].prompt >= h, 'reuse crosses source input')
                shared = chain[ref-1].pages[:h//PAGE]
            n = (p+o+PAGE-1)//PAGE - len(shared)
            require(n == int(d['新增页数']) and cursor+n == int(d['累计页数']), 'page ledger mismatch')
            require(cursor+n <= cap, f'{key}: need >{cap} pages. No eviction, truncation or offload.')
            pages = shared + tuple(range(cursor, cursor+n))
            c = Call(rid,sid,step,turn,tool,ts,gap,p,o,h,ref,pages)
            cursor += n
            chain.append(c)
            rows.append(c)
    require(rows, 'empty trace')
    return tuple(rows)

def digest(rows):
    return hashlib.sha256(json.dumps([asdict(r) for r in rows],sort_keys=True).encode()).hexdigest()

def workload(rows):
    pages = sum(r.new for r in rows)
    return dict(sessions=len(set(r.sid for r in rows)), turns=sum(not r.tool for r in rows),
        calls=len(rows), input=sum(r.prompt for r in rows), reuse=sum(r.reuse for r in rows),
        prefill=sum(r.fresh for r in rows), output=sum(r.output for r in rows),
        decode=sum(r.output-1 for r in rows), pages=pages, kv_GiB_per_gpu=pages*18/1024,
        longest=max(r.prompt+r.output for r in rows), plan_sha256=digest(rows))

def tiles(begin, count):
    """One private page. Final physical tile may have at most 15 inactive rows."""
    require(begin % PAGE == 0 and 1 <= count <= PAGE, 'P must own a page')
    while count:
        size = max(t for t in P_TILES if t <= max(P_MICRO, count))
        take = min(count, size)
        yield begin, take, size
        begin += take
        count -= take

@dataclass(frozen=True)
class Action:
    phase: str
    ids: tuple
    positions: tuple
    count: int
    feedback: tuple = ()
    def verify(self, rows):
        b = len(self.ids)
        require(b == len(self.positions) and len({rows[i].sid for i in self.ids}) == b, 'bad batch')
        if self.phase == 'P':
            r = rows[self.ids[0]]
            pos, = self.positions
            require(b == 1 and not self.feedback and pos % PAGE == 0 and r.reuse <= pos < r.prompt
                    and self.count == min(PAGE,r.prompt-pos), 'unsafe P')
        else:
            require(self.phase == 'D' and b in BATCHES and len(self.feedback)==b and self.count == 1, 'bad D')
            for i, p, token in zip(self.ids,self.positions,self.feedback):
                require(rows[i].prompt <= p < rows[i].prompt + rows[i].output - 1 and 0 <= token < VOCAB, 'unsafe D')
    @property
    def bucket(self):
        return next(u for u in BUCKETS if max(self.positions)+self.count <= u)

class RealClock:
    def __init__(self, start):
        self.start = start
    def now(self):
        return monotonic_ns()-self.start
    def until(self, t):
        while (dt := t-self.now()) > 0:
            sleep(dt/SEC)

class VirtualClock:
    def __init__(self):
        self.t = 0
    def now(self):
        return self.t
    def until(self,t):
        self.t = max(self.t,t)

def replay(rows, window, execute, clock, mode='fixed', event=lambda rec: None, idle=None):
    """execute returns one sampled id per row, after both ranks finish. No graph fallback."""
    require(mode in ('fixed','causal'), 'unknown release clock')
    future, waiting, active, d, p = {}, [], set(), deque(), deque()
    for r in rows:
        future.setdefault(r.sid,deque()).append(r.rid)
    eligible = {q[0]: rows[q[0]].arrival for q in future.values()}
    pos = [r.reuse for r in rows]
    prev = [None]*len(rows)
    reports = {}
    done = []
    issued, emitted, planned, served = Counter(), Counter(), Counter(), Counter()
    run_ns = idle_ns = d_run = reserved = pad = 0
    ticks = Counter()
    while len(done) < len(rows):
        t = clock.now()
        for i in sorted([i for i, at in eligible.items() if at <= t], key=lambda i:(eligible[i],i)):
            r = rows[i]
            ready = eligible.pop(i)
            ts = ready if mode == 'causal' and r.tool else r.arrival
            reports[i] = dict(rid=i,sid=r.sid,step=r.step,turn=r.turn,tool=r.tool,
                trace_ns=r.arrival,arrival_ns=ts,ready_ns=ready,prompt=r.prompt,
                output=r.output,reuse=r.reuse,new_pages=r.new)
            waiting.append(i)
        while waiting and len(active) < LANES:
            i = waiting.pop(0)
            active.add(i)
            p.append(i)
            reserved += rows[i].new
            reports[i].update(admit_ns=t,retained_pages=reserved)
        if not active:
            require(eligible, 'scheduler deadlock')
            target = min(eligible.values())
            if idle is not None:
                idle(target)
            clock.until(target)
            idle_ns += max(0,min(target,window)-t)
            event(dict(kind='idle',start_ns=t,stop_ns=clock.now(),until_ns=target))
            continue
        jobs = []
        if p and (not d or d_run >= D_BURST):
            i = p.popleft()
            n = min(PAGE,rows[i].prompt-pos[i])
            jobs.append(Action('P',(i,),(pos[i],),n))
            pad += (-n)%P_MICRO
            d_run = 0
        else:
            # Visit every active decoder once in this round, with exact-size graphs.
            # A live batch of three becomes 2 + 1, rotate the first row next time.
            tmp = list(d)
            d.clear()
            if len(tmp)==3:
                tmp = tmp[1:]+tmp[:1]
            while tmp:
                b = max(b for b in BATCHES if b<=len(tmp))
                batch = tuple(tmp[:b])
                tmp = tmp[b:]
                jobs.append(Action('D',batch,tuple(pos[i] for i in batch),1,tuple(prev[i] for i in batch)))
            d_run = d_run+1 if p else 0
        for a in jobs:
            a.verify(rows)
            start = clock.now()
            feedback = execute(a)
            stop = clock.now()
            require(len(feedback)==len(a.ids) and all(0<=x<VOCAB for x in feedback), 'bad next token')
            ticks[f'{a.phase}{len(a.ids)}'] += 1
            run_ns += max(0,min(stop,window)-start)
            event(dict(kind=a.phase,ids=a.ids,positions=a.positions,n=a.count,start_ns=start,stop_ns=stop,
                       batch=len(a.ids),bucket=a.bucket if a.phase=='D' else CAP))
            for i, token in zip(a.ids,feedback):
                r, info = rows[i], reports[i]
                info.setdefault('start_ns',start)
                pos[i] += a.count
                if a.phase == 'P':
                    planned[i] += a.count
                    if pos[i] < r.prompt:
                        p.append(i)
                        continue
                    info.update(first_ns=stop,ttft_ns=stop-info['arrival_ns'])
                else:
                    served[i] += 1
                prev[i] = token
                issued[i] += 1
                if stop <= window:
                    emitted[i] += 1
                if issued[i] < r.output:
                    d.append(i)
                    continue
                require(pos[i]==r.prompt+r.output-1 and planned[i]==r.fresh and served[i]==r.output-1,'accounting')
                active.remove(i)
                info.update(end_ns=stop,output_in_window=emitted[i],e2e_ns=stop-info['arrival_ns'])
                done.append(info)
                event(dict(kind='finish',**info))
                q = future[r.sid]
                require(q.popleft()==i, 'causal order')
                if q:
                    nxt = rows[q[0]]
                    eligible[q[0]] = (stop+nxt.gap if mode=='causal' and nxt.tool else max(stop,nxt.arrival))
    final = clock.now()
    if final < window:
        if idle is not None:
            idle(window)
        clock.until(window)
        idle_ns += window-final
        event(dict(kind='idle',start_ns=final,stop_ns=clock.now(),until_ns=window))
    require(reserved==sum(r.new for r in rows), 'unaccounted pages')
    return dict(mode=mode,window_ns=window,dispatches=dict(ticks),prefill=sum(planned.values()),
        decode=sum(served.values()),outputs=sum(issued.values()),physical_tail_padding=pad,
        retained_pages=reserved,completed_in_window=sum(v['end_ns']<=window for v in done),
        outputs_in_window=sum(emitted.values()),backlog_at_end=sum(v['arrival_ns']<=window<v['end_ns'] for v in done),
        drain_ns=max(0,done[-1]['end_ns']-window),busy_ns=run_ns,planned_sleep_ns=idle_ns,
        final_ns=clock.now(),requests=done)

