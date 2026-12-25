"""NVML board-energy collection and nonoverlapping window accounting."""
from bisect import bisect_right
import csv
import json
import math
from pathlib import Path
import threading
import time


def merge_intervals(intervals, begin, end):
    merged = []
    for left, right in sorted((max(begin,a), min(end,b)) for a,b in intervals):
        if left >= right:
            continue
        if merged and left <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(merged[-1][1], right)
        else:
            merged.append((left,right))
    return merged


def complement(intervals, begin, end):
    result, cursor = [], begin
    for left,right in intervals:
        if cursor < left:
            result.append((cursor,left))
        cursor = right
    if cursor < end:
        result.append((cursor,end))
    return result


def energy(samples, intervals, world):
    values, brackets = [], []
    for rank in range(world):
        rows = sorted((r['time_ns'],r['counter_mJ']) for r in samples if r['rank']==rank and r.get('counter_mJ') is not None)
        if len(rows)<2 or any(b[0]<=a[0] or b[1]<a[1] for a,b in zip(rows,rows[1:])):
            raise ValueError('Missing, reset, or nonmonotonic NVML energy counter')
        ticks=[r[0] for r in rows]
        def at(tick):
            if not ticks[0] <= tick <= ticks[-1]:
                raise ValueError('Energy boundary is not bracketed by samples')
            if tick == ticks[-1]:
                return rows[-1][1]
            index=bisect_right(ticks,tick)-1
            (a,x),(b,y)=rows[index:index+2]
            brackets.append(b-a)
            return x+(y-x)*(tick-a)/(b-a)
        values.append(sum((at(b)-at(a))/1000 for a,b in intervals))
    return dict(energy_J=sum(values), per_gpu_energy_J=values,
                max_boundary_bracket_ns=max(brackets,default=0))


def percentile(values, fraction, weights=None):
    if not values:
        return None
    pairs=sorted(zip(values,weights if weights is not None else [1]*len(values)))
    target=fraction*sum(w for _,w in pairs)
    seen=0
    for value,weight in pairs:
        seen+=weight
        if seen>=target:
            return value
    return pairs[-1][0]


def power_windows(samples, busy, begin, end, world):
    active=merge_intervals(busy,begin,end)
    partitions=dict(all=[(begin,end)],outstanding=active,idle=complement(active,begin,end))
    power_rows=[sorted((r['time_ns'],r['instant_mW']/1000) for r in samples if r['rank']==rank and r.get('instant_mW') is not None) for rank in range(world)]
    result={}
    for name,intervals in partitions.items():
        seconds=sum(b-a for a,b in intervals)/1e9
        value=energy(samples,intervals,world)
        powers,weights=[],[]
        for begin_i,end_i in intervals:
            ticks=sorted({begin_i,end_i,*[t for rows in power_rows for t,_ in rows if begin_i<t<end_i]})
            for a,b in zip(ticks,ticks[1:]):
                current=[]
                for rows in power_rows:
                    index=bisect_right(rows,(a,math.inf))-1
                    if index<0:
                        break
                    current.append(rows[index][1])
                if len(current)==world:
                    powers.append(sum(current));weights.append(b-a)
        value.update(duration_s=seconds, time_fraction=seconds/((end-begin)/1e9),
            energy_Wh=value['energy_J']/3600, mean_W=value['energy_J']/seconds if seconds else None,
            power_p50_W=percentile(powers,.5,weights),power_p95_W=percentile(powers,.95,weights),
            observed_peak_W=max(powers,default=None), power_sample_coverage_s=sum(weights)/1e9,
            per_gpu_mean_W=[e/seconds if seconds else None for e in value['per_gpu_energy_J']])
        result[name]=value
    for value in result.values():
        value['energy_fraction']=value['energy_J']/result['all']['energy_J'] if result['all']['energy_J'] else None
    if not math.isclose(result['all']['energy_J'],result['outstanding']['energy_J']+result['idle']['energy_J'],abs_tol=1e-5):
        raise RuntimeError('Energy partitions do not reconcile')
    return result


class Meter:
    def __init__(self, uuids, root, poll_seconds=.01, energy_seconds=.05):
        import pynvml as nv
        import psutil
        self.closed=False
        self.nv=nv
        nv.nvmlInit()
        self.handles=[nv.nvmlDeviceGetHandleByUUID(uuid) for uuid in uuids]
        self.allowed={psutil.Process().pid,*[p.pid for p in psutil.Process().children(recursive=True)]}
        self.root=Path(root)
        self.poll_seconds,self.energy_seconds=poll_seconds,energy_seconds
        self.samples=[]
        self.error=None
        self.instant_errors=0
        self.history_guard_tick=0
        self.stop=threading.Event()
        self.thread=threading.Thread(target=self.collect,daemon=True)

    def check(self):
        if self.thread.ident is None and not self.closed and time.monotonic_ns()-self.history_guard_tick>=1000000000:
            self.guard()
            self.history_guard_tick=time.monotonic_ns()
        if self.error is not None:
            raise RuntimeError(f'Power/ownership collection failed: {self.error}')

    def start(self, begin, end):
        self.begin,self.fixed_end=begin,end
        self.thread.start()

    def guard(self):
        with (self.root/'ownership.jsonl').open('a',buffering=1) as file:
            for rank,handle in enumerate(self.handles):
                seen={p.pid for p in self.nv.nvmlDeviceGetComputeRunningProcesses(handle)}
                file.write(json.dumps(dict(time_ns=time.monotonic_ns(),rank=rank,pids=sorted(seen),allowed_pids=sorted(self.allowed)))+'\n')
                if not seen or not seen<=self.allowed:
                    raise RuntimeError(f'GPU {rank} ownership changed: {seen}')

    def collect(self):
        nv=self.nv
        last_energy=[0]*len(self.handles)
        last_health=0
        try:
            with (self.root/'power.csv').open('w',newline='') as file:
                fields=['rank','time_ns','instant_mW','counter_mJ','sensor_timestamp_us','read_ns','gpu_util_percent','memory_used_bytes']
                writer=csv.DictWriter(file,fields)
                writer.writeheader()
                while not self.stop.is_set():
                    for rank,handle in enumerate(self.handles):
                        a=time.monotonic_ns()
                        row=dict(rank=rank,instant_mW=None,counter_mJ=None,sensor_timestamp_us=None,
                                 gpu_util_percent=None,memory_used_bytes=None)
                        field=nv.nvmlDeviceGetFieldValues(handle,[nv.NVML_FI_DEV_POWER_INSTANT])[0]
                        if field.nvmlReturn==nv.NVML_SUCCESS:
                            row.update(instant_mW=int(field.value.uiVal),sensor_timestamp_us=int(field.timestamp))
                        else:
                            self.instant_errors+=1
                        if a-last_energy[rank]>=round(self.energy_seconds*1e9) or min(abs(a-self.begin),abs(a-self.fixed_end))<100000000:
                            row['counter_mJ']=int(nv.nvmlDeviceGetTotalEnergyConsumption(handle))
                            last_energy[rank]=a
                        if a-last_health>=1000000000:
                            row['gpu_util_percent']=nv.nvmlDeviceGetUtilizationRates(handle).gpu
                            row['memory_used_bytes']=nv.nvmlDeviceGetMemoryInfo(handle).used
                        b=time.monotonic_ns()
                        row.update(time_ns=(a+b)//2,read_ns=b-a)
                        self.samples.append(row)
                        writer.writerow(row)
                    if time.monotonic_ns()-last_health>=1000000000:
                        self.guard()
                        last_health=time.monotonic_ns();file.flush()
                    self.stop.wait(self.poll_seconds)
        except BaseException as error:
            self.error=error

    def finish(self, end):
        deadline=time.monotonic()+3
        try:
            while time.monotonic()<deadline:
                self.check()
                if all(any(r['rank']==rank and r['time_ns']>=end and r.get('counter_mJ') is not None for r in self.samples[-100:]) for rank in range(len(self.handles))):
                    break
                time.sleep(self.poll_seconds)
            else:
                raise RuntimeError('No energy sample after the drain boundary')
            self.check()
            self.guard()
            return self.samples
        finally:
            self.close()

    def close(self):
        if self.closed:
            return
        self.closed=True
        self.stop.set()
        if self.thread.is_alive():
            self.thread.join(timeout=5)
        if self.thread.is_alive():
            raise RuntimeError('NVML sampler did not stop')
        self.nv.nvmlShutdown()
