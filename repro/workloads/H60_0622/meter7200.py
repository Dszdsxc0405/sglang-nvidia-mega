"""Board energy counters bracket the fixed window independently of outstanding work."""
import csv
from threading import Event, Thread
from time import monotonic_ns
from policy import MS, SEC, require

def interpolate(series,t):
    for (a,x),(b,y) in zip(series,series[1:]):
        if a<=t<=b:
            require(0<b-a and y>=x,'non-monotonic energy counter')
            return x+(y-x)*(t-a)/(b-a), b-a
    raise ValueError('unbracketed counter boundary')

def energy(counters,begin,end):
    require(end>begin,'empty window')
    values=[]
    for series in counters:
        require(all(t0<t1 and e0<=e1 for (t0,e0),(t1,e1) in zip(series,series[1:])), 'counter reset')
        a,dt0=interpolate(series,begin)
        b,dt1=interpolate(series,end)
        values.append(dict(j=(b-a)/1000,start_bracket_ns=dt0,end_bracket_ns=dt1))
    total=sum(v['j'] for v in values)
    return dict(gpus=values,total_J=total,total_Wh=total/3600,mean_W=total*SEC/(end-begin))

class Meter(Thread):
    def __init__(self,nv,devs,pids,path,start,window):
        super().__init__(daemon=True)
        self.nv,self.devs,self.pids,self.path=nv,devs,set(pids),path
        self.t0,self.t1=start,start+window
        self.stop=Event()
        self.counters=[[],[]]
        self.error=None
        self.inst_errors=[0,0]

    def guard(self):
        for rank,h in enumerate(self.devs):
            seen={p.pid for p in self.nv.nvmlDeviceGetComputeRunningProcesses(h)}
            tick=monotonic_ns()
            with self.path.with_name('ownership.csv').open('a') as log:
                print(tick,rank,'|'.join(map(str,sorted(seen))),'|'.join(map(str,sorted(self.pids))),int(bool(seen) and seen<=self.pids),sep=',',file=log)
            require(seen and seen<=self.pids,'GPU not exclusive, reject this run')

    def run(self):
        try:
            self.collect()
        except BaseException as e:
            self.error=e
            self.stop.set()

    def collect(self):
        nv=self.nv
        tick=health=monotonic_ns()
        with self.path.open('x',newline='') as f:
            w=csv.writer(f)
            w.writerow(['rank','monotonic_ns','elapsed_ns','NVML_timestamp_us','instant_mW','counter_mJ','read_ns'])
            while True:
                for rank,h in enumerate(self.devs):
                    t=monotonic_ns()
                    field=nv.nvmlDeviceGetFieldValues(h,[nv.NVML_FI_DEV_POWER_INSTANT])[0]
                    u=monotonic_ns()
                    if field.nvmlReturn==0:
                        w.writerow([rank,(t+u)//2,(t+u)//2-self.t0,field.timestamp,field.value.uiVal,'',u-t])
                    else:
                        self.inst_errors[rank]+=1
                    if (not self.counters[rank] or t-self.counters[rank][-1][0]>=45*MS
                            or min(abs(t-self.t0),abs(t-self.t1))<150*MS or self.stop.is_set()):
                        t=monotonic_ns()
                        val=nv.nvmlDeviceGetTotalEnergyConsumption(h)
                        u=monotonic_ns()
                        self.counters[rank].append(((t+u)//2,val))
                        w.writerow([rank,(t+u)//2,(t+u)//2-self.t0,'','',val,u-t])
                if monotonic_ns()>=health:
                    self.guard()
                    f.flush()
                    health=monotonic_ns()+SEC
                if self.stop.is_set():
                    return
                tick=max(tick+10*MS,monotonic_ns()+MS)
                self.stop.wait(max(0,(tick-monotonic_ns())/SEC))

    def finish(self,final):
        # Keep a sample on the far side of the drain boundary.
        self.join(timeout=.25)
        self.stop.set()
        self.join(timeout=5)
        if self.error:
            raise self.error
        require(not self.is_alive(),'meter did not exit')
        self.guard()
        return dict(fixed=energy(self.counters,self.t0,self.t1),
                    including_drain=energy(self.counters,self.t0,max(final,self.t1)),
                    instant_failed_reads=self.inst_errors)

