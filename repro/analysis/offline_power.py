"""Read existing per-rank NVML CSVs. All boundaries use client monotonic nanoseconds."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
import csv
import json
from math import ceil
from statistics import median

SECOND = 1_000_000_000


def duration_stats(ticks):
    gaps = sorted((b-a)/1e6 for a, b in zip(ticks, ticks[1:]))
    if not gaps:
        return {}
    return dict(gap_p50_ms=median(gaps), gap_p95_ms=gaps[ceil(.95*len(gaps))-1],
                gap_max_ms=max(gaps))


class Channel:
    """Interpolate within short, bracketed spans. A gap invalidates only overlapping bins."""

    def __init__(self, samples, max_gap_ns, counter=False):
        self.times = [t for t, v in samples]
        self.values = [v for t, v in samples]
        self.counter = counter
        self.valid_ns = [0]
        self.error = None
        if len(samples) < 2:
            self.error = 'insufficient samples'
        for (a, x), (b, y) in zip(samples, samples[1:]):
            if b <= a:
                self.error = 'nonmonotonic timestamps'
            if counter and y < x:
                self.error = 'counter reset'
            self.valid_ns.append(self.valid_ns[-1] + (b-a if 0 < b-a <= max_gap_ns else 0))

    def estimate(self, t, index):
        left, right = self.times[index:index+2]
        x, y = self.values[index:index+2]
        return x+(y-x)*(t-left)/(right-left)

    def coverage(self, start, end):
        if self.error:
            return 0.0
        left, right = max(start, self.times[0]), min(end, self.times[-1])
        if right <= left:
            return 0.0
        a = bisect_right(self.times, left)-1
        b = bisect_left(self.times, right)
        covered = self.valid_ns[b]-self.valid_ns[a]
        if self.valid_ns[a+1] > self.valid_ns[a]:
            covered -= left-self.times[a]
        if self.valid_ns[b] > self.valid_ns[b-1]:
            covered -= self.times[b]-right
        return covered/(end-start)

    def window(self, start, end):
        if not self.counter:
            raise ValueError('energy requires cumulative counter readings')
        coverage = self.coverage(start, end)
        if coverage != 1:
            return None, coverage, self.error or 'unbracketed or excessive gap'
        a = bisect_right(self.times, start)-1
        b = bisect_left(self.times, end)
        val = self.estimate(end, b-1)-self.estimate(start, a)
        if val <= 0:
            return None, 1.0, 'counter stalled'
        return val, 1.0, None


class Boards:
    """Keep card identities, channels and sensor timestamps separate."""

    def __init__(self, folder, uuids, gap_ms):
        groups = defaultdict(list)
        self.devices = []
        self.quality = []
        self.errors = []
        self.uuids = uuids
        if not uuids or len(set(uuids)) != len(uuids):
            self.errors.append('invalid GPU UUID list')
        path = folder/'power.csv'
        if path.exists():
            with path.open(newline='') as f:
                for row in csv.DictReader(f):
                    groups[int(row['rank'])].append(row)
        owner = folder/'ownership.jsonl'
        if owner.exists():
            audited=set()
            with owner.open() as f:
                for line in f:
                    event = json.loads(line)
                    audited.add(event['rank'])
                    if not event['pids'] or set(event['pids'])-set(event['allowed_pids']):
                        self.errors.append('empty or foreign GPU process list')
                        break
            if audited!=set(range(len(uuids))):
                self.errors.append('missing or unexpected ownership rank')
        else:
            self.errors.append('no ownership audit')
        if set(groups) != set(range(len(uuids))):
            self.errors.append('missing or extra GPU rank')
        for rank, uuid in enumerate(uuids):
            rows = groups[rank]
            counters, power, stamps = [], [], []
            duplicates = 0
            stale = False
            for r in rows:
                t = int(r['time_ns'])
                if r['counter_mJ']:
                    counters.append((t, int(r['counter_mJ'])/1000))
                if not r['instant_mW'] or not r['sensor_timestamp_us']:
                    continue
                stamp = int(r['sensor_timestamp_us'])
                if stamps and stamp == stamps[-1]:
                    duplicates += 1
                    continue
                if stamps and stamp < stamps[-1]:
                    stale = True
                stamps.append(stamp)
                power.append((t, int(r['instant_mW'])/1000))
            channels = (Channel(counters, gap_ms*1e6, True), Channel(power, gap_ms*1e6))
            if stale:
                channels[1].error = 'sensor clock regressed'
            self.devices.append(channels)
            details = dict(rank=rank, uuid=uuid, polls=len(rows), duplicates=duplicates,
                           sensor_samples=len(power), counters=len(counters),
                           counter=duration_stats([t for t, v in counters]),
                           sensor=duration_stats([t*1000 for t in stamps]))
            for field, scale in [('gpu_util_percent',1), ('memory_used_bytes',2**30)]:
                data = [int(r[field])/scale for r in rows if r[field]]
                details[field+'_samples'] = len(data)
                details[field+'_max'] = max(data, default=None)
            details['memory_peak_GiB']=details.pop('memory_used_bytes_max')
            cost=sorted(int(r['read_ns'])/1e6 for r in rows if r.get('read_ns'))
            details['read_p95_ms']=cost[ceil(.95*len(cost))-1] if cost else None
            self.quality.append(details)

    def measure(self, start, end):
        seconds = (end-start)/SECOND
        cards, issues = {}, self.errors.copy()
        for uuid, (counter, power) in zip(self.uuids, self.devices):
            joules, cov, error = counter.window(start, end)
            if error:
                issues.append(f'{uuid} counter: {error}')
            cards[uuid] = dict(J=joules, counter_coverage=cov,
                               power_coverage=power.coverage(start,end))
        readings = [card['J'] for card in cards.values()]
        energy = None
        if not issues and all(value is not None for value in readings):
            energy = sum(readings)
        return dict(energy_J=energy,
                    avg_W=energy/seconds if energy is not None else None,
                    energy_kWh=energy/3.6e6 if energy is not None else None,
                    power_coverage_pct=100*min((r['power_coverage'] for r in cards.values()),default=0),
                    counter_coverage_pct=100*min((r['counter_coverage'] for r in cards.values()),default=0),
                    cards=cards, energy_issues=issues)
