#!/usr/bin/env python3
"""Offline only. Run with Python 3.10+ after run.sh has exited.

python3 repro/analysis/offline.py RUN_DIR --out NEW_DIR
Use --diagnostic for an interrupted run. Output is separate from the official report.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
from xml.sax.saxutils import escape

if __package__:
    from .offline_power import Boards, SECOND
else:
    from offline_power import Boards, SECOND


def read(path):
    return json.loads(path.read_text())


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def ratio(a, b):
    return a / b if a is not None and b else None


def csv_export(path, rows):
    if not rows:
        return
    keys = dict.fromkeys(key for row in rows for key in row)
    with path.open('x', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f,fieldnames=list(keys))
        writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v
                             for k,v in row.items()})


def distribution(values):
    items = sorted(v for v in values if v is not None)
    def pct(q):
        i = q*(len(items)-1)
        return items[int(i)] + (i%1)*(items[math.ceil(i)]-items[int(i)])
    result = dict(n=len(items), mean=statistics.fmean(items) if items else None)
    for q in (50,95,99):
        result['p'+str(q)] = pct(q/100) if items else None
    return result


def summarize(rows, fields):
    return {f'{field}_{key}':value for field in fields
            for key,value in distribution(r.get(field) for r in rows).items()}


def latency_metrics(r, origin, trace):
    first, last, sent, done = (r[k] for k in ('first','last','sent','done'))
    scheduled = r.get('scheduled') if trace else None
    def ms(t):
        return (t-origin)/1e6 if t is not None else None
    n = r['tokens']
    valid = not r['error']
    # Native /generate verifies output IDs. Chat deltas carry text and final usage.
    ids = r.get('output_ids')
    token_times = valid and ids is not None and n == len(ids) and n > 0
    return dict(id=r['id'], status='ok' if valid else 'failed', error=r['error'],
                sent_ms=ms(sent), first_ms=ms(first), last_ms=ms(last), done_ms=ms(done),
                scheduled_ms=ms(scheduled), prompt=r.get('actual'), limit=r['limit'],
                cached=r.get('cached'), tokens=n, chunks=r['chunks'],
                first_source='token_id' if token_times else 'text' if valid else 'unverified',
                ttft_ms=(first-sent)/1e6 if token_times else None,
                first_text_ms=(first-sent)/1e6 if valid and 'response' in r else None,
                tpot_ms=(last-first)/1e6/(n-1) if token_times and n>1 else None,
                e2e_ms=(done-sent)/1e6 if valid else None,
                schedule_e2e_ms=(done-scheduled)/1e6 if valid and scheduled is not None else None,
                dispatch_lag_ms=(sent-scheduled)/1e6 if scheduled is not None else None)


def flow(rows, start, end):
    # End before start on ties. Durations include both leading and trailing idle.
    events = []
    for r in rows:
        a,b = max(start,r['sent']), min(end,r['done'])
        if a < b:
            events.extend([(a,1),(b,-1)])
    active = busy = peak = area = 0
    cursor = start
    gaps = []
    for t,change in sorted(events+[(end,0)]):
        dt = t-cursor
        if not active and dt:
            gaps.append(dt/SECOND)
        if active:
            busy += dt
        area += active*dt
        active += change
        peak = max(active,peak)
        cursor = t
    return dict(peak_inflight=peak, http_mean=area/(end-start),
                zero_inflight_s=sum(gaps), zero_inflight_pct=100*(1-busy/(end-start)),
                max_idle_s=max(gaps,default=0), gap_gt5=sum(g>5 for g in gaps),
                gap_gt10=sum(g>10 for g in gaps), busy_s=busy/SECOND)


def delivered(rows, start, end):
    """Return exact total only if no stream straddles a boundary without deltas."""
    total = unknown = 0
    for r in rows:
        if 'output_ids' not in r and r.get('response') is not None:
            # Usage is final-only for chat. Text endpoints cannot time individual IDs.
            if r['sent'] < end and r['done'] >= start:
                unknown += 1
            continue
        if r['last'] < start or r['first'] >= end:
            continue
        if start <= r['first'] and r['last'] < end:
            total += r['tokens']
        else:
            unknown += 1
    return (None if unknown else total), unknown


def log_data(point, info):
    """Log-observation distributions, not GPU step durations or a server timeline."""
    log = point.parent/'server.log'
    with log.open('rb') as f:
        f.seek(info['log_begin'])
        b = f.read(info['log_end']-info['log_begin'])
    if info['log_begin'] < 0 or info['log_end'] <= info['log_begin'] or len(b) != info['log_end']-info['log_begin'] or not b:
        raise ValueError('server log slice missing')
    text = b.decode(errors='replace')
    records = [line for line in text.splitlines()
               if re.search(r'(Prefill|Decode|Mixed|Extend) batch',line)]
    def samples(pattern, stream):
        return [float(m[1]) for line in stream if (m:=re.search(pattern,line,re.I))]
    decode = [line for line in records if 'Decode batch' in line]
    hit = samples(r'#cached-token:\s*(\d+)', records)
    new = samples(r'#new-token:\s*(\d+)', records)
    usage = samples(r'token usage:\s*([\d.]+)', records)
    batches = [int(x) for x in samples(r'#running-req:\s*(\d+)',decode)]
    queues = samples(r'#queue-req:\s*(\d+)',records)
    means = samples(r'gen (?:throughput|rate).*?:\s*([\d.]+)',decode)
    lens = samples(r'accept len:\s*([\d.]+)',decode)
    rates = samples(r'accept rate:\s*([\d.]+)',decode)
    result = dict(log_prefill_cached=sum(hit) if hit else None, log_prefill_new=sum(new) if new else None,
                  log_token_usage_max=max(usage,default=None), log_batch_hist=dict(Counter(batches)), log_decode_n=len(batches),
                  log_batch_mean=statistics.fmean(batches) if batches else None,
                  log_queue_p95=distribution(queues)['p95'],log_queue_n=len(queues),
                  log_gen_tok_s_p50=distribution(means)['p50'],
                  log_phase_counts=dict(Counter(re.findall(r'(Prefill|Extend|Mixed|Decode) batch',text))),
                  log_accept_length_n=len(lens),log_accept_length_p50=distribution(lens)['p50'],
                  log_accept_rate_n=len(rates),log_accept_rate_p50=distribution(rates)['p50'],
                  graph_log_counts=dict(Counter(re.findall(r'Decode batch.*?cuda graph: (True|False)',text))))
    running = samples(r'#running-req:\s*(\d+)',records)
    result.update(log_running_n=len(running),log_running_p95=distribution(running)['p95'],
                  log_running_peak=max(running,default=None),log_gen_n=len(means),
                  log_accept_length_mean=distribution(lens)['mean'],log_accept_rate_mean=distribution(rates)['mean'],
                  log_nonempty_queue_n=sum(x > 0 for x in queues),log_oom_lines=len(re.findall(
                      r'out of memory|\bOOM\b', text, re.I)))
    result.update(log_accept_length_p95=distribution(lens)['p95'],
                  log_accept_rate_p95=distribution(rates)['p95'],
                  log_queue_peak=max(queues,default=None),log_prefill_hit_pct=None)
    if len(hit)==len(new) and hit:
        result['log_prefill_hit_pct']=ratio(100*sum(hit),sum(hit)+sum(new))
    return result


def read_records(point, issues):
    records = []
    with (point/'requests.jsonl').open() as f:
        for i,line in enumerate(f,1):
            try:
                record = json.loads(line)
                records.append(record)
            except json.JSONDecodeError:
                issues.append(f'incomplete request record line {i}')
    return records


def validate(point, run, info, records, reference):
    name = point.name
    issues = []
    base = 'report_c1' if name.startswith('load_c') or name=='probe' else name
    if reference and (reference['measured']!=len(info['expected']) or
                      info['input_sha256']!=reference['input_sha256']):
        issues.append('different selected input from original analysis')
    if info['input_sha256'] != run['requests'][base]['sha256']:
        issues.append('input digest mismatch')
    if reference is None:
        issues.append('no original result entry')
    elif digest(point/'requests.jsonl') != reference['output_sha256']:
        issues.append('different request log from original report')
    ids = [r['id'] for r in records]
    expected = info['expected']
    if not expected or info['scale']!=1 or len(ids)!=len(set(ids)):
        issues.append('invalid window scale, empty input or duplicate IDs')
    if Counter(ids) != Counter(['warm',*info['history'],*expected]):
        issues.append('request list mismatch')
    if set(expected) != {r['id'] for r in records if r['phase']=='window'}:
        issues.append('wrong measured IDs')
    if any(r['phase']!='window' and r['done']>info['start'] for r in records):
        issues.append('warmup or history overlaps window')
    if any(r['error'] for r in records):
        issues.append('request error')
    for r in records:
        if r['error'] or r['phase']!='window':
            continue
        if not info['start'] <= r['sent'] <= r['first'] <= r['last'] <= r['done'] <= info['end']:
            issues.append('request clock order')
            break
        if not (0 < r['tokens'] <= r['limit']) or ('response' not in r and
                (r['tokens']!=r['limit'] or r['actual']!=r['prompt'] or
                 len(r['output_ids'])!=r['tokens'])):
            issues.append('invalid input or output count')
            break
    if any(r['phase']=='window' and r.get('chunks',0)<1 for r in records):
        issues.append('no valid output chunks')
    if reference and (reference['success'] != sum(r['phase']=='window' and not r['error'] for r in records)
                      or reference['output_tokens'] != sum(r['tokens'] for r in records if r['phase']=='window')):
        issues.append('completion or token total differs from original report')
    if not (point.parent/'PASS').is_file():
        issues.append('no server PASS')
    if run['machine']=='b300':
        if not (point/'evidence.json').is_file():
            return issues + ['missing B300 replay evidence']
        if reference and read(point/'evidence.json').get('arm') != reference['arm']:
            issues.append('gate arm differs from report')
        if len(set(info['gpus']))!=4 or len(info['gpus'])!=4:
            issues.append('expected four GPUs')
        if not (point/'evidence.json').is_file() or not read(point/'evidence.json').get('valid'):
            issues.append('invalid B300 replay evidence')
    return issues


def windows(point, run, info, requests):
    """Compare a common trace prefix and equal request sets from the same recording."""
    start, end = info['start'], info['end']
    if end <= start:
        raise ValueError('nonpositive window')
    name = point.name
    if name in run['config']['trace']:
        if run['mode'].endswith('-quick'):
            config = point.parents[4]/'repro/configs/quick.json'
            if not config.is_file():
                config = Path(__file__).resolve().parents[1]/'configs/quick.json'
            seconds = read(config)['duration_s'][name]
            cutoff = start+seconds*SECOND
        else:
            cutoff = start+run['requests'][name]['duration_ns']
        if cutoff > end:
            raise ValueError('missing fixed window boundary')
        yield 'fixed',cutoff
        yield 'complete',max(r['done'] for r in requests)
    else:
        yield 'work',end


def seconds_rows(raw, start, finish, boards):
    cumulative = 0
    for i,left in enumerate(range(start,finish,SECOND)):
        right = min(left+SECOND,finish)
        t = (right-left)/SECOND
        busy = [r for r in raw if r['sent']<right and r['done']>left]
        active = flow(busy,left,right)
        energy = boards.measure(left,right)
        if energy['energy_J'] is None:
            cumulative = None
        elif cumulative is not None:
            cumulative += energy['energy_J']
        output, unknown = delivered(busy,left,right)
        completed = sum(left<=r['done']<right for r in raw)
        yield dict(second=i, begin_s=(left-start)/SECOND,end_s=(right-start)/SECOND,
                   bin_s=t,delivered_tok_s=ratio(output,t),unknown_streams=unknown,
                   completed=completed,http_mean=active['http_mean'],peak_http=active['peak_inflight'],
                   http_idle_s=active['zero_inflight_s'],energy_J=energy['energy_J'],
                   sum_W=energy['avg_W'],cumulative_J=cumulative,
                   cumulative_kWh=cumulative/3.6e6 if cumulative is not None else None,
                   power_coverage_pct=energy['power_coverage_pct'],
                   counter_coverage_pct=energy['counter_coverage_pct'],
                   **{f'gpu{k}_W':ratio(row['J'],t) for k,row in enumerate(energy['cards'].values())})


TIMINGS = ['ttft_ms','first_text_ms','e2e_ms','tpot_ms','dispatch_lag_ms','schedule_e2e_ms']


def summarize_window(raw, samples, kind, start, end, boards):
    inside = [r for r in raw if r['sent']<end] if kind=='fixed' else raw
    ids = {r['id'] for r in inside if kind!='fixed' or r['done']<end}
    rows = [r for r in samples if r['id'] in ids]
    dt = (end-start)/SECOND
    output, unknown = delivered(raw,start,end) if kind=='fixed' else (sum(r['tokens'] for r in raw),0)
    energy = boards.measure(start,end)
    joules = energy['energy_J']
    arrivals = sum(r['scheduled']<end for r in raw) if kind=='fixed' else len(raw)
    inflight = flow(raw,start,end)
    stats = dict(window=kind,elapsed_s=dt,offered=arrivals,sent=len(inside),completed=len(rows),
                 in_flight_end=len(inside)-len(rows),pending_unsent=arrivals-len(inside),
                 output_tok=output,unknown_streams=unknown,tok_s=ratio(output,dt),req_s=len(rows)/dt,
                 input_tok=sum(r['prompt'] for r in rows),
                 drain_s=max(0,(max(r['done'] for r in raw)-end)/SECOND) if kind=='fixed' else None,
                 J_per_req=ratio(joules,len(rows)) if kind!='fixed' else None,
                 J_per_token=ratio(joules,output),token_per_J=ratio(output,joules),
                 **inflight, **summarize(rows,TIMINGS), **energy)
    cached = [r for r in rows if r['cached'] is not None]
    stats['cache_samples'] = len(cached)
    stats.update(cached_tok=None,cache_hit_pct=None)
    if rows and len(cached)==len(rows) and all(0<=r['cached']<=r['prompt'] for r in cached):
        stats['cached_tok'] = sum(r['cached'] for r in cached)
        stats['cache_hit_pct'] = ratio(100*stats['cached_tok'],stats['input_tok'])
    return stats, ids


def output_event_fields(r):
    # Only endpoint timing, never invent interior arrivals or uniform per-second throughput.
    times = (r['last']-r['first'])/1e6
    pauses = r['chunks']-1
    return dict(mean_gap_ms=ratio(times,pauses), exact_gap_n=1 if pauses==1 else 0,
                max_gap_ms=times if pauses==1 else None, avg_tokens_per_chunk=ratio(r['tokens'],r['chunks']))


def metric_details(point, info, log):
    path = point/'evidence.json'
    if not path.exists():
        return
    obj = read(path)
    startup=read(point.parent/'activation.json')
    log['startup_by_rank']=startup
    expected = {str(i) for i in range(len(info['gpus']))}
    if set(startup)!=expected or set(obj['rank_replays'])!=expected or obj['fallback_count']:
        raise ValueError('missing rank or fallback in gate evidence')
    for rank in expected:
        for role in ('target','draft'):
            counts = obj['rank_replays'][rank][role]
            if not counts or any(int(k)<1 or n<=0 for k,n in counts.items()):
                raise ValueError(f'no replay rank={rank} role={role}')
            active = startup[rank][role]
            if obj['arm']=='on' and not (active.get('widths') and active.get('batches')):
                raise ValueError(f'no activation rank={rank} role={role}')
            if obj['arm']=='off' and active:
                raise ValueError(f'OFF unexpectedly active rank={rank} role={role}')
    if obj['arm']=='on':
        replay_total=sum(sum(hist.values()) for roles in obj['rank_replays'].values()
                         for hist in roles.values())
        # The graph key may be padded, so coverage uses only official shape misses.
        expected_misses=sum(obj['standard_by_shape'].values())
        if not math.isclose(obj['coverage'],1-expected_misses/replay_total):
            raise ValueError('coverage differs from recorded graph key counts')
    log['evidence_path']=str(path.relative_to(point.parents[1]))
    log.update(original_gate_valid=obj['valid'], replay_shape_coverage=obj['coverage'],
               stock_by_shape=obj['standard_by_shape'], fallback_lines=obj['fallback_count'])
    for role in ('target','draft'):
        hist = {rank:counts[role] for rank,counts in obj['rank_replays'].items()}
        log[role+'_by_rank']=hist
        # One reference rank for the distribution. Never sum TP workers/roles.
        if '0' in hist and hist['0']:
            log[role+'_raw_batch_rank0'] = hist['0']
        log[role+'_same_histogram'] = len(hist)==len(info['gpus']) and all(
            bool(h) and h==hist.get('0') for h in hist.values())


def load_point(folder, run, ref, max_gap_ms):
    info = read(folder/'window.json')
    issues = []
    records = read_records(folder,issues)
    issues.extend(validate(folder,run,info,records,ref))
    if issues:
        raise ValueError('; '.join(issues))
    rows = [r for r in records if r['phase']=='window']
    start, end = info['start'], info['end']
    windows_used = list(windows(folder,run,info,rows))
    trace = len(windows_used)==2
    if trace and any(r.get('scheduled') is None or r['scheduled']<start or
                     r['scheduled']>=windows_used[0][1] for r in rows):
        raise ValueError('arrival outside trace schedule')
    samples = []
    for r in rows:
        rec = latency_metrics(r,start,trace)
        rec.update(output_event_fields(r))
        rec['input_sha256']=info['input_sha256']
        rec['client_decode_tok_s']=ratio(1000,rec['tpot_ms'])
        rec['output_sha256']=hashlib.sha256(json.dumps(
            r.get('output_ids',r.get('response')),ensure_ascii=False).encode()).hexdigest()
        if trace:
            rec['finished_in_fixed'] = r['done']<windows_used[0][1]
        samples.append(rec)
    boards = Boards(folder,info['gpus'],max_gap_ms)
    log = log_data(folder,info)
    log.update(log_begin=info['log_begin'],log_end=info['log_end'],log_span='measurement_and_drain')
    log['log_sha256']=digest(folder.parent/'server.log')
    log['gpu_util_peak_pct']=max((r['gpu_util_percent_max'] for r in boards.quality
                                  if r['gpu_util_percent_max'] is not None),default=None)
    log['memory_peak_GiB']=max((r['memory_peak_GiB'] for r in boards.quality
                               if r['memory_peak_GiB'] is not None),default=None)
    log['command_sha256']=digest(folder.parent/'command.json')
    log['log_source']=str((folder.parent/'server.log').relative_to(folder.parents[1]))
    log['cache_source']='prefill log samples' if log['log_prefill_cached'] is not None else None
    log['accept_source']='decode log samples' if log['log_accept_length_n'] else None
    if 'accuracy' in ref:
        log['accuracy']=ref['accuracy']
        result=read(folder/'grade.json')
        if result['total']!=len(rows) or not math.isclose(result['accuracy'],ref['accuracy']):
            raise ValueError('correctness score mismatch')
        log['correct']=result['correct']
        log['graded']=result['total']
    if 'accepted' in ref:
        log['accepted']=ref['accepted']
    log.update(path=str(folder.relative_to(folder.parents[1])),input_sha256=info['input_sha256'],
               gpu_count=len(info['gpus']),capacity=info['capacity'],
               ownership_issues=boards.errors, per_gpu_sampling=boards.quality)
    if not log['log_decode_n']:
        issues.append('missing decode log observations')
    metric_details(folder,info,log)
    issues.extend(['no individual streaming increments or GPU-step timing',
                   'scheduler samples describe logged span only; no per-second engine attribution'])
    if not log['log_accept_length_n']:
        issues.append('no actual acceptance lengths in scheduler samples')
    if any(r['first_source']=='text' for r in samples):
        issues.append('chat stream: text times only; token timestamps unavailable')
    series = list(seconds_rows(rows,start,end,boards))
    for bin_row in series:
        boundary = start + (bin_row['second']+1)*SECOND
        if trace and boundary<=windows_used[0][1]:
            bin_row['part']='fixed'
        else:
            bin_row['part']='tail' if trace else 'work'
    summaries = []
    for kind, stop in windows_used:
        record,ids = summarize_window(rows,samples,kind,start,stop,boards)
        items = [x for x in samples if x['id'] in ids]
        record['energy_checks'] = record.pop('energy_issues')
        if ref.get('energy_error'):
            record['energy_checks'].append('primary report: '+ref['energy_error'])
        record['energy_review']=bool(record['energy_checks'])
        clients=info['capacity']
        if trace:
            clients=None
        elif folder.name.startswith('load_c'):
            clients=int(folder.name[6:])
        elif folder.name.startswith('small_'):
            clients=2
        elif folder.name=='report_c1':
            clients=1
        record['client_concurrency']=clients
        record['input_source']='completed_requests'
        record['output_source']='stream_endpoints' if kind=='fixed' else 'final_usage'
        record['latency_scope']='completed_inside' if kind=='fixed' else 'all_successful'
        record['arrival_source']='trace' if trace else 'closed_loop'
        record['run_id']=folder.parents[1].name
        record['machine']=run['machine']
        record['mode']=run['mode']
        record['model_revision']=run['revision']
        record['trace_window_s']=(windows_used[0][1]-start)/SECOND if trace else None
        record['post_response_s']=(end-max(r['done'] for r in rows))/SECOND
        record.update(warm=ref['warm'],history=ref['history'],failed=ref['failed'],timeouts=ref['timeouts'],
                      capacity=info['capacity'],input_sha256=info['input_sha256'],output_sha256=ref['output_sha256'],
                      relative_path=ref['relative_path'],
                      unknown_fraction=ratio(record['unknown_streams'],len(rows)))
        if kind=='fixed':
            drain=(max(r['done'] for r in rows)-stop)
            record['drain_J']=boards.measure(stop,stop+drain)['energy_J'] if drain>0 else 0
        if kind=='work' and not math.isclose(record['tok_s'],ref['tokens_s'],rel_tol=1e-9):
            raise ValueError('throughput differs from original report')
        if record['unknown_streams']:
            issues.append('no time-resolved deltas for boundary-crossing streams: '+kind)
        tick_rows = [x for x in series if x['end_s'] <= (stop-start)/SECOND and x['bin_s']==1]
        usable = [x['sum_W'] for x in tick_rows if x['sum_W'] is not None]
        record.update(valid_full_seconds=len(usable),full_seconds=len(tick_rows),
                      p95_1s_W=distribution(usable)['p95'],observed_1s_peak_W=max(usable,default=None),
                      http_effective_req_s=ratio(len(ids),record['busy_s']),
                      success_pct=ratio(100*len(ids),len(info['expected'])),
                      gap_pairs_exact=sum(r['exact_gap_n'] for r in items),
                      gap_pairs_total=sum(r['chunks']-1 for r in items),
                      **summarize(items,['mean_gap_ms','avg_tokens_per_chunk']))
        # Do not publish tail gaps from an incomplete set of chunk boundaries.
        gaps = [r['max_gap_ms'] for r in items if r['max_gap_ms'] is not None]
        record.update(gap_p95_ms=None,gap_max_ms=None)
        if gaps and record['gap_pairs_exact']==record['gap_pairs_total']:
            record.update(gap_p95_ms=distribution(gaps)['p95'],gap_max_ms=max(gaps))
        record['energy_valid']=record['energy_J'] is not None
        record['energy_source']='nvml_counter' if record['energy_valid'] else None
        record['http_completed_pct']=record.pop('success_pct')
        record['accuracy']=ref.get('accuracy') if kind!='fixed' else None
        record['accuracy_pass']=record['accuracy']>.85 if record['accuracy'] is not None else None
        record['median_decode_tok_s']=ref.get('median_decode') if kind!='fixed' else None
        actual = record['energy_J']
        if kind=='work' and actual is not None and ref.get('energy_J') is not None:
            if not math.isclose(actual,ref['energy_J'],rel_tol=1e-7,abs_tol=1e-4):
                raise ValueError('counter energy conflicts with primary analysis')
        if kind=='fixed' and record['in_flight_end']+record['pending_unsent']:
            issues.append('fixed-window latencies are censored; inspect complete window')
        record.update(artifact_seconds=(end-start)/SECOND, last_done_s=(max(r['done'] for r in rows)-start)/SECOND,
                      expected=len(info['expected']), window_end_ns=stop, window_start_ns=start,
                      graph_gate=log.get('original_gate_valid'), replay_shape_coverage=log.get('replay_shape_coverage'),
                      accept_length_log_p50=log['log_accept_length_p50'],mean_batch_log=log['log_batch_mean'],
                      observed_queue_p95=log['log_queue_p95'], gpu_count=len(info['gpus']))
        summaries.append((record,ids))
    return samples,summaries,log,series,issues


def pairing(left,right):
    """One experimental pair, one workload, one window. Keep both marginal and matched metrics."""
    previous,old_ids,s1,win1 = left
    current,new_ids,s2,win2 = right
    a = {x['id']:x for x in s1}
    b = {x['id']:x for x in s2}
    common = old_ids & new_ids
    matched = len(common)
    problems = []
    if win1['input_sha256']!=win2['input_sha256'] or win1['capacity']!=win2['capacity']:
        problems.append('input hash or capacity differs')
    if win1['expected']!=win2['expected'] or win1['history']!=win2['history']:
        problems.append('different selected requests/history')
    if win1['gpus']!=win2['gpus']:
        problems.append('different GPU UUIDs or order')
    if set(a)!=set(b) or len(a)!=len(s1) or len(b)!=len(s2):
        problems.append('unmatched or duplicate keys')
    if win1['_arm']==win2['_arm']:
        if win1['_command']!=win2['_command']:
            problems.append('A/A launch command differs')
    elif win1['_arm']=='off' and win2['_arm']=='on':
        l,r = win1['_command'],win2['_command']
        diff = r['env'].copy()
        if not diff.pop('SGLANG_NVIDIA_MEGAKERNEL_SLOTS',None) or diff!=l['env'] or r['argv']!=l['argv']+['--enable-nvidia-megakernel']:
            problems.append('unexpected OFF/ON command difference')
    plan = ['limit','prompt','scheduled_ms']
    if any(any(a[k][field]!=b[k][field] for field in plan) for k in a.keys() & b.keys()):
        problems.append('input sizes or planned arrival differs')
    if previous['window']=='fixed' and previous['elapsed_s']!=current['elapsed_s']:
        problems.append('fixed duration differs')
    unequal_lengths = sum(a[k]['tokens']!=b[k]['tokens'] for k in a.keys() & b.keys())
    if unequal_lengths and current['window']!='fixed' and not current['workload'].startswith('gsm'):
        problems.append('different output lengths')
    pair = dict(left=previous['round'],right=current['round'], workload=current['workload'],
                window=current['window'],comparison='OFF/ON' if current['arm']=='on' else 'A/A',
                left_completed=len(old_ids),right_completed=len(new_ids),
                left_only=len(old_ids-new_ids),right_only=len(new_ids-old_ids),
                output_length_diffs=unequal_lengths,
                equal_work=current['window']!='fixed' and not problems and not unequal_lengths,
                matched=matched,paired_ok=not problems,reasons=problems)
    if problems:
        return pair,[]
    changes=[]
    for key in win1['expected']:
        if key not in common:
            continue
        detail=dict(id=key,left_tokens=a[key]['tokens'],right_tokens=b[key]['tokens'],
                    same_output=a[key]['output_sha256']==b[key]['output_sha256'])
        for field in TIMINGS:
            x,y=a[key][field],b[key][field]
            detail['left_'+field]=x
            detail['right_'+field]=y
            detail['delta_'+field]=y-x if x is not None and y is not None else None
            detail['saving_'+field]=x-y if x is not None and y is not None else None
        changes.append(detail)
    pair.update(summarize(changes,['delta_'+k for k in TIMINGS]))
    pair['median_request_saving_ms']=distribution(r['saving_e2e_ms'] for r in changes)['p50']
    for key in ('tok_s','req_s','median_decode_tok_s','output_tok','energy_J','avg_W','energy_kWh','J_per_token','J_per_req',
                'token_per_J','elapsed_s','zero_inflight_pct','ttft_ms_p95','e2e_ms_p95','tpot_ms_p95'):
        x,y=previous.get(key),current.get(key)
        pair['left_'+key]=x
        pair['right_'+key]=y
        change = y-x if x is not None and y is not None else None
        pair['delta_'+key]=change
        multiplier = ratio(y,x)
        if key=='tok_s':
            pair['speedup_x']=multiplier
        if key.endswith('_ms_p95'):
            pair['saving_pct_'+key]=100*(1-multiplier) if multiplier is not None else None
        elif key!='zero_inflight_pct':
            pair['delta_pct_'+key]=100*(multiplier-1) if multiplier is not None else None
    if current.get('accuracy') is not None:
        pair['accuracy_delta_pp']=100*(current['accuracy']-previous['accuracy'])
        if current['accuracy']<previous['accuracy'] or not (previous['accuracy_pass'] and current['accuracy_pass']):
            pair['paired_ok']=False
            problems.append('accuracy threshold or regression gate failed')
    pair['same_output_n']=sum(row['same_output'] for row in changes)
    pair['review_energy']=bool(previous['energy_checks'] or current['energy_checks'])
    return pair,changes


def fmt(v):
    return 'NA' if v is None else f'{v:.3f}'


def figure(dest, name, samples):
    """Offline SVG, gaps stay blank. Each mark spans its actual bin."""
    fields=[('sum_W','GPU W'),('cumulative_J','J'),('delivered_tok_s','tok/s'),
            ('http_mean','HTTP in flight'),('completed','Finished requests')]
    width,height=790,114
    duration=samples[-1]['end_s']
    x=lambda t:134+(width-166)*t/duration
    lines=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {len(fields)*height+65}">',
           '<g font-family="sans-serif" font-size="13" fill="#253447">',
           f'<text x="12" y="22">{escape(name)} | monotonic time (s) | grey = NA</text>']
    for n,(k,title) in enumerate(fields):
        base=height*(n+1)+10
        top=max([row[k] or 0 for row in samples]+[.01])
        lines.extend([f'<text x="12" y="{base-51}">{title}</text>',
                      f'<text x="12" y="{base-26}">0 – {top:.2f}</text>',
                      f'<path stroke="#9aa9b6" d="M134 {base} H{x(duration)}"/>'])
        for row in samples:
            a,b=x(row['begin_s']),x(row['end_s'])
            v=row[k]
            if v is None:
                lines.append(f'<rect x="{a}" y="{base-76}" width="{b-a}" height="76" fill="#e1e6ed"/>')
            else:
                y=base-v/top*76
                color='#b05921' if row['part']=='tail' else '#066b6c'
                lines.append(f'<path stroke="{color}" stroke-width="2.5" d="M{a} {y} H{b}"/>')
    for i in range(6):
        t=duration*i/5
        lines.append(f'<text y="{base+23}" x="{x(t)}" text-anchor="middle">{t:.2f}</text>')
    lines.append('</g></svg>')
    dest.write_text('\n'.join(lines)+'\n')


def markdown(out,run,windows,pairs,quality,success):
    lines=['# '+run['mode']+' · 离线复算','',
           f"状态 **{success}**。{len(windows)} 条窗口，{len(pairs)} 组窗口配对。原始数据未写回。",
           '', 'H100 为 A/A 流程复核。正式插件收益需在 B300 实测。一对短测只报告本次观察值。' if
           run['machine']=='h100' else '短测差异仅描述本轮。先核对原始门禁、正确率、两条执行路径及质量项。',
           '', '|运行|负载|窗口|完成/预期|输出 tok/s|TTFT P95 ms|TPOT P95 ms|E2E P95 ms|平均 W|J|J/token|核对|',
           '|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for r in windows:
        fields=(r[k] for k in ('tok_s','ttft_ms_p95','tpot_ms_p95','e2e_ms_p95','avg_W','energy_J','J_per_token'))
        label='复核计数器' if r['energy_checks'] else '计数器有效'
        if r['energy_J'] is None:
            label='能耗不可用'
        lines.append('|'.join(['',r['round'],r['workload'],r['window'],f"{r['completed']}/{r['expected']}",
                              *map(fmt,fields),label,'']))
    lines+=['','## 成对比较','','增量为右减左，节省率为（1−右/左）×100%。配对只用双方都成功完成的请求。窗口吞吐各自独立统计。',
            '','|负载|窗口|左 → 右|有效对数|吞吐倍率|逐请求 E2E 差中位数 ms|P95 E2E 缩短 %|功率差 W|总电量变化 %|J/token 变化 %|',
            '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for pair in pairs:
        fields=['speedup_x','delta_e2e_ms_p50','saving_pct_e2e_ms_p95','delta_avg_W','delta_pct_energy_J','delta_pct_J_per_token']
        lines.append('|'.join(['',pair['workload'],pair['window'],pair['left']+' → '+pair['right'],
                              str(pair['matched']),*[fmt(pair.get(k)) for k in fields],'']))
    lines+=['','## 质量与复核','',
            '- fixed 是原计划时间，complete 截止末条正式响应，work 沿用原普通请求窗口。历史和预热不计分。短回放由同一次记录截取两种结算。',
            '- 逐请求与各侧独立统计见 requests.csv、request_pairs.csv 和 windows.csv。时间均相对客户端正式起点。TPOT 以首末 ID 到达估算，聊天只记可观测的文本首达。少量样本的分位数仅供复核。',
            '- 逐秒表中有跨界流时，无法从首尾时刻还原该秒交付量，留空。零在途只表示客户端没有未结束的请求。图中灰色表示缺测，橙色表示固定窗后排空。服务日志为原记录区间的观测数，不能推算 GPU 纯解码耗时或逐核命中率。',
            '- 能耗取各卡累计电量计数器在窗口终点与起点的差值之和，端点用相邻读数插值。平均 W 为总 J 除以窗口秒数。每秒平均 W 的 P95 和峰值只含完整有效秒。瞬时功率点仅用于查看波动与采样覆盖。计量范围为所选 GPU 板卡。详见 quality.json 和 series_1s.csv。']
    counts=quality['counts']
    lines.extend(['', '## 字段与采样覆盖', '',
                  f"正式请求 {counts['requests']} 条，累计能量有效 {counts['counter_ok']}/{len(windows)} 个窗口，"
                  f"需复核 {counts['energy_review']} 个。跨秒交付量缺失 {counts['unobserved_seconds']} 个时间桶。",
                  '各列有效行数见 fields.csv。样本缺失、测量边界和复核原因见 quality.json。', ''])
    for item in quality['points']:
        for kind,notes in item.get('notes',{}).items():
            if notes:
                lines.append('- '+item['point']+' · '+kind+' · '+' / '.join(notes))
        if item['errors']:
            lines.append('- '+item['point']+' · '+', '.join(item['errors']))
    (out/'report.md').write_text('\n'.join(lines)+'\n')


def pair_key(round_id, arm, workload):
    # Includes the repeated pair number; never join across rounds or input points.
    if round_id.endswith('-'+arm):
        return (round_id.removesuffix('-'+arm),workload),arm
    if round_id.split('-')[0] in ('A1','A2') and arm=='off':
        return ('A'+round_id[2:],workload),'off' if round_id[:2]=='A1' else 'on'
    return (round_id,workload),arm


def index_run(root, run, summary, diagnostic):
    reasons=[]
    if not (root/'COMPLETE').exists():
        reasons.append('run did not reach COMPLETE')
    if not summary or summary.get('errors') or any(summary.get(k)!=run[k] for k in ('mode','revision','machine')):
        reasons.append('primary report missing, failed or mismatched')
    refs = {}
    for row in summary.get('windows',[]):
        name=row['relative_path']
        if name in refs or row['failed'] or row['success']!=row['measured']:
            reasons.append('duplicate point or failed requests: '+name)
        if name!=str(Path(row['round'])/row['workload']):
            reasons.append('invalid path in original report: '+name)
        refs[name]=row
    paths = {d.parent.relative_to(root).as_posix() for name in ('requests.jsonl','window.json','power.csv')
             for d in root.glob('*/*/'+name)}
    if summary and sum(w['success'] for w in refs.values()) != summary['measured']:
        reasons.append('request total differs from primary report')
    if len(paths)!=len(refs) or not refs or paths != set(refs):
        reasons.append('observed point list differs from original report')
    if reasons and not diagnostic:
        raise ValueError('; '.join(reasons)+'; stop all writers and use --diagnostic on failed runs')
    return refs, sorted(paths | set(refs)), reasons


def qc_record(root, rel):
    folder = root/rel
    rows = []
    reasons = []
    if (folder/'requests.jsonl').exists():
        rows=read_records(folder,reasons)
    measured=[r for r in rows if r.get('phase')=='window']
    errors=[r for r in rows if r.get('error')]
    ids=Counter(r['id'] for r in measured)
    missing=extra=None
    if (folder/'window.json').exists():
        planned=Counter(read(folder/'window.json')['expected'])
        missing=list((planned-ids).elements())
        extra=list((ids-planned).elements())
    return dict(point=rel,logged=len(measured),errors=len(errors),
                success=sum(not r.get('error') for r in measured),
                failed=sum(bool(r.get('error')) for r in measured),
                timeouts=sum('timeout' in str(r.get('error','')).lower() for r in measured),
                cancelled=sum('cancel' in str(r.get('error','')).lower() for r in measured),
                partial_tokens=sum(r.get('tokens',0) for r in measured if r.get('error')),
                request_errors=[dict(id=r['id'],type=r['error'].split()[0]) for r in errors],
                duplicates=[k for k,n in ids.items() if n>1],unaccounted_ids=missing,
                unexpected_ids=extra,errors_in_log=reasons,
                measurement_saved=(folder/'window.json').exists(),errors_detail=[])


def process(root,out,limit_ms,diagnostic):
    run=read(root/'run.json')
    report=root/'metrics.json'
    summary=read(report) if report.exists() and not diagnostic else {}
    refs,points,reasons=index_run(root,run,summary,diagnostic)
    qc=dict(machine=run['machine'],mode=run['mode'],revision=run['revision'],
            source=root.name,max_gap_ms=limit_ms,
            run_sha256=digest(root/'run.json'),metrics_sha256=digest(report) if report.exists() else None,
            analysis_sha256={p.name:digest(p) for p in (Path(__file__),Path(__file__).with_name('offline_power.py'))},
            errors=reasons,points=[],limits={
                'tokens_1s':'No per-event deltas. Only bins containing whole streams or no output are exact.',
                'gpu_decode':'No step intervals aligned to committed output. Scheduler throughput is separate.',
                'stream_gaps':'No middle chunk times. Exact gaps only for two chunks.',
                'graph':'Replay shapes are evidence of routing; not a per-kernel hit measurement.',
                'clock':'power and client monotonic clock. Server log has offsets only, no aligned event clock.',
                'spec':'Only observable scheduler samples. Missing per-round draft and verification counters.',
                'queue':'Queue/running snapshots only. No per-request admission, KV evictions or absolute idle proof.',
                'phase':'Counts are log observations, not phase durations. No per-step TP deduplication without step keys.',
                'idle':'No independent idle baseline. Total energy includes idle time.'})
    windows,detail,engine,series,matched,comparisons=[],[],[],[],[],[]
    jobs=defaultdict(dict)
    plots=out/'figures'
    plots.mkdir()
    for rel in points:
        path=root/rel
        if len(Path(rel).parts)!=2 or path.resolve().parent.parent!=root or not path.is_dir():
            qc['points'].append(dict(point=rel,errors=['missing or unsafe point directory']))
            continue
        try:
            item=qc_record(root,rel)
        except (OSError,ValueError,TypeError,KeyError) as exc:
            qc['points'].append(dict(point=rel,errors=['cannot inventory: '+str(exc)]))
            continue
        qc['points'].append(item)
        row=refs.get(rel)
        try:
            if not row:
                raise ValueError('missing original analysis, diagnostic only')
            ids=dict(round=path.parent.name,arm=row['arm'],workload=path.name)
            samples,group,observed,ticks,flags=load_point(path,run,row,limit_ms)
            if run['machine']=='b300' and (not path.parent.name.endswith('-'+row['arm']) or
                    observed['original_gate_valid'] is not True):
                raise ValueError('B300 arm mismatch or missing evidence')
            if row['arm']!='on' and row['arm']!='off':
                raise ValueError('unknown arm')
            item.update(errors=[],limits=flags,
                        raw_sha256={x.name:digest(x) for x in sorted(path.iterdir())
                                    if x.suffix in ('.jsonl','.csv','.json') and x.is_file()})
            for v in samples:
                v['relative_path']=rel
            engine.append(dict(**ids,**observed))
            detail.extend(dict(**ids,**v) for v in samples)
            series.extend(dict(**ids,**v) for v in ticks)
            figure(plots/(path.parent.name+'__'+path.name+'.svg'),rel,ticks)
            info=read(path/'window.json')
            info['_command']=read(path.parent/'command.json')
            info['_arm']=row['arm']
            key,side=pair_key(path.parent.name,row['arm'],path.name)
            for w,inside in group:
                w.update(ids)
                windows.append(w)
                bucket=jobs[key,w['window']]
                if side in bucket:
                    raise ValueError('duplicate pair side')
                bucket[side]=(w,inside,samples,info)
            item['notes']={w['window']:w['energy_checks'] for w,inside in group}
        except (ValueError,KeyError,TypeError,OSError,IndexError,ZeroDivisionError,AttributeError) as error:
            item['errors']=[str(error)]
    invalid=bool(reasons or any(q['errors'] for q in qc['points']))
    if not invalid:
        planned={(p['name'],*p['arms']) for p in summary['pairs']}
        observed=set()
        for key,arms in jobs.items():
            if set(arms)!={'on','off'}:
                if run['mode']!='short':
                    reasons.append('unpaired: '+str(key))
                continue
            pair,changes=pairing(arms['off'],arms['on'])
            tag=pair['workload'],pair['left'],pair['right']
            observed.add(tag)
            if tag not in planned:
                pair['paired_ok']=False
                pair['reasons'].append('original pair missing')
            if not pair['paired_ok']:
                reasons.append('unmatched '+str(key)+' '+str(pair['reasons']))
                continue
            comparisons.append(pair)
            matched.extend(dict(workload=pair['workload'],window=pair['window'],
                                left=pair['left'],right=pair['right'],**r) for r in changes)
        if planned!=observed:
            reasons.append('pair set differs from original report')
    if diagnostic:
        reasons.append('diagnostic only')
    if invalid or reasons:
        comparisons,matched=[],[]
        status='INCOMPLETE'
    else:
        status='REVIEW' if any(not w['energy_valid'] or w['energy_checks'] for w in windows) else 'OK'
    qc['status']=status
    qc['model']=run['model']
    qc['mode_scope']='A/A' if run['machine']=='h100' else 'OFF/ON'
    qc['run_id']=root.name
    qc['units']={'ms':'milliseconds','s':'seconds','W':'board watts','J':'board joules',
                 'kWh':'board kilowatt hours','pct':'percent','tok_s':'client output tokens per second'}
    qc['limits']['idle']='Zero HTTP inflight is client idle only. Node idle power is unknown.'
    qc['limits']['fields']='Empty numeric cells are unavailable or inapplicable. Zero is an observed value.'
    qc['limits']['timing']='Monotonic ns. Fixed windows are half-open. Per-request timestamps are ms relative to start.'
    qc['limits']['resource']='Utilization and memory peaks in scheduler.csv span sampled polls including the drain.'
    qc['limits']['chat']='Native streaming gives token endpoints. Chat has text endpoints and final counts only.'
    qc['limits']['cache']='Cache fraction requires comparable prompt and cached-token counts for all completed rows.'
    qc['limits']['power']='GPU energy is the sum of bracketed counter differences. Instantaneous power is sample telemetry only.'
    qc['limits']['speculative']='Acceptance statistics are unweighted log samples. No inferred verification count.'
    qc['limits']['bins']='Time relative to measurement start. Final bins have their actual widths.'
    qc['limits']['role']='Replay evidence is only available for B300. Arm OFF still requires a native replay.'
    qc['limits']['percentiles']='Linear quantiles. Marginal and matched samples have different denominators.'
    qc['counts']=dict(points=len(points),windows=len(windows),pairs=len(comparisons),requests=len(detail),
                      failed_points=sum(bool(i['errors']) for i in qc['points']),
                      counter_ok=sum(w['energy_valid'] for w in windows),
                      energy_review=sum(bool(w['energy_checks']) for w in windows),
                      unobserved_seconds=sum(t['delivered_tok_s'] is None for t in series))
    coverage = []
    for key,rows in [('windows',windows),('requests',detail),('pairs',comparisons),
                     ('request_pairs',matched),('scheduler',engine),('series_1s',series)]:
        csv_export(out/(key+'.csv'),rows)
        for field in dict.fromkeys(k for row in rows for k in row):
            count = sum(row.get(field) is not None and row.get(field) != '' for row in rows)
            coverage.append(dict(table=key,field=field,valid=count,total=len(rows),
                                 coverage_pct=100*count/len(rows)))
    csv_export(out/'fields.csv',coverage)
    (out/'quality.json').write_text(json.dumps(qc,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    markdown(out,run,windows,comparisons,qc,status)
    print(status, out/'report.md', qc['counts'])
    if status=='INCOMPLETE':
        for point in qc['points']:
            for error in point['errors']:
                print(point['point'], error)
        for error in reasons:
            print(error)
    return 2 if status=='INCOMPLETE' else 0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path,help='original finished run directory with run.json and metrics.json')
    parser.add_argument('--out',type=Path,required=True,help='new output directory outside the raw run')
    parser.add_argument('--diagnostic',action='store_true',help='inventory failures after an interrupted run')
    parser.add_argument('--max-gap-ms',type=float,default=300,
                        help='offline limit on adjacent samples, same for both arms (default: 300)')
    args=parser.parse_args()
    root=args.run.resolve(strict=True)
    out=args.out.resolve()
    if not math.isfinite(args.max_gap_ms) or args.max_gap_ms<=0:
        parser.error('set a positive finite sample gap')
    if out.is_relative_to(root) or out.exists():
        parser.error('choose a new output folder outside the input run')
    if not args.diagnostic and (not (root/'COMPLETE').is_file() or not (root/'metrics.json').is_file()):
        parser.error('requires COMPLETE and metrics.json. --diagnostic is for stopped, failed runs')
    if not (root/'run.json').exists():
        parser.error('missing run.json')
    out.mkdir(parents=True)
    return process(root,out,args.max_gap_ms,args.diagnostic)


if __name__=='__main__':
    raise SystemExit(main())
