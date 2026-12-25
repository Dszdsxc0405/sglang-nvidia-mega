"""Complete, timed trace replay through SGLang's asynchronous Engine API."""
import asyncio
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import struct
import time

from integration.trace import page_tokens


@dataclass
class Request:
    request_id: str
    sid: str
    phase: str
    arrival_ns: int
    prompt: int
    output: int
    reuse: int
    input_ids: list
    input_sha256: str


@dataclass
class Plan:
    source: Path
    source_sha256: str
    history: list
    window: list
    duration_ns: int

    def metadata(self):
        return dict(source=str(self.source), source_sha256=self.source_sha256,
                    token_scheme='freeinference-tp2-v1; 256 tokens per logical page',
                    input_hash_encoding='little-endian uint32 token IDs',
                    duration_ns=self.duration_ns, history_requests=len(self.history),
                    window_requests=len(self.window), sessions=len({r.sid for r in self.window}),
                    requests=[{k: v for k, v in vars(r).items() if k != 'input_ids'}
                              for r in self.history + self.window])


def load_plan(path, context_length, duration_seconds=None):
    path = Path(path).resolve()
    raw = path.read_bytes()
    rows = json.loads(raw) if path.suffix == '.json' else [json.loads(line) for line in raw.splitlines() if line.strip()]
    if not isinstance(rows, list) or not rows:
        raise ValueError('Trace must contain a nonempty list of requests')
    expected = None
    summary = path.parent / 'summary.json'
    if path.parent.name == 'B600':
        seconds, expected = 600, (25, 31)
    elif summary.exists():
        data = json.loads(summary.read_text())
        seconds = data['window_ms'] / 1000
        expected = data['history']['calls'], data['window']['calls']
    else:
        seconds = duration_seconds
    if seconds is None or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('Custom traces require a positive --duration-seconds')
    if duration_seconds is not None and duration_seconds != seconds:
        raise ValueError('Original trace duration cannot be overridden; use explicit diagnostic --time-scale')
    duration_ns = round(seconds * 10**9)
    history, window, ids, last_by_session = [], [], set(), {}
    for index, row in enumerate(rows):
        arrival = row.get('arrival') if 'arrival' in row else row['relative_ms'] * 10**6
        if not isinstance(arrival, int):
            raise ValueError(f'Noninteger arrival at trace row {index}')
        phase = row.get('phase', 'history' if arrival < 0 else 'window')
        if phase not in ('history', 'window') or (phase == 'history') != (arrival < 0):
            raise ValueError(f'Inconsistent phase/arrival at trace row {index}')
        if phase == 'history' and window:
            raise ValueError('All history must precede the measured window')
        if phase == 'window' and not 0 <= arrival < duration_ns:
            raise ValueError('Window request outside trace duration')
        rid = str(row['rid'] if 'rid' in row else row['order'] - 1)
        sid = str(row['sid'])
        if rid in ids or not sid or arrival < last_by_session.get(sid, arrival):
            raise ValueError('Duplicate request ID or out-of-order session')
        ids.add(rid)
        last_by_session[sid] = arrival
        prompt, output, reuse = row['prompt'], row['output'], row.get('reuse', 0)
        if not all(isinstance(n, int) for n in (prompt, output, reuse)) or not (prompt > 0 and output > 0 and 0 <= reuse <= prompt):
            raise ValueError(f'Invalid token budget at trace row {index}')
        if prompt + output >= context_length:
            raise ValueError(f'Request {rid}: {prompt}+{output} exceeds context {context_length}; no truncation is allowed')
        pages = row['pages']
        if len(pages) < (prompt + 255) // 256 or any(not isinstance(p, int) or p < 0 for p in pages):
            raise ValueError('Invalid or insufficient logical token pages')
        tokens = [token for page in pages[:(prompt + 255) // 256] for token in page_tokens(page)][:prompt]
        digest = hashlib.sha256(struct.pack(f'<{prompt}I', *tokens)).hexdigest()
        request = Request(rid, sid, phase, arrival, prompt, output, reuse, tokens, digest)
        (history if phase == 'history' else window).append(request)
    if not window or (expected is not None and (len(history), len(window)) != expected):
        raise ValueError('Trace request counts do not match the complete workload')
    return Plan(path, hashlib.sha256(raw).hexdigest(), history, window, duration_ns)


async def replay(engine, plan, root, time_scale=1.0, start_delay=.2,
                 request_timeout=1800, before_window=None, after_history=None, check_health=lambda: None):
    if not math.isfinite(time_scale) or time_scale <= 0 or start_delay < 0:
        raise ValueError('Invalid replay clock settings')
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    records = []
    with (root / 'requests.jsonl').open('a', buffering=1) as requests_log, \
         (root / 'tokens.jsonl').open('a', buffering=1) as tokens_log:
        async def wait_until(target):
            while (delay := (target - time.monotonic_ns()) / 10**9) > 0:
                check_health()
                await asyncio.sleep(min(delay, .25))
            check_health()

        async def call(row, planned=None, predecessor_done=None):
            eligible = max(planned, predecessor_done or planned) if planned is not None else time.monotonic_ns()
            await wait_until(eligible)
            dispatch = time.monotonic_ns()
            record = dict(request_id=row.request_id, sid=row.sid, phase=row.phase,
                planned_ns=planned, eligible_ns=eligible, dispatch_ns=dispatch,
                predecessor_done_ns=predecessor_done, input_tokens=row.prompt,
                expected_output_tokens=row.output, trace_reuse_tokens=row.reuse,
                input_sha256=row.input_sha256)
            ids, times, chunks, first = [], [], 0, None
            final = None
            async def consume():
                nonlocal final, chunks, first
                stream = await engine.async_generate(input_ids=row.input_ids,
                    sampling_params=dict(temperature=0, max_new_tokens=row.output, ignore_eos=True),
                    rid=row.request_id, stream=True)
                async for response in stream:
                    check_health()
                    now = time.monotonic_ns()
                    if str(response['meta_info']['id']) != row.request_id:
                        raise RuntimeError('Stream request identity changed')
                    values = response['output_ids']
                    if not len(ids) <= len(values) <= row.output:
                        raise RuntimeError('Output history shrank or exceeded the original budget')
                    new = values[len(ids):]
                    if any(not isinstance(token, int) or not 0 <= token < 151936 for token in new):
                        raise RuntimeError('Invalid generated token')
                    if new:
                        first = first or now
                        ids.extend(new)
                        times.extend([now] * len(new))
                        chunks += 1
                        tokens_log.write(json.dumps(dict(request_id=row.request_id, phase=row.phase,
                            token_start=len(ids)-len(new), tokens=new, visible_ns=now)) + '\n')
                    final = response
            try:
                await asyncio.wait_for(consume(), request_timeout)
                done = time.monotonic_ns()
                if len(ids) != row.output or final is None or final['output_ids'] != ids:
                    raise RuntimeError(f'Request {row.request_id} ended at {len(ids)}/{row.output} tokens')
                meta = final['meta_info']
                if 'prompt_tokens' in meta and meta['prompt_tokens'] != row.prompt:
                    raise RuntimeError('Returned prompt length differs from the original trace')
                if 'completion_tokens' in meta and meta['completion_tokens'] != row.output:
                    raise RuntimeError('Returned output length differs from the original trace')
                record.update(first_ns=first, last_ns=times[-1], done_ns=done, output_tokens=len(ids),
                    output_ids=ids, token_times_ns=times, chunks=chunks,
                    cached_tokens=meta.get('cached_tokens'), total_retractions=meta.get('total_retractions'),
                    finish_reason=meta.get('finish_reason'), success=True)
            except BaseException as error:
                record.update(success=False, error=repr(error), done_ns=time.monotonic_ns(), output_tokens=len(ids))
                requests_log.write(json.dumps(record) + '\n')
                raise
            requests_log.write(json.dumps(record) + '\n')
            records.append(record)
            return done

        # Restore every historical request, in original order, before starting the clock.
        for row in plan.history:
            await call(row)
        if after_history is not None:
            await after_history()
        start = time.monotonic_ns() + round(start_delay * 10**9)
        fixed_end = start + round(plan.duration_ns * time_scale)
        if before_window is not None:
            before_window(start, fixed_end)
        sessions = defaultdict(list)
        for row in plan.window:
            sessions[row.sid].append(row)
        async def session(rows):
            previous = None
            for row in rows:
                planned = start + round(row.arrival_ns * time_scale)
                previous = await call(row, planned, previous)
        tasks = [asyncio.create_task(session(rows)) for rows in sessions.values()]
        tasks.append(asyncio.create_task(wait_until(fixed_end)))
        try:
            await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
    end = max(fixed_end, max(r['done_ns'] for r in records if r['phase'] == 'window'))
    return dict(success=True, start_ns=start, fixed_end_ns=fixed_end, end_ns=end,
                time_scale=time_scale, real_time=time_scale == 1.0,
                transport='sglang.Engine.async_generate; client boundary excludes HTTP', requests=records)
