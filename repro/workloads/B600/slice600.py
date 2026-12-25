"""Dense fixed-arrival pilot. Keep full in-scope sessions from their beginning."""

import hashlib
from dataclasses import replace
from time import monotonic_ns

from policy import PAGE, POOLS, SEC, Action, require, trace

START = 6775 * SEC
LENGTH = 600 * SEC
POOL_KEY = "A"  # build capacity selector only. Workload is from B.


def dense():
    source = trace("B")
    arrivals = [r for r in source if START <= r.arrival < START + LENGTH]
    active = {r.sid for r in arrivals}
    prior = [r for r in source if r.arrival < START and r.sid in active]
    require(len(prior) == 25 and len(arrivals) == 31 and len(active) == 3, "unexpected window")
    page_map = {}

    def remap(r, newid):
        for i, p in enumerate(r.pages):
            if i < r.reuse // PAGE:
                require(p in page_map, "unknown reused history")
            else:
                require(p not in page_map, "alias")
                page_map[p] = len(page_map)
        return replace(
            r, rid=newid, arrival=r.arrival - START, pages=tuple(page_map[i] for i in r.pages)
        )

    past = tuple(remap(r, i + len(arrivals)) for i, r in enumerate(prior))
    live = tuple(remap(r, i) for i, r in enumerate(arrivals))
    require(
        len(page_map) == POOLS[POOL_KEY] and all(r.rid == i for i, r in enumerate(live + past)),
        "bad map",
    )
    return live, past


def prime(engine, past, comm):
    """Before time zero, use the measured backend to construct the real physical prefix."""
    import torch

    start = monotonic_ns()
    log = []
    for r in past:
        t = monotonic_ns()
        for p in range(r.reuse, r.prompt, PAGE):
            token = engine.execute(Action("P", (r.rid,), (p,), min(PAGE, r.prompt - p)))[0]
        tokens = [token]
        for pos in range(r.prompt, r.prompt + r.output - 1):
            token = engine.execute(Action("D", (r.rid,), (pos,), 1, (token,)))[0]
            tokens.append(token)
        fingerprint = hashlib.sha256(repr(tokens).encode()).hexdigest()
        require(comm.allgather(fingerprint) == [fingerprint] * 2, "seed ranks disagree")
        log.append(
            {
                "sid": r.sid,
                "step": r.step,
                "prefill": r.fresh,
                "output": r.output,
                "first_token": tokens[0],
                "end_ns": monotonic_ns() - start,
                "duration_ns": monotonic_ns() - t,
                "digest": fingerprint,
            }
        )
        if not comm.rank:
            print(
                "primed", len(log), r.sid, r.step, round((monotonic_ns() - start) / 1e9, 2), flush=True
            )
    torch.cuda.synchronize()
    return log


def signatures(pool, count):
    # Compact GPU-only audit over every 4 KiB region, no KV transfer or eviction.
    import torch

    # An unbounded int32 -> int64 cast can need 2x the full KV pool.
    parts = []
    for start in range(0, count, 32):
        x = pool[:, start : min(start + 32, count)].view(torch.int32).unflatten(-1, (-1, 1024))
        parts.append(x.sum(-1, dtype=torch.int64))
    return torch.cat(parts, dim=1)


def verify_cache(engine, rows, prior, before):
    import torch

    page_count = sum(r.new for r in prior)
    now = signatures(engine.cache.pool, POOLS[POOL_KEY])
    changed = int(torch.count_nonzero(before != now[:, :page_count]).item())
    require(changed == 0, "a prior page changed")
    seen = sorted({p for r in rows + prior for p in r.pages[: (r.prompt + r.output - 2) // PAGE + 1]})
    halves = now.unflatten(-1, (2, -1)).ne(0).any(-1)
    valid = halves[:, seen, :]
    require(valid.all().item(), "missing K or V in one layer")
    # Only compare complete prompt pages. Generated KV may legitimately diverge.
    full = sorted({p for r in rows + prior for p in r.pages[: r.prompt // PAGE]})
    checksum = hashlib.sha256(now[:, full].cpu().numpy().tobytes()).hexdigest()
    return {
        "prompt_pages": len(full),
        "prompt_signature": checksum,
        "history_pages": page_count,
        "changed_history_regions": changed,
        "region_bytes": 4096,
        "checked_history_regions": before.numel(),
        "nonempty_pages_all_layers": len(seen),
        "retained_pages": now.shape[1],
        "layers": now.shape[0],
        "gpu_peak_bytes": torch.cuda.max_memory_allocated(),
    }
