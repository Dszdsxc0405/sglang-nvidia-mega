"""Cold request samples from the supplied length/page traces, without timed replay."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import struct


@lru_cache(maxsize=2048)
def page_tokens(page):
    # Match workloads/reference/token_trace.py exactly; trace pages are token seeds.
    raw = hashlib.shake_256(f'freeinference-tp2-v1/{page}'.encode()).digest(512)
    return tuple(1000 + x for x in struct.unpack('<256H', raw))


def read_cases(path, indices, context_length, output_cap=None):
    path = Path(path)
    text = path.read_text()
    rows = json.loads(text) if path.suffix == '.json' else [json.loads(line) for line in text.splitlines() if line.strip()]
    cases, metadata = [], []
    for index in indices:
        row = rows[index]
        length, original = int(row['prompt']), int(row['output'])
        budget = min(original, output_cap) if output_cap is not None else original
        if length <= 0 or budget <= 0 or length + budget >= context_length:
            raise ValueError(f'Trace row {index}: prompt/output exceeds configured context')
        tokens = [token for page in row['pages'][:(length + 255) // 256] for token in page_tokens(page)]
        if len(tokens) < length:
            raise ValueError(f'Trace row {index}: insufficient prompt pages')
        cases.append(([[*tokens[:length]]], budget))
        metadata.append(dict(source=str(path.resolve()), index=index, sid=row.get('sid'),
            prompt_tokens=length, original_output_tokens=original, output_tokens=budget,
            output_capped=budget != original, mode='cold samples; no arrival-time/session replay'))
    return cases, metadata
