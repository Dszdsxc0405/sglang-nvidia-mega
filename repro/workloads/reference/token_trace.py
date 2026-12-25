"""Deterministic synthetic token IDs for the existing FreeInference length/page trace."""
from functools import lru_cache
import json,hashlib,struct
from .constants import ROOT,CAP
@lru_cache(None)
def tokens(page):
    raw=hashlib.shake_256(f"freeinference-tp2-v1/{page}".encode()).digest(512)
    return tuple(1000+x for x in struct.unpack("<256H",raw))

def prompt(r):
    n=r["prompt"]
    result=[]
    for p in r["pages"][:(n+255)//256]:
        result.extend(tokens(p))
    assert len(result)>=n and n+r["output"]<=CAP
    return result[:n]

def rows():
    return [json.loads(l) for l in (ROOT/"trace"/"replay.jsonl").read_text().splitlines()]
