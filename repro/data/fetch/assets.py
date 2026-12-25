# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import urllib.parse
from urllib.request import Request, urlopen

model = json.loads(Path('manifests/model.json').read_text())
sources = json.loads(Path('manifests/sources.json').read_text())
root = Path(os.environ['MODEL_PATH'])
data = Path(os.environ['DATA_ROOT'])
small = ('config.json','generation_config.json','tokenizer.json','tokenizer_config.json',
         'chat_template.jinja','model.safetensors.index.json','encoding/encoding.py')
files = {f['rfilename']: f for f in model['siblings']}
weights = {n for n in files if n.endswith('.safetensors')}


def digest(path, info):
    if not path.is_file() or path.stat().st_size != info['size']:
        return False
    if 'lfs' in info:
        h = hashlib.sha256()
        expected = info['lfs']['sha256']
    else:
        h = hashlib.sha1(f"blob {info['size']}\0".encode())
        expected = info['blobId']
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8<<20), b''):
            h.update(block)
    return h.hexdigest() == expected


def acquire(name, url, dest, check, verify, limit):
    if check(dest):
        print('cache',name,dest.stat().st_size,flush=True)
        return 0
    if verify:
        raise ValueError(f'missing or corrupt {dest}')
    dest.parent.mkdir(parents=True,exist_ok=True)
    part = dest.with_suffix(dest.suffix+'.partial')
    for attempt in range(4):
        try:
            offset = part.stat().st_size if part.exists() else 0
            if offset >= limit:
                part.unlink()
                offset = 0
            headers = {'Range':f'bytes={offset}-'} if offset else {}
            if os.getenv('HF_TOKEN') and url.startswith('https://huggingface.co/'):
                headers['Authorization']='Bearer '+os.environ['HF_TOKEN']
            req=Request(url,headers=headers)
            if 'Authorization' in headers:
                del req.headers['Authorization']
                req.add_unredirected_header('Authorization',headers['Authorization'])
            with urlopen(req,timeout=120) as stream:
                if stream.status != 206:
                    offset = 0
                if int(stream.headers.get('Content-Length',0)) > limit-offset:
                    raise ValueError('unexpected response size')
                with part.open('ab' if offset else 'wb') as out:
                    while chunk:=stream.read(min(4194304,limit-out.tell()+1)):
                        if out.tell()+len(chunk)>limit:
                            raise ValueError('size limit')
                        out.write(chunk)
            if not check(part):
                if part.stat().st_size>=limit:
                    part.unlink()
                raise ValueError('checksum mismatch '+name)
            part.replace(dest)
            print('download',name,dest.stat().st_size,flush=True)
            return dest.stat().st_size-offset
        except Exception:
            if attempt==3:
                raise
            time.sleep(2**attempt)


def allow_full():
    if os.environ['MACHINE']!='b300':
        raise RuntimeError('full weights require B300')
    import torch
    if torch.cuda.device_count()!=4 or any('B300' not in torch.cuda.get_device_name(i)
        or torch.cuda.get_device_capability(i)!=(10,3)
        or torch.cuda.get_device_properties(i).multi_processor_count!=148 for i in range(4)):
        raise RuntimeError('full weights require 4x B300 SM103 148 SM')


def get_model(name,verify,full):
    if name not in small:
        if name not in weights or not full:
            raise ValueError('weight download disabled')
        allow_full()
    info=files[name]
    if name in small and info['size']>32<<20:
        raise ValueError(name)
    url=f"https://huggingface.co/{model['id']}/resolve/{model['sha']}/{name}"
    readonly = os.environ.get('MODEL_SOURCE_ONLY')=='1'
    return acquire(name,url,root/name,lambda p:digest(p,info),verify or readonly,info['size'])


def dataset(verify):
    for key,resource,name in [('gsm','grade_school_math/data/test.jsonl','test.jsonl'),
                              ('sgl','python/sglang/test/few_shot_gsm8k.py','scorer.py')]:
        src=sources[key]
        url=src['url'].replace('github.com','raw.githubusercontent.com')+'/'+src['sha']+'/'+resource
        acquire(name,url,data/name,lambda p:p.is_file() and
                hashlib.sha256(p.read_bytes()).hexdigest()==src['file_sha256'],verify,4<<20)
    subprocess.run(['sha256sum','-c','SHA256SUMS','--quiet'],cwd='workloads',check=True)


def fetch(args):
    if args.scan:
        from data.fetch.local import candidates
        print(model['id'],model['sha'],'inventory only, no weight reads')
        candidates(root,model,weights)
        return
    if args.full:
        allow_full()
    if (args.datasets or not args.models) and not args.list:
        dataset(args.verify or args.list)
    if args.datasets and not args.models and not args.list:
        return
    selected=[n for n in small if n in files]
    print(model['id'],model['sha'],root,len(weights),sum(files[n]['size'] for n in weights))
    if args.list:
        print('datasets',data,sources['gsm']['sha'],sources['sgl']['sha'])
        for name in selected+sorted(weights):
            print(name,files[name]['size'],(root/name).exists())
        return
    local = set()
    if args.full and not args.verify:
        from data.fetch.local import candidates, reuse
        paths=candidates(root,model,weights)
        names=selected+sorted(weights)
        unresolved=reuse(root,paths,names,files,digest)
        local=set(names)-set(unresolved)
        if unresolved and os.environ.get('MODEL_SOURCE_ONLY')=='1':
            raise ValueError('incomplete MODEL_PATH, use MODEL_SEARCH_ROOTS for partial sources and a separate writable MODEL_ROOT')
    if not args.verify:
        root.mkdir(parents=True,exist_ok=True)
        missing=sum(files[n]['size'] for n in selected+(sorted(weights) if args.full else [])
                    if n not in local and (args.full or not (root/n).exists()))
        if missing and (not os.access(root,os.W_OK) or shutil.disk_usage(root).free<missing):
            raise OSError(f'check space/permissions at {root}, need {missing} bytes')
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        list(pool.map(lambda n:get_model(n,args.verify,False),[n for n in selected if n not in local]))
    index=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
    if set(index.values())!=weights or not weights:
        raise ValueError('index/repository mismatch')
    if not any('engram' in k for k in index):
        raise ValueError('Engram missing')
    report=dict(revision=model['sha'],path=str(root),metadata=selected,
                engram=[k for k in index if 'engram' in k][:4],
                draft=[k for k in index if any(s in k for s in ('mtp','draft','dspark'))][:4],
                missing=[],downloaded_weight_bytes=0)
    if not report['draft'] or not any(k.endswith('engram.embed.weight') for k in index):
        raise ValueError('draft or Engram embedding missing')
    report['shard_count']=len(weights)
    report['weight_total_bytes']=sum(files[n]['size'] for n in weights)
    report['local_files']={n:dict(bytes=(root/n).stat().st_size,sha256=hashlib.sha256((root/n).read_bytes()).hexdigest())
                           for n in selected}
    for name in sorted(weights):
        if args.full:
            if name not in local:
                report['downloaded_weight_bytes']+=get_model(name,args.verify,True)
        elif not (root/name).exists() or (root/name).stat().st_size!=files[name]['size']:
            report['missing'].append(name)
    report['status']='verified' if args.full else 'PENDING_B300'
    results=Path(os.environ['RESULTS'])
    results.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile(mode='w',dir=results,delete=False) as f:
        json.dump(report,f,indent=2)
    Path(f.name).replace(results/'assets.json')
    if args.full and not args.verify:
        report['reused_files']={n:str((root/n).resolve()) for n in sorted(local)}
        report['unresolved_after_scan']=unresolved
        (results/'model-preparation.json').write_text(json.dumps(report,indent=2))
    if args.full:
        verified=dict(revision=model['sha'],path=str(root.resolve()),checked={n:file_key(root/n) for n in weights})
        (results/'verified.json').write_text(json.dumps(verified,indent=2))
    print(report)


def file_key(path):
    stat=path.stat()
    return [stat.st_size,stat.st_mtime_ns,stat.st_ino,stat.st_dev]


def assert_verified():
    allow_full()
    done=json.loads((Path(os.environ['RESULTS'])/'verified.json').read_text())
    if done['revision']!=model['sha'] or done['path']!=str(root.resolve()):
        raise RuntimeError('checkpoint mismatch')
    if done['checked']!={n:file_key(root/n) for n in weights}:
        raise RuntimeError('checkpoint changed after verification')
    for n in small:
        if n in files:
            get_model(n,True,False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for flag in ('models','datasets','verify','list'):
        parser.add_argument('--'+flag,action='store_true')
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--scan',action='store_true')
    mode.add_argument('--metadata-only',action='store_true')
    mode.add_argument('--full',action='store_true')
    fetch(parser.parse_args())
