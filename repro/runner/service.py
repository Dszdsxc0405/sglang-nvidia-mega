# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import contextlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request

B300=os.environ['MACHINE']=='b300'
port=int(os.environ['PORT'])
base=f'http://127.0.0.1:{port}'


def command(on, capacity, port, slots=()):
    extra={}
    args=[sys.executable,'-m','sglang.launch_server','--host','127.0.0.1','--port',str(port),
          '--max-running-requests',str(capacity),'--decode-log-interval','1','--log-level','info']
    if B300:
        extra.update(SGLANG_LOG_DECODE_GRAPH_KEY='1',SGLANG_SPEC_TP_SYNC='rng,-dspark-accept-sample',
                     SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE='1',
                     SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT='per_rank')
        args+=['--model-path',os.environ['MODEL_PATH'],'--tp-size','4',
               '--ep-size','1','--startup-weight-load-mode','serial','--kv-cache-dtype','fp8_e4m3','--dsv4-attn-backend','flashmla',
               '--mem-fraction-static','0.8','--speculative-algorithm','DSPARK',
               '--speculative-dspark-block-size','5','--cuda-graph-max-bs-decode',str(capacity),
               '--cuda-graph-backend-decode','full']
        if on:
            if not slots:
                raise ValueError('empty official slots')
            extra['SGLANG_NVIDIA_MEGAKERNEL_SLOTS']=','.join([*slots,'sm148'])
            args+=['--enable-nvidia-megakernel']
    else:
        if on:
            raise ValueError('H100 OFF only')
        override=dict(max_position_embeddings=131072,rope_scaling=dict(
            rope_type='yarn',factor=4.0,original_max_position_embeddings=32768))
        args+=['--model-path',os.environ['H_MODEL'],'--tp','1','--context-length','131072',
               '--json-model-override-args',json.dumps(override),'--attention-backend','fa3',
               '--cuda-graph-max-bs',str(capacity),'--sampling-backend','pytorch',
               '--mem-fraction-static','0.84','--chunked-prefill-size','8192']
    return dict(argv=args,env=extra)


@contextlib.contextmanager
def launch(root,cmd,timeout=5400):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        sock.bind(('127.0.0.1',port))
        sock.listen()
    (root/'command.json').write_text(json.dumps(cmd,indent=2))
    env={k:v for k,v in os.environ.items() if not k.startswith(('SGLANG_NVIDIA_MEGAKERNEL','SGLANG_PLUGINS','SGLANG_LOGGING_CONFIG_PATH'))}
    with (root/'server.log').open('w') as log:
        proc=subprocess.Popen(cmd['argv'],env={**env,**cmd['env']},stdout=log,
                              stderr=subprocess.STDOUT,start_new_session=True)
        try:
            deadline=time.monotonic()+timeout
            while time.monotonic()<deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f'server exited {proc.returncode}, see {log.name}')
                try:
                    with urllib.request.urlopen(base+'/health',timeout=3) as res:
                        if res.status==200:
                            break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError('readiness '+log.name)
            with urllib.request.urlopen(base+('/server_info' if B300 else '/get_server_info'),timeout=30) as res:
                (root/'info.json').write_bytes(res.read())
            yield proc
        finally:
            for sig in (signal.SIGTERM,signal.SIGKILL):
                try:
                    os.killpg(proc.pid,sig)
                except ProcessLookupError:
                    break
                try:
                    proc.wait(timeout=45)
                    break
                except subprocess.TimeoutExpired:
                    pass
            (root/'stop.json').write_text(json.dumps(dict(pid=proc.pid,code=proc.wait(timeout=30))))
